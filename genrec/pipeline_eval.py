"""召回 -> 精排串联评测（次日协议，第 t 天及以前训练，第 t+1 天评测）。

召回：主召回 + 实时热门 + 新视频通道按配额合并出 200 个候选；热度算法、新视频权重和配额都取
      online_eval 在同一天调参集上选出的结果（读 --online-json）。
精排：rank.py 训练的多目标模型（第 t 天曝光上训练）给候选打分，特征只用查询时刻之前的数据：
      用户历史点击、物料当天截至查询前 1 分钟的统计、物料昨日统计、发布天数、小时、用户当天已看条数。
      排序分 = pCTR，或者多目标融合分 Σ α_k·log p_k（α 取 rank.py 在调参用户上选出的“长播优先”组合）。
对照：不经过精排，直接按配额合并出 k 个（配额在调参集上为每个 k 单独选）。
指标：用户当天第一次点击的 HR@k（k = 10, 20, 50），以及按目标是否长播拆开。

用法：python pipeline_eval.py --gen-ckpt ../../ckpt/inc_gen_d512_t8.pt --dot-ckpt ../../ckpt/inc_dot_d512_t8.pt \
        --rank-ckpt ../../results/rank/ple_gn_esmm.pt --rank-json ../../results/rank/ple_gn_esmm.json \
        --online-json ../../results/online/online_d9.json --train-day 8 --day 9 --out ../../results/pipeline_d9.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import data as D
from decode import beam_search
from fresh_eval import take, topk_chunked
from multichannel_eval import load, merge_hit
from online_eval import FRESH_K, GRID_A, GRID_B, ban_of_sel, first_click_times, paired_boot, parse_variant
from rank import Ranker
from train import DEV, Feats, banned_of, log, pool_vectors, user_states
from trie import SidTrie

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "prep"))
from build_rank import DELAY, dense_features  # noqa: E402


BETAS = [0.25, 0.5, 1.0, 2.0, 4.0]


def parse_cfg(cfg: str):
    """'gen|K200|m5_d30|hot0.5|fresh0.4' -> (variant, 热门配额, 新视频配额)"""
    p = cfg.split("|")
    return p[2], float(p[3][3:]), float(p[4][5:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--rank-dir", default="/root/autodl-tmp/jobprep/recsys/data/rank")
    ap.add_argument("--gen-ckpt", required=True)
    ap.add_argument("--dot-ckpt", required=True)
    ap.add_argument("--rank-ckpt", required=True)
    ap.add_argument("--rank-json", required=True)
    ap.add_argument("--online-json", required=True)
    ap.add_argument("--main", default="gen", choices=["gen", "dot"])
    ap.add_argument("--first-day", type=int, default=7)
    ap.add_argument("--train-day", type=int, default=8)
    ap.add_argument("--day", type=int, default=9)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--tune-n", type=int, default=10000)
    ap.add_argument("--test-n", type=int, default=30000)
    ap.add_argument("--ks", default="10,20,50")
    ap.add_argument("--variant", default="", help="覆盖 online_eval 选出的热度算法（调试用）")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--rank-bs", type=int, default=48, help="精排一次处理多少个查询（每个 200 个候选）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(6)
    t_start = time.time()
    proc = Path(a.proc)
    ks = [int(x) for x in a.ks.split(",")]
    online = json.loads(Path(a.online_json).read_text(encoding="utf-8"))
    cand_cfg = online["chosen"][f"{a.main}|K200"]["per_variant"]
    variant = a.variant or online["chosen"][f"{a.main}|K200"]["best_variant"]
    _, af200, bf200 = parse_cfg(cand_cfg[variant]["config"])
    w = online["w"][variant]
    rj = json.loads(Path(a.rank_json).read_text(encoding="utf-8"))
    rc = rj["config"]
    al, ak, ah = [float(x.split("lv")[-1].split("like")[-1].split("hate")[-1]) for x in rj["fusion_pick"]["max_lv"][0].split("|")]
    log(f"候选：{variant}，热门 {af200}，新视频 {bf200}，w {w}；精排 {rc['arch']} {rc['weighting']} esmm={rc['esmm']}，"
        f"融合 α(长播, 点赞, 不感兴趣) = ({al}, {ak}, {ah})")

    items = D.load_items(proc)
    feats = Feats(items)
    gen, dot = load(a.gen_ckpt, "gen", a), load(a.dot_ckpt, "dot", a)
    ranker = Ranker(16, rc["d"], rc["arch"], din=not rc["no_din"], esmm=rc["esmm"], mean=np.zeros(16), std=np.ones(16)).to(DEV)
    ranker.load_state_dict(torch.load(a.rank_ckpt, map_location=DEV))
    ranker.eval()

    hist = D.History()
    for d in range(a.first_day, a.train_day + 1):
        hist.add_day(D.load_day(proc, d, items), items.day)
    lg = D.load_day(proc, a.day, items)
    ev_all = D.nextday_eval(hist, lg)
    perm = np.random.default_rng(0).permutation(len(ev_all.target))     # 与 online_eval 相同的划分
    sets = {"tune": take(ev_all, np.sort(perm[: a.tune_n])),
            "test": take(ev_all, np.sort(perm[a.tune_n: a.tune_n + a.test_n]))}
    z = dict(np.load(proc / f"seq_day{a.day}.npz"))
    pool_np = items.pool(a.day)
    fresh_np = np.sort(pool_np[items.day[pool_np] == a.day])
    pool = torch.from_numpy(pool_np.astype(np.int64)).to(DEV)
    fresh = torch.from_numpy(fresh_np.astype(np.int64)).to(DEV)
    pos = torch.full((items.n,), -1, dtype=torch.long, device=DEV)
    pos[pool] = torch.arange(len(pool), device=DEV)
    fresh_pos = pos[fresh]
    trie = SidTrie(items.sid, pool_np, items.n, device=DEV)
    leaf2item = torch.full((trie.n_nodes[-1],), -1, dtype=torch.long, device=DEV)
    leaf2item[trie.path[pool, -1]] = pool
    pool_vec = pool_vectors(dot, feats, pool)
    ev_item = items.id2dense[z["item"]]
    pos_np = np.full(items.n, -1, dtype=np.int64)
    pos_np[pool_np] = np.arange(len(pool_np))
    m = (z["click"] == 1) & (pos_np[ev_item] >= 0)
    order = np.argsort(z["time"][m], kind="stable")
    clk_t = z["time"][m][order].astype(np.int64)
    clk_p = torch.from_numpy(pos_np[ev_item[m]][order]).to(DEV)
    clk_t_gpu = torch.from_numpy(clk_t).to(DEV)
    t0 = (int(z["time"].min()) // 3_600_000) * 3_600_000

    # 精排特征用到的统计：评测日的曝光（按 物料, 时间 排序后的前缀和）和前一天每个物料的总数
    r_ev = np.load(Path(a.rank_dir) / f"day{a.day}.npz")
    r_tr = np.load(Path(a.rank_dir) / f"day{a.train_day}.npz")
    lab = r_ev["labels"]
    prior_ctr, prior_lv = lab[:, 0].mean(), lab[:, 1].mean()
    off = (r_ev["time"] - t0).astype(np.int64)
    key = r_ev["item"].astype(np.int64) << 27 | off
    o = np.argsort(key, kind="stable")
    ks_sorted = key[o]
    cum = np.zeros((len(o) + 1, 4), np.int64)
    cum[1:] = np.cumsum(lab[o], 0)
    del key, o, off
    ytot = np.zeros((items.n, 4), np.float32)
    lt = r_tr["labels"]
    np.add.at(ytot, r_tr["item"], np.concatenate([np.ones((len(lt), 1), np.int8), lt[:, :3]], 1).astype(np.float32))
    log(f"池 {len(pool_np):,}；评测日曝光 {len(ks_sorted):,}")

    def canon(idx):
        c = trie.lookup(feats.sid[idx.clamp(min=0)].long().reshape(-1, 8)).view(idx.shape)
        return c.masked_fill(idx < 0, -1)

    @torch.no_grad()
    def collect_main(ev):
        mains, uvec = [], []
        for lo in range(0, len(ev.target), a.bs):
            hi = min(lo + a.bs, len(ev.target))
            brow, bitem = banned_of(ev, lo, hi)
            u = dot.user_vec(user_states(dot, feats, ev, lo, hi))
            uvec.append(u)
            if a.main == "gen":
                c, s = beam_search(gen, user_states(gen, feats, ev, lo, hi), 200, trie, trie.banned_index(brow, bitem))
                g = trie.lookup(c.reshape(-1, 8)).view(c.shape[:2])
                mains.append(g.masked_fill(~torch.isfinite(s), -1))
            else:
                di, _ = topk_chunked(lambda l2, h2: u @ pool_vec[l2:h2].float().T, pool, 200, brow, bitem, hi - lo)
                mains.append(canon(di))
        return torch.cat(mains), torch.cat(uvec)

    @torch.no_grad()
    def collect_rt(ev, qtime, uvec):
        step, tau = parse_variant(variant)
        bound = t0 + (qtime - t0) // step * step
        order = np.argsort(bound, kind="stable")
        Q = len(qtime)
        hot = torch.full((Q, 200), -1, dtype=torch.long, device=DEV)
        fr = torch.full((Q, FRESH_K), -1, dtype=torch.long, device=DEV)
        S = torch.zeros(len(pool_np), device=DEV)
        j, prev = 0, None
        ub, starts = np.unique(bound[order], return_index=True)
        ends = np.append(starts[1:], Q)
        for b, s0, e0 in zip(ub.tolist(), starts.tolist(), ends.tolist()):
            k = int(np.searchsorted(clk_t, b, side="left"))
            if tau is None:
                if k > j:
                    S.index_add_(0, clk_p[j:k], torch.ones(k - j, device=DEV))
            else:
                if prev is not None:
                    S.mul_(math.exp(-(b - prev) / tau))
                if k > j:
                    S.index_add_(0, clk_p[j:k], torch.exp(-(b - clk_t_gpu[j:k]).float() / tau))
            j, prev = k, b
            for c0 in range(s0, e0, a.bs):
                sel = order[c0: min(c0 + a.bs, e0)]
                brow, bitem = ban_of_sel(ev, sel)
                N = len(sel)
                st = torch.from_numpy(sel).to(DEV)
                hi_, _ = topk_chunked(lambda l2, h2: S[l2:h2].unsqueeze(0).repeat(N, 1), pool, 200, brow, bitem, N,
                                      chunk=500_000)
                hot[st] = canon(hi_)
                fi, _ = topk_chunked(lambda l2, h2: (uvec[st] @ pool_vec[fresh_pos[l2:h2]].float().T) / 0.05
                                     + w * torch.log1p(S[fresh_pos[l2:h2]]), fresh, FRESH_K, brow, bitem, N)
                fr[st] = canon(fi)
        return hot, fr

    @torch.no_grad()
    def rank_candidates(ev, keys, qtime):
        """keys [Q,200] 叶子 id -> 精排分 [Q,200,4] 与曝光倾向 log(1 + 当天截至查询前 1 分钟的曝光数) [Q,200]（无效候选为 nan）。"""
        Q, C = keys.shape
        uidx = np.searchsorted(z["users"], ev.users)
        upos = np.array([int(np.nonzero(z["click"][z["ptr"][ui]: z["ptr"][ui + 1]] == 1)[0][0]) for ui in uidx])
        n_prev = np.array([len(hist.clicks.get(int(u), [])) for u in ev.users])
        hour = np.clip((qtime - t0) // 3_600_000, 0, 23)
        out = torch.full((Q, C, 4), float("nan"), device=DEV)
        expo = torch.full((Q, C), float("nan"), device=DEV)
        for lo in range(0, Q, a.rank_bs):
            hi = min(lo + a.rank_bs, Q)
            n = hi - lo
            it = leaf2item[keys[lo:hi].clamp(min=0)].masked_fill(keys[lo:hi] < 0, -1)          # [n,C]
            flat = it.reshape(-1)
            ok = flat >= 0
            itn = flat.clamp(min=0).cpu().numpy()
            qt = np.repeat(qtime[lo:hi], C)
            lo_k = np.searchsorted(ks_sorted, itn.astype(np.int64) << 27, side="left")
            hi_k = np.searchsorted(ks_sorted, itn.astype(np.int64) << 27 | np.maximum(qt - t0 - DELAY, 0), side="left")
            rt = np.concatenate([(hi_k - lo_k)[:, None], cum[hi_k] - cum[lo_k]], 1).astype(np.float32)
            dense = dense_features(rt, ytot[itn], np.repeat(upos[lo:hi], C), np.zeros(n * C), np.repeat(n_prev[lo:hi], C),
                                   prior_ctr, prior_lv)
            age = np.clip(a.day - items.day[itn].astype(np.int64), 0, 7)
            hist_t = torch.from_numpy(ev.hist[lo:hi]).to(DEV).long()
            hlv = torch.from_numpy(ev.hist_lv[lo:hi]).to(DEV).long()
            b = {"item": flat.clamp(min=0), "dense": torch.from_numpy(dense).to(DEV).float(),
                 "age": torch.from_numpy(age).to(DEV).long(),
                 "hour": torch.from_numpy(np.repeat(hour[lo:hi], C)).to(DEV).long(),
                 "hist": hist_t.repeat_interleave(C, 0), "hlv": hlv.repeat_interleave(C, 0)}
            p, _ = ranker.probs_and_losses(ranker.heads(ranker.shared(feats, b)), torch.zeros(n * C, 4, device=DEV))
            p = torch.where(ok.unsqueeze(1), p, torch.full_like(p, float("nan")))
            out[lo:hi] = p.view(n, C, 4)
            e = torch.from_numpy(np.log1p(rt[:, 0])).to(DEV).float()
            expo[lo:hi] = torch.where(ok, e, torch.full_like(e, float("nan"))).view(n, C)
        return out, expo

    res = {"config": vars(a), "candidate": {"variant": variant, "hot": af200, "fresh": bf200, "w": w},
           "fusion_alpha": [al, ak, ah]}
    store = {}
    for split in ("tune", "test"):
        ev = sets[split]
        t = time.time()
        main_l, uvec = collect_main(ev)
        tgt = canon(torch.from_numpy(ev.target.astype(np.int64)).to(DEV))
        qtime = first_click_times(z, ev.users)
        hot, fr = collect_rt(ev, qtime, uvec)
        lv = D.target_long_view(lg, ev.users)
        log(f"{split}：召回各路收集完（{time.time() - t:.0f}s）")
        # 不经过精排：每个 k 的全部配额组合
        base = {}
        for k in ks:
            for af in GRID_A:
                for bf in GRID_B:
                    h_, _ = merge_hit([fr, hot, main_l], [int(round(k * bf)), int(round(k * af)), k], k, tgt)
                    base[f"K{k}|hot{af}|fresh{bf}"] = h_.cpu().numpy()
        # 召回 200 个候选 -> 精排
        _, cand = merge_hit([fr, hot, main_l], [int(round(200 * bf200)), int(round(200 * af200)), 200], 200, tgt)
        # merge_hit 返回的 keys 可能比 200 列多（被去重 / 截断的位置是 -1），压紧到前 200 个有效
        valid = cand >= 0
        o = torch.argsort((~valid).int(), dim=1, stable=True)[:, :200]
        cand = cand.gather(1, o)
        t = time.time()
        P, expo = rank_candidates(ev, cand, qtime)
        log(f"{split}：精排打分完（{time.time() - t:.0f}s）")
        lp = torch.log(P.clamp(1e-7, 1))
        fused = lp[..., 0] + al * lp[..., 1] + ak * lp[..., 2] + ah * lp[..., 3]
        # 离线目标 = 被线上系统曝光 × 曝光后点击；精排只学了后者，这里补一个曝光倾向项，β 在调参集上选
        scores = {"pctr": lp[..., 0], "fused": fused, "expo_only": expo}
        for beta in BETAS:
            scores[f"pctr+expo{beta}"] = lp[..., 0] + beta * expo
            scores[f"fused+expo{beta}"] = fused + beta * expo
        rk = {}
        for name, s in scores.items():
            s = torch.nan_to_num(s, nan=float("-inf"))
            top = cand.gather(1, s.argsort(1, descending=True))
            eq = (top == tgt.unsqueeze(1)) & (top >= 0)
            r = torch.where(eq.any(1), eq.float().argmax(1), torch.full_like(tgt, -1)).cpu().numpy()
            rk[name] = r
        cand_hit = ((cand == tgt.unsqueeze(1)) & (cand >= 0)).any(1).cpu().numpy()
        store[split] = {"base": base, "rk": rk, "lv": lv, "cand_hit": cand_hit}
        del main_l, uvec, hot, fr, P, expo
        torch.cuda.empty_cache()

    te = store["test"]
    out = {"candidate_HR@200": round(float(te["cand_hit"].mean()), 5)}
    hr10 = lambda r: float(((r >= 0) & (r < 10)).mean())
    chosen = {}
    for fam in ("pctr", "fused"):
        b = max(BETAS, key=lambda x: hr10(store["tune"]["rk"][f"{fam}+expo{x}"]))
        chosen[fam] = b
    res["chosen_beta"] = chosen
    report = ["pctr", "fused", "expo_only", f"pctr+expo{chosen['pctr']}", f"fused+expo{chosen['fused']}"]
    for k in ks:
        keys = [x for x in store["tune"]["base"] if x.startswith(f"K{k}|")]
        best = max(keys, key=lambda x: store["tune"]["base"][x].mean())
        hb = te["base"][best]
        row = {"no_ranker": {"config": best, "HR": round(float(hb.mean()), 5),
                             "lv_target_HR": round(float(hb[te["lv"]].mean()), 5)}}
        for name in report:
            r = te["rk"][name]
            h = (r >= 0) & (r < k)
            row[name] = {"HR": round(float(h.mean()), 5), "lv_target_HR": round(float(h[te["lv"]].mean()), 5),
                         "vs_no_ranker": paired_boot(hb, h)}
        out[f"K{k}"] = row
        log(f"K={k}: 不精排 {row['no_ranker']['HR']:.4f}（{best}） " + "  ".join(
            f"{nm} {row[nm]['HR']:.4f}（{row[nm]['vs_no_ranker']['rel'] * 100:+.1f}% "
            f"[{row[nm]['vs_no_ranker']['rel_ci'][0] * 100:+.1f}, {row[nm]['vs_no_ranker']['rel_ci'][1] * 100:+.1f}]）"
            for nm in report))
    res["test"] = out
    res["minutes"] = round((time.time() - t_start) / 60, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log("完成", a.out, f"{res['minutes']} 分钟")


if __name__ == "__main__":
    main()
