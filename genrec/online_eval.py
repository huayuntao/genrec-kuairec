"""次日上线的多路召回评测，可以逐天跑（第 t 天及以前训练，第 t+1 天评测）。

三路召回按配额合并（与 multichannel_eval.py 相同）：主召回（生成式或双塔）+ 实时热门 + 新视频通道。
相对 multichannel_eval.py 新增：

1. 实时热度的几种算法，都只用查询时刻之前的点击（不泄漏），热门通道和新视频通道用同一种：
     m60        截至上一个整点，当天累计点击数（原来的做法）
     m5         截至上一个 5 分钟整点，当天累计点击数
     m5_d30     截至上一个 5 分钟整点，指数衰减（时间常数 30 分钟）后的点击数
     m5_d120    同上，时间常数 120 分钟
   查询时刻 = 用户当天第一次点击的时间，向下取整到对应粒度。
   新视频通道的权重 w 按每种热度分别在调参集上选（新视频目标的 HR@50）。
2. 逐查询保存命中，给出配对 bootstrap 95% 置信区间。
3. 按目标点击是否长播（有效播放）拆开报告命中率。
4. 个性化配额：按用户历史上点击“当天发布视频”的比例分 3 档，每档各选一组 (热门, 新视频) 配额；
   在“平均新内容占比 >= X”的约束下，与全体用户统一配额比较。档位阈值和配额都只在调参集上定。

用法：
  python online_eval.py --gen-ckpt ../ckpt/nex_gen_d512.pt --dot-ckpt ../ckpt/nex_dot_d512.pt \
      --train-day 7 --day 8 --out ../results/online_d8.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import data as D
from decode import beam_search
from fresh_eval import take, topk_chunked
from multichannel_eval import load, merge_hit
from train import DEV, Feats, banned_of, log, pool_vectors, user_states
from trie import SidTrie

GRID_A = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]     # 热门配额
GRID_B = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]                    # 新视频配额
FRESH_K = 100                                              # 新视频通道保留的条数（K=200、配额 0.5 时够用）
RT_ONLY = 1000.0                                           # “只看实时热度”：权重大到双塔分只用来打破并列


def parse_variant(name: str):
    """m60 / m5 / m5_d30 -> (粒度毫秒, 衰减时间常数毫秒或 None)"""
    parts = name.split("_")
    step = int(parts[0][1:]) * 60_000
    tau = int(parts[1][1:]) * 60_000 if len(parts) > 1 else None
    return step, tau


def first_click_times(z, users: np.ndarray) -> np.ndarray:
    uidx = np.searchsorted(z["users"], users)
    out = np.zeros(len(users), dtype=np.int64)
    for q, ui in enumerate(uidx):
        s, e = z["ptr"][ui], z["ptr"][ui + 1]
        out[q] = z["time"][s + np.nonzero(z["click"][s:e] == 1)[0][0]]
    return out


def ban_of_sel(ev: D.EvalSet, sel: np.ndarray):
    segs = [ev.ban_items[ev.ban_ptr[q]: ev.ban_ptr[q + 1]] for q in sel]
    rows = np.repeat(np.arange(len(sel)), [len(s) for s in segs])
    items = np.concatenate(segs) if segs else np.empty(0, np.int32)
    return torch.from_numpy(rows).to(DEV).long(), torch.from_numpy(items.astype(np.int64)).to(DEV)


def ranks_of(keys: torch.Tensor, tgt: torch.Tensor) -> np.ndarray:
    eq = keys == tgt.unsqueeze(1)
    r = torch.where(eq.any(1), eq.float().argmax(1), torch.full_like(tgt, -1))
    return r.cpu().numpy()


def hr(r: np.ndarray, k: int, mask=None) -> float:
    if mask is not None:
        r = r[mask]
    return float(((r >= 0) & (r < k)).mean()) if len(r) else float("nan")


def paired_boot(a: np.ndarray, b: np.ndarray, B: int = 2000, seed: int = 0) -> dict:
    """b 相对 a 的提升：均值差与相对提升（b/a-1）的点估计和 95% 置信区间（配对 bootstrap，按查询重采样）。"""
    a, b = a.astype(np.float64), b.astype(np.float64)
    n = len(a)
    rng = np.random.default_rng(seed)
    diffs, rels = [], []
    for _ in range(0, B, 100):
        idx = rng.integers(0, n, (100, n))
        ma, mb = a[idx].mean(1), b[idx].mean(1)
        diffs.append(mb - ma)
        rels.append(mb / np.maximum(ma, 1e-12) - 1)
    diffs, rels = np.concatenate(diffs), np.concatenate(rels)
    return {"a": round(a.mean(), 5), "b": round(b.mean(), 5), "diff": round(b.mean() - a.mean(), 5),
            "diff_ci": [round(float(x), 5) for x in np.percentile(diffs, [2.5, 97.5])],
            "rel": round(b.mean() / max(a.mean(), 1e-12) - 1, 4),
            "rel_ci": [round(float(x), 4) for x in np.percentile(rels, [2.5, 97.5])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--gen-ckpt", required=True)
    ap.add_argument("--dot-ckpt", required=True)
    ap.add_argument("--first-day", type=int, default=7, help="历史从这一天开始累积")
    ap.add_argument("--train-day", type=int, default=7)
    ap.add_argument("--day", type=int, default=8)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--tune-n", type=int, default=10000)
    ap.add_argument("--test-n", type=int, default=30000)
    ap.add_argument("--variants", default="m60,m5,m5_d30,m5_d120")
    ap.add_argument("--ws", default="0.5,1,2,4,8", help="新视频通道里实时热度权重的候选")
    ap.add_argument("--share-ge", default="0.4,0.5,0.6", help="新内容占比下限（生态要求）")
    ap.add_argument("--share-le", default="0.1,0.2,0.3", help="新内容占比上限（控制新内容风险）")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(6)
    t_start = time.time()
    proc = Path(a.proc)
    items = D.load_items(proc)
    feats = Feats(items)
    gen, dot = load(a.gen_ckpt, "gen", a), load(a.dot_ckpt, "dot", a)

    hist = D.History()
    for d in range(a.first_day, a.train_day + 1):
        hist.add_day(D.load_day(proc, d, items), items.day)
        log(f"历史：day{d}")
    lg = D.load_day(proc, a.day, items)
    ev_all = D.nextday_eval(hist, lg)
    perm = np.random.default_rng(0).permutation(len(ev_all.target))     # 与 fresh_eval / multichannel_eval 相同的划分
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
    leaf_fresh = torch.zeros(trie.n_nodes[-1], dtype=torch.bool, device=DEV)
    leaf_fresh[trie.path[fresh, -1]] = True
    pool_vec = pool_vectors(dot, feats, pool)
    # 当天池内物料的点击事件，按时间排序
    ev_item = items.id2dense[z["item"]]
    pos_np = np.full(items.n, -1, dtype=np.int64)
    pos_np[pool_np] = np.arange(len(pool_np))
    m = (z["click"] == 1) & (pos_np[ev_item] >= 0)
    order = np.argsort(z["time"][m], kind="stable")
    clk_t = z["time"][m][order].astype(np.int64)
    clk_p = torch.from_numpy(pos_np[ev_item[m]][order]).to(DEV)
    clk_t_gpu = torch.from_numpy(clk_t).to(DEV)
    t0 = (int(z["time"].min()) // 3_600_000) * 3_600_000
    variants = a.variants.split(",")
    ws = [float(x) for x in a.ws.split(",")]
    log(f"池 {len(pool_np):,}，当天新视频 {len(fresh_np):,}，池内点击 {len(clk_t):,}；"
        f"查询 tune {len(sets['tune'].target):,} / test {len(sets['test'].target):,}")

    def canon(idx):
        c = trie.lookup(feats.sid[idx.clamp(min=0)].long().reshape(-1, 8)).view(idx.shape)
        return c.masked_fill(idx < 0, -1)

    @torch.no_grad()
    def collect_main(ev):
        out = {"gen": [], "dot": []}
        uvec = []
        for lo in range(0, len(ev.target), a.bs):
            hi = min(lo + a.bs, len(ev.target))
            brow, bitem = banned_of(ev, lo, hi)
            h = user_states(gen, feats, ev, lo, hi)
            c, s = beam_search(gen, h, 200, trie, trie.banned_index(brow, bitem))
            g = trie.lookup(c.reshape(-1, 8)).view(c.shape[:2])
            out["gen"].append(g.masked_fill(~torch.isfinite(s), -1))
            u = dot.user_vec(user_states(dot, feats, ev, lo, hi))
            uvec.append(u)
            di, _ = topk_chunked(lambda l2, h2: u @ pool_vec[l2:h2].float().T, pool, 200, brow, bitem, hi - lo)
            out["dot"].append(canon(di))
        return {k: torch.cat(v) for k, v in out.items()}, torch.cat(uvec)

    @torch.no_grad()
    def fresh_topk(u, S, wlist, brow, bitem, chunk=200_000):
        N = u.shape[0]
        best = {w: (torch.full((N, FRESH_K), float("-inf"), device=DEV),
                    torch.full((N, FRESH_K), -1, dtype=torch.long, device=DEV)) for w in wlist}
        for lo in range(0, len(fresh), chunk):
            hi = min(lo + chunk, len(fresh))
            idx = fresh[lo:hi]
            dsc = (u @ pool_vec[fresh_pos[lo:hi]].float().T) / 0.05
            p = torch.searchsorted(idx, bitem).clamp(max=len(idx) - 1)
            hit = idx[p] == bitem
            dsc[brow[hit], p[hit]] = float("-inf")
            r = torch.log1p(S[fresh_pos[lo:hi]]).unsqueeze(0)
            for w in wlist:
                s2, i2 = (dsc + w * r).topk(min(FRESH_K, hi - lo), dim=1)
                bs_, bi_ = best[w]
                cs, ci = torch.cat([bs_, s2], 1), torch.cat([bi_, idx[i2]], 1)
                o = cs.topk(FRESH_K, dim=1).indices
                best[w] = (cs.gather(1, o), ci.gather(1, o))
        return {w: best[w][1] for w in wlist}

    @torch.no_grad()
    def collect_rt(ev, qtime, uvec, variant, wlist):
        """按查询时刻排序，流式维护热度向量；返回热门通道 [Q,200] 与各个 w 的新视频通道 [Q,FRESH_K]（规范化物料）。"""
        step, tau = parse_variant(variant)
        bound = t0 + (qtime - t0) // step * step
        order = np.argsort(bound, kind="stable")
        Q = len(qtime)
        hot = torch.full((Q, 200), -1, dtype=torch.long, device=DEV)
        fr = {w: torch.full((Q, FRESH_K), -1, dtype=torch.long, device=DEV) for w in wlist}
        S = torch.zeros(len(pool_np), device=DEV)
        j, prev = 0, None
        ub, starts = np.unique(bound[order], return_index=True)
        ends = np.append(starts[1:], Q)
        for b, s0, e0 in zip(ub.tolist(), starts.tolist(), ends.tolist()):
            k = int(np.searchsorted(clk_t, b, side="left"))     # 只统计 time < b 的点击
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
                for w, fi in fresh_topk(uvec[st], S, wlist, brow, bitem).items():
                    fr[w][st] = canon(fi)
        return hot, fr

    res = {"config": vars(a)}
    store = {}
    for split in ("tune", "test"):
        ev = sets[split]
        t = time.time()
        L, uvec = collect_main(ev)
        tgt = canon(torch.from_numpy(ev.target.astype(np.int64)).to(DEV))
        isf_np = items.day[ev.target] == a.day
        lv_np = D.target_long_view(lg, ev.users)
        qtime = first_click_times(z, ev.users)
        ratio = np.array([hist.n_fresh.get(int(u), 0) / max(hist.n_click.get(int(u), 0), 1) for u in ev.users])
        log(f"{split}：主召回收集完（{time.time() - t:.0f}s），新视频目标 {isf_np.mean():.3f}，长播目标 {lv_np.mean():.3f}")
        info = {"n": int(len(ev.target)), "fresh_target_rate": round(float(isf_np.mean()), 4),
                "lv_target_rate": round(float(lv_np.mean()), 4), "fresh_ratio_mean": round(float(ratio.mean()), 4)}
        chans = {}
        for v in variants:
            t = time.time()
            wl = (ws + [RT_ONLY]) if split == "tune" else [res["w"][v], RT_ONLY]
            hot, fr = collect_rt(ev, qtime, uvec, v, wl)
            chans[v] = (hot, fr)
            fstat = {}
            for w, keys in fr.items():
                r = ranks_of(keys, tgt)
                fstat["rt_only" if w == RT_ONLY else f"w{w}"] = {f"HR@{k}": round(hr(r, k, isf_np), 5) for k in (10, 50, 100)}
            info[f"fresh_channel|{v}"] = fstat
            log(f"  {v}：热门 + 新视频通道（{time.time() - t:.0f}s） " +
                " ".join(f"{k} {x['HR@50']:.4f}" for k, x in fstat.items()))
        if split == "tune":
            res["w"] = {}
            for v in variants:
                st = info[f"fresh_channel|{v}"]
                res["w"][v] = max(ws, key=lambda w: st[f"w{w}"]["HR@50"])
            log(f"选定新视频通道权重 {res['w']}")
        # 全部配额组合
        hits, shares = {}, {}
        isf = torch.from_numpy(isf_np).to(DEV)
        for v in variants:
            hot, fr = chans[v]
            fkeys = fr[res["w"][v]]
            for main in ("gen", "dot"):
                for K in (50, 200):
                    for af in GRID_A:
                        for bf in GRID_B:
                            na, nb = int(round(K * af)), int(round(K * bf))
                            h_, keys = merge_hit([fkeys, hot, L[main]], [nb, na, K], K, tgt)
                            valid = keys >= 0
                            sh = (leaf_fresh[keys.clamp(min=0)] & valid).sum(1).float() / valid.sum(1).clamp(min=1)
                            key = f"{main}|K{K}|{v}|hot{af}|fresh{bf}"
                            hits[key], shares[key] = h_.cpu().numpy(), sh.cpu().numpy()
            for K in (50, 200):
                h_, _ = merge_hit([hot], [K], K, tgt)
                hits[f"hot_only|K{K}|{v}"] = h_.cpu().numpy()
        store[split] = {"hits": hits, "shares": shares, "isf": isf_np, "lv": lv_np, "ratio": ratio}
        res[split] = info
        del L, chans, uvec
        torch.cuda.empty_cache()

    def summ(split, key):
        s = store[split]
        h = s["hits"][key].astype(np.float64)
        out = {"HR": round(h.mean(), 5), "fresh_target_HR": round(h[s["isf"]].mean(), 5),
               "old_target_HR": round(h[~s["isf"]].mean(), 5), "lv_target_HR": round(h[s["lv"]].mean(), 5),
               "nonlv_target_HR": round(h[~s["lv"]].mean(), 5)}
        if key in s["shares"]:
            out["fresh_share"] = round(float(s["shares"][key].mean()), 4)
        return out

    # 每个 (主召回, K, 热度算法) 在调参集上选配额；再在热度算法之间按调参集选
    chosen, boot = {}, {}
    for main in ("gen", "dot"):
        for K in (50, 200):
            per_v = {}
            for v in variants:
                keys = [k for k in store["tune"]["hits"] if k.startswith(f"{main}|K{K}|{v}|")]
                best = max(keys, key=lambda k: store["tune"]["hits"][k].mean())
                per_v[v] = {"config": best, "tune": summ("tune", best), "test": summ("test", best),
                            "hot_only_test": summ("test", f"hot_only|K{K}|{v}")}
            best_v = max(variants, key=lambda v: per_v[v]["tune"]["HR"])
            single = f"{main}|K{K}|m60|hot0.0|fresh0.0"
            chosen[f"{main}|K{K}"] = {"per_variant": per_v, "best_variant": best_v,
                                      "single_channel_test": summ("test", single)}
            th = store["test"]["hits"]
            boot[f"{main}|K{K}"] = {
                "merged_vs_hot_only(m60)": paired_boot(th[f"hot_only|K{K}|m60"], th[per_v[best_v]["config"]]),
                "merged_vs_main_only": paired_boot(th[single], th[per_v[best_v]["config"]]),
                "merged(m60)_vs_hot_only(m60)": paired_boot(th[f"hot_only|K{K}|m60"], th[per_v["m60"]["config"]]),
                f"merged({best_v})_vs_merged(m60)": paired_boot(th[per_v["m60"]["config"]], th[per_v[best_v]["config"]]),
            }
            c = per_v[best_v]
            log(f"{main} K={K}: 热度 {best_v}，{c['config']}，测试 HR {c['test']['HR']:.4f}"
                f"（m60 {per_v['m60']['test']['HR']:.4f}，单路 {chosen[f'{main}|K{K}']['single_channel_test']['HR']:.4f}，"
                f"m60 热门 {per_v['m60']['hot_only_test']['HR']:.4f}），新内容占比 {c['test']['fresh_share']:.3f}")
    res["chosen"], res["bootstrap"] = chosen, boot

    # 个性化配额：按历史新视频点击比例分 3 档
    targets = [("ge", 0.0)] + [("ge", float(x)) for x in a.share_ge.split(",") if x] + \
              [("le", float(x)) for x in a.share_le.split(",") if x]
    q1, q2 = np.quantile(store["tune"]["ratio"], [1 / 3, 2 / 3])
    if q2 <= q1:
        q2 = q1 + 1e-9

    def bucket(r):
        return np.where(r <= q1, 0, np.where(r <= q2, 1, 2))

    pers = {"thresholds": [round(float(q1), 4), round(float(q2), 4)]}
    for main in ("gen", "dot"):
        for K in (50, 200):
            v = chosen[f"{main}|K{K}"]["best_variant"]
            cfgs = [f"{main}|K{K}|{v}|hot{af}|fresh{bf}" for af in GRID_A for bf in GRID_B]
            mats = {}
            for split in ("tune", "test"):
                s = store[split]
                bk = bucket(s["ratio"])
                H = np.stack([np.array([s["hits"][c][bk == b].sum() for c in cfgs]) for b in range(3)])   # [3,C]
                Sh = np.stack([np.array([s["shares"][c][bk == b].sum() for c in cfgs]) for b in range(3)])
                mats[split] = (H, Sh, len(bk), np.bincount(bk, minlength=3))
            H, Sh, n, nb = mats["tune"]
            totH = H[0][:, None, None] + H[1][None, :, None] + H[2][None, None, :]
            totS = Sh[0][:, None, None] + Sh[1][None, :, None] + Sh[2][None, None, :]
            Ht, Sht, nt, nbt = mats["test"]
            rows = {"bucket_sizes_tune": nb.tolist(), "bucket_sizes_test": nbt.tolist(),
                    "bucket_fresh_target_rate_test": [round(float(store["test"]["isf"][bucket(store["test"]["ratio"]) == b].mean()), 4)
                                                      for b in range(3)]}
            for op, X in targets:
                ok = (lambda s_: s_ >= X - 1e-9) if op == "ge" else (lambda s_: s_ <= X + 1e-9)
                gm = ok(Sh.sum(0) / n)
                if not gm.any():
                    continue
                g = int(np.argmax(np.where(gm, H.sum(0), -1)))
                pm = ok(totS / n)
                flat = np.where(pm, totH, -1).ravel()
                c0, c1, c2 = np.unravel_index(int(np.argmax(flat)), totH.shape)
                pick = (int(c0), int(c1), int(c2))
                glob_test = {"HR": round(float(Ht[:, g].sum() / nt), 5), "fresh_share": round(float(Sht[:, g].sum() / nt), 4)}
                pers_test = {"HR": round(float(sum(Ht[b, pick[b]] for b in range(3)) / nt), 5),
                             "fresh_share": round(float(sum(Sht[b, pick[b]] for b in range(3)) / nt), 4)}
                # 配对 bootstrap：同一批测试查询，统一配额 vs 个性化配额
                s = store["test"]
                bk = bucket(s["ratio"])
                hg = s["hits"][cfgs[g]]
                hp = np.zeros_like(hg)
                for b in range(3):
                    hp[bk == b] = s["hits"][cfgs[pick[b]]][bk == b]
                rows[f"share_{op}{X}"] = {"global": {"config": cfgs[g].split("|", 3)[-1], "test": glob_test},
                                       "personal": {"config": [cfgs[p].split("|", 3)[-1] for p in pick], "test": pers_test},
                                       "boot": paired_boot(hg, hp)}
                log(f"  个性化配额 {main} K={K} 占比 {op} {X}: 统一 {glob_test['HR']:.4f}（占比 {glob_test['fresh_share']:.3f}）"
                    f" 个性化 {pers_test['HR']:.4f}（占比 {pers_test['fresh_share']:.3f}） {[cfgs[p].split('|', 3)[-1] for p in pick]}")
            pers[f"{main}|K{K}"] = rows
    res["personalized_quota"] = pers
    res["minutes"] = round((time.time() - t_start) / 60, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    # 逐查询命中（测试集，选中的配置），留给跨天汇总
    keep = {}
    for k, c in chosen.items():
        main, K = k.split("|")
        keep[f"{k}|single"] = store["test"]["hits"][f"{main}|{K}|m60|hot0.0|fresh0.0"]
        for v, pv in c["per_variant"].items():
            keep[f"{k}|{v}|merged"] = store["test"]["hits"][pv["config"]]
            keep[f"hot_only|{K}|{v}"] = store["test"]["hits"][f"hot_only|{K}|{v}"]
    np.savez_compressed(str(Path(a.out).with_suffix(".npz")), isf=store["test"]["isf"], lv=store["test"]["lv"],
                        ratio=store["test"]["ratio"], **{k.replace("|", "__"): v for k, v in keep.items()})
    log("完成", a.out, f"{res['minutes']} 分钟")


if __name__ == "__main__":
    main()
