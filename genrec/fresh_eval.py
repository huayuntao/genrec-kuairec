"""新视频通道评测（次日协议）。

背景：次日上线时，当天新发布的视频在训练里从没出现过；生成式和双塔对它们的命中都接近 0。
真实系统给新内容做冷启动时会用实时反馈，这里只用“查询所在小时之前”的点击，避免泄漏。

新视频通道的打分方式（都只在当天新视频里选，并屏蔽用户看过的）：
  gen_beam     生成式 beam 只在新视频前缀树里搜
  rt_pop       实时热度：截至上一个整点，当天的点击数
  interest     兴趣簇：生成式模型对 SID 前两层的概率 log P(c1, c2)
  interest+rt  兴趣簇 + w * log(1 + 实时热度)，w 在调参集上选
  dot / dot+rt 双塔分数（可选，需要 --dot-ckpt），以及加实时热度
主召回与保量合并：最终前 K = 主召回前 K-q 个 + 新视频通道前 q 个（按 SID 去重）。

用法：python fresh_eval.py --ckpt ../../ckpt/nex_gen_d512.pt [--dot-ckpt ../../ckpt/nex_dot_d512.pt]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data as D
from decode import beam_search, hit_rank, metrics
from model import SeqRec
from train import DEV, Feats, banned_of, log, user_states
from trie import CODES, SidTrie


def take(ev: D.EvalSet, sel: np.ndarray) -> D.EvalSet:
    segs = [ev.ban_items[ev.ban_ptr[q]: ev.ban_ptr[q + 1]] for q in sel]
    ptr = np.zeros(len(sel) + 1, dtype=np.int64)
    ptr[1:] = np.cumsum([len(x) for x in segs])
    return D.EvalSet(ev.users[sel], ev.hist[sel], ev.hist_lv[sel], ev.hist_len[sel], ev.target[sel], ptr,
                     np.concatenate(segs) if segs else np.empty(0, np.int32))


def realtime_counts(proc: Path, day: int, items: D.Items, pool_np: np.ndarray):
    """按小时累计的点击数：C[h, j] = 第 day 天、第 h 小时之前，池内第 j 个物料被点击的次数。"""
    z = dict(np.load(proc / f"seq_day{day}.npz"))   # npz 是惰性读取，循环里反复取会每次重新解压整列
    t0 = (z["time"].min() // 3_600_000) * 3_600_000
    hour = ((z["time"] - t0) // 3_600_000).astype(np.int64)
    nh = int(hour.max()) + 2
    pos = np.full(items.n, -1, dtype=np.int64)
    pos[pool_np] = np.arange(len(pool_np))
    item = items.id2dense[z["item"]]
    m = (z["click"] == 1) & (pos[item] >= 0)
    flat = hour[m] * len(pool_np) + pos[item[m]]
    c = np.bincount(flat, minlength=nh * len(pool_np)).reshape(nh, len(pool_np)).astype(np.float32)
    C = np.zeros_like(c)
    C[1:] = np.cumsum(c, 0)[:-1]          # 严格早于第 h 小时
    return torch.from_numpy(C).to(DEV), t0, z


def query_hours(z, users: np.ndarray, t0: int) -> np.ndarray:
    """每个查询（用户当天第一次点击）的小时。"""
    uidx = np.searchsorted(z["users"], users)
    out = np.zeros(len(users), dtype=np.int64)
    for q, ui in enumerate(uidx):
        s, e = z["ptr"][ui], z["ptr"][ui + 1]
        first = s + np.nonzero(z["click"][s:e] == 1)[0][0]
        out[q] = (z["time"][first] - t0) // 3_600_000
    return out


@torch.no_grad()
def prefix_logp(model, h):
    """返回 log P(c1) [N,512] 与 log P(c1) + log P(c2 | c1) [N, 512*512]。"""
    N, d = h.shape
    lp1 = F.log_softmax(model.level_logits(h, torch.zeros_like(h), 0), -1)                  # [N,512]
    pe = model.prefix.weight[:CODES]                                                         # [512,d]
    lp2 = F.log_softmax(model.level_logits(h.unsqueeze(1), pe.unsqueeze(0).expand(N, -1, -1), 1), -1)
    return lp1, (lp1.unsqueeze(-1) + lp2).reshape(N, CODES * CODES)


@torch.no_grad()
def topk_chunked(score_fn, cand: torch.Tensor, K: int, brow, bitem, N: int, chunk: int = 200_000):
    """score_fn(lo, hi) -> [N, hi-lo]，对 cand[lo:hi] 打分；cand 已排序。返回前 K 的物料与分数。"""
    best_s = torch.full((N, K), float("-inf"), device=DEV)
    best_i = torch.full((N, K), -1, dtype=torch.long, device=DEV)
    for lo in range(0, len(cand), chunk):
        hi = min(lo + chunk, len(cand))
        sc = score_fn(lo, hi)
        idx = cand[lo:hi]
        p = torch.searchsorted(idx, bitem).clamp(max=len(idx) - 1)
        hit = idx[p] == bitem
        sc[brow[hit], p[hit]] = float("-inf")
        s2, i2 = sc.topk(min(K, hi - lo), dim=1)
        cs, ci = torch.cat([best_s, s2], 1), torch.cat([best_i, idx[i2]], 1)
        o = cs.topk(K, dim=1).indices
        best_s, best_i = cs.gather(1, o), ci.gather(1, o)
    return best_i, best_s


def load_model(path, items, a, head):
    m = SeqRec(a.d, a.layers, a.heads, a.L, head, True, True, 0, True).to(DEV)
    m.load_state_dict(torch.load(path, map_location=DEV))
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dot-ckpt", default="")
    ap.add_argument("--train-day", type=int, default=7)
    ap.add_argument("--day", type=int, default=8)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--test-n", type=int, default=30000)
    ap.add_argument("--tune-n", type=int, default=10000)
    ap.add_argument("--beam", type=int, default=200)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--weights", default="0,0.25,0.5,1,2,4,8")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(6)
    proc = Path(a.proc)
    items = D.load_items(proc)
    feats = Feats(items)
    gen = load_model(a.ckpt, items, a, "gen")
    dot = load_model(a.dot_ckpt, items, a, "dot") if a.dot_ckpt else None

    hist = D.History()
    hist.add_day(D.load_day(proc, a.train_day, items))
    lg = D.load_day(proc, a.day, items)
    ev_all = D.nextday_eval(hist, lg)
    perm = np.random.default_rng(0).permutation(len(ev_all.target))
    sets = {"tune": take(ev_all, np.sort(perm[: a.tune_n])),
            "test": take(ev_all, np.sort(perm[a.tune_n: a.tune_n + a.test_n]))}
    pool_np = items.pool(a.day)
    fresh_np = np.sort(pool_np[items.day[pool_np] == a.day])
    C, t0, z = realtime_counts(proc, a.day, items, pool_np)
    pos = torch.full((items.n,), -1, dtype=torch.long, device=DEV)
    pos[torch.from_numpy(pool_np.astype(np.int64)).to(DEV)] = torch.arange(len(pool_np), device=DEV)
    pool = torch.from_numpy(pool_np.astype(np.int64)).to(DEV)
    fresh = torch.from_numpy(fresh_np.astype(np.int64)).to(DEV)
    fresh_pos = pos[fresh]
    fresh_c12 = (feats.sid[fresh, 0].long() * CODES + feats.sid[fresh, 1].long())
    fresh_c1 = feats.sid[fresh, 0].long()
    trie = SidTrie(items.sid, pool_np, items.n, device=DEV)
    ftrie = SidTrie(items.sid, fresh_np, items.n, device=DEV)
    log(f"池 {len(pool_np):,}，当天新视频 {len(fresh_np):,}，小时数 {C.shape[0]}")
    weights = [float(x) for x in a.weights.split(",")]
    QS = (5, 10, 20, 50)
    pool_vec = None
    if dot is not None:
        with torch.no_grad():
            pool_vec = torch.cat([dot.item_vec(*feats.get(pool[i: i + 50_000]), pool[i: i + 50_000]).half()
                                  for i in range(0, len(pool), 50_000)])
        log(f"双塔物料向量 {tuple(pool_vec.shape)}")

    def run(ev: D.EvalSet, w_int: list, w_int1: list, w_dot: list, keep_lists: bool):
        """w_int / w_dot：兴趣簇 + 实时热度、双塔 + 实时热度要试的权重。"""
        hours = torch.from_numpy(query_hours(z, ev.users, t0)).to(DEV).clamp(max=C.shape[0] - 1)
        is_fresh = torch.from_numpy(items.day[ev.target] == a.day).to(DEV)
        tgt_codes = torch.from_numpy(items.sid[ev.target].astype(np.int64)).to(DEV)
        ranks, lists = {}, {}
        K = 64          # 新视频通道保留 64 个，够 K=200、q=30% 的保量

        def record(name, codes, scores, tc):
            ranks.setdefault(name, []).append(hit_rank(codes, scores, tc).cpu())
            if keep_lists:
                lists.setdefault(name, []).append((codes.cpu(), scores.cpu()))

        for lo in range(0, len(ev.target), a.bs):
            hi = min(lo + a.bs, len(ev.target))
            N = hi - lo
            h = user_states(gen, feats, ev, lo, hi)
            brow, bitem = banned_of(ev, lo, hi)
            tc, hr = tgt_codes[lo:hi], hours[lo:hi]
            rt_pool = lambda l2, h2: C[:, l2:h2][hr]
            rt_fresh = lambda l2, h2: torch.log1p(C[:, fresh_pos[l2:h2]][hr])
            # 主召回
            mc, ms = beam_search(gen, h, a.beam, trie, trie.banned_index(brow, bitem))
            record("main:gen", mc, ms, tc)
            ri, rs = topk_chunked(rt_pool, pool, a.beam, brow, bitem, N)
            record("main:rt_pop_all", feats.sid[ri.clamp(min=0)].long(), rs, tc)
            udot = None
            if dot is not None:
                udot = dot.user_vec(user_states(dot, feats, ev, lo, hi))
                di, ds = topk_chunked(lambda l2, h2: udot @ pool_vec[l2:h2].float().T, pool, a.beam, brow, bitem, N)
                record("main:dot", feats.sid[di.clamp(min=0)].long(), ds, tc)
            # 新视频通道
            fc, fs = beam_search(gen, h, 100, ftrie, ftrie.banned_index(brow, bitem))
            record("fresh:gen_beam", fc[:, :K], fs[:, :K], tc)
            lp1, lp = prefix_logp(gen, h)
            interest = lambda l2, h2: lp.gather(1, fresh_c12[l2:h2].unsqueeze(0).expand(N, -1))
            interest1 = lambda l2, h2: lp1.gather(1, fresh_c1[l2:h2].unsqueeze(0).expand(N, -1))
            cfgs = {"rt_pop": rt_fresh, "interest": interest, "interest1": interest1}
            for w in w_int:
                cfgs[f"interest+rt{w}"] = lambda l2, h2, w=w: interest(l2, h2) + w * rt_fresh(l2, h2)
            for w in w_int1:
                cfgs[f"interest1+rt{w}"] = lambda l2, h2, w=w: interest1(l2, h2) + w * rt_fresh(l2, h2)
            if udot is not None:
                dfresh = lambda l2, h2: (udot @ pool_vec[fresh_pos[l2:h2]].float().T) / 0.05
                cfgs["dot"] = dfresh
                for w in w_dot:
                    cfgs[f"dot+rt{w}"] = lambda l2, h2, w=w: dfresh(l2, h2) + w * rt_fresh(l2, h2)
            for name, fn in cfgs.items():
                fi, fsc = topk_chunked(fn, fresh, K, brow, bitem, N)
                record(f"fresh:{name}", feats.sid[fi.clamp(min=0)].long(), fsc, tc)
        out = {"n": len(ev.target), "fresh_target_rate": float(is_fresh.float().mean())}
        isf = is_fresh.cpu().numpy()
        for name, rs in ranks.items():
            r = torch.cat(rs).numpy()
            if name.startswith("fresh:"):
                m = metrics(r[isf], ks=QS)
                out[name] = {k: round(float(v), 5) for k, v in m.items() if k.startswith("HR")}
            else:
                m = metrics(r)
                out[name] = {k: round(float(v), 5) for k, v in m.items()}
                out[name]["fresh_target_HR@50"] = round(float(metrics(r[isf])["HR@50"]), 5)
        return out, lists, tgt_codes.cpu(), is_fresh.cpu()

    res = {}
    log("调参集")
    res["tune"], _, _, _ = run(sets["tune"], weights, weights, weights if dot is not None else [], keep_lists=False)
    for k, v in res["tune"].items():
        if k.startswith("fresh:"):
            log(f"  {k:24s} " + " ".join(f"{m} {x:.4f}" for m, x in v.items()))
    # 两种组合各自选新视频目标 HR@10 最好的权重
    best = {}
    for fam in ("interest+rt", "interest1+rt", "dot+rt"):
        cands = {k: v["HR@10"] for k, v in res["tune"].items() if k.startswith(f"fresh:{fam}")}
        if cands:
            best[fam] = float(max(cands, key=cands.get).split("rt")[-1])
    res["chosen"] = best
    log(f"选定权重：{best}")
    log("测试集")
    res["test"], lists, tgt_codes, is_fresh = run(
        sets["test"], [best["interest+rt"]], [best["interest1+rt"]], [best["dot+rt"]] if "dot+rt" in best else [],
        keep_lists=True)
    for k, v in res["test"].items():
        if isinstance(v, dict):
            log(f"  {k:24s} " + " ".join(f"{m} {x:.4f}" for m, x in v.items()
                                         if m in ("HR@5", "HR@10", "HR@20", "HR@50", "HR@200", "fresh_target_HR@50")))

    # 保量合并：主召回前 K-q + 新视频通道前 q
    isf = is_fresh.numpy()
    merge = {}
    for main_name in [n for n in ("main:gen", "main:dot") if n in lists]:
        mains = lists[main_name]
        for fresh_name in [k for k in lists if k.startswith("fresh:")]:
            fl = lists[fresh_name]
            for K in (50, 200):
                for frac in (0.0, 0.1, 0.2, 0.3):
                    q = int(round(K * frac))
                    rs = []
                    assert q <= fl[0][0].shape[1]
                    for (mc, ms), (fc, fs), lo in zip(mains, fl, range(0, len(is_fresh), a.bs)):
                        mc, ms, fc, fs = mc.to(DEV), ms.to(DEV), fc.to(DEV), fs.to(DEV)
                        tc = tgt_codes[lo: lo + len(mc)].to(DEV)
                        fcq, fsq = fc[:, :q], fs[:, :q]
                        dup = (mc.unsqueeze(2) == fcq.unsqueeze(1)).all(-1).any(-1) if q else torch.zeros_like(ms, dtype=torch.bool)
                        keep = ms.masked_fill(dup, float("-inf"))
                        o = keep.argsort(1, descending=True)[:, : K - q]
                        codes = torch.cat([mc.gather(1, o.unsqueeze(-1).expand(-1, -1, 8)), fcq], 1)
                        sc = torch.cat([keep.gather(1, o), fsq], 1)
                        hit = ((codes == tc.unsqueeze(1)).all(-1) & torch.isfinite(sc)).any(1)
                        rs.append(hit)
                    hit = torch.cat(rs).cpu().numpy()
                    merge[f"{main_name}|{fresh_name}|K{K}|q{frac}"] = {
                        "HR": round(float(hit.mean()), 5), "fresh_target_HR": round(float(hit[isf].mean()), 5),
                        "old_target_HR": round(float(hit[~isf].mean()), 5)}
    res["merge"] = merge
    for k, v in merge.items():
        if "|K50|" in k or "|K200|" in k:
            log(f"  {k:50s} HR {v['HR']:.4f} 新 {v['fresh_target_HR']:.4f} 老 {v['old_target_HR']:.4f}")
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log("完成", a.out)


if __name__ == "__main__":
    main()
