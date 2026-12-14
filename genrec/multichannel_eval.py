"""多路召回 + 配额合并（次日协议，第 t 天训练、第 t+1 天评测）。

三路：
  gen    生成式召回（池约束 + 已看屏蔽，beam 200）
  hot    实时热门：截至查询所在小时的上一个整点，当天点击数最多的物料（全池）
  fresh  新视频通道：双塔分 / 0.05 + w·log(1 + 实时点击数)，只在当天新视频里选（w 沿用 fresh_eval 在调参集上选出的值）
最终前 K = 按优先级 fresh 前 b 个 → hot 前 a 个 → gen 依次补满，按 SID 去重。
(a, b) 在调参集上选，测试集报告；同时给出全部配额组合的测试结果，画“新内容占比 vs 命中率”的曲线。

对照：只用一路（gen / dot / hot），以及 fresh_eval 里的两路合并。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import data as D
from decode import beam_search
from fresh_eval import query_hours, realtime_counts, take, topk_chunked
from model import SeqRec
from train import DEV, Feats, banned_of, log, user_states
from trie import SidTrie


def load(path, head, a):
    m = SeqRec(a.d, a.layers, a.heads, a.L, head, True, True, 0, True).to(DEV)
    m.load_state_dict(torch.load(path, map_location=DEV))
    return m.eval()


def merge_hit(chans, quotas, K, tgt):
    """chans：按优先级排好的 [(keys [N,M], n_take)]；keys 为规范化物料 id，-1 表示无效。
    返回 (是否命中 [N]，列表里新视频占比所需的 keys [N,K])。"""
    parts = [keys[:, :n] for keys, n in zip(chans, quotas)]
    allk = torch.cat(parts, 1)                                     # [N,M]
    N, M = allk.shape
    valid = allk >= 0
    # 每行第一次出现的位置
    srt, order = allk.sort(dim=1, stable=True)
    first_sorted = torch.ones_like(srt, dtype=torch.bool)
    first_sorted[:, 1:] = srt[:, 1:] != srt[:, :-1]
    first = torch.zeros_like(first_sorted)
    first.scatter_(1, order, first_sorted)
    keep = valid & first
    keep = keep & (keep.cumsum(1) <= K)
    hit = (keep & (allk == tgt.unsqueeze(1))).any(1)
    return hit, allk.masked_fill(~keep, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--gen-ckpt", required=True)
    ap.add_argument("--dot-ckpt", required=True)
    ap.add_argument("--train-day", type=int, default=7)
    ap.add_argument("--day", type=int, default=8)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--tune-n", type=int, default=10000)
    ap.add_argument("--test-n", type=int, default=30000)
    ap.add_argument("--w", type=float, default=2.0, help="新视频通道里实时热度的权重（fresh_eval 选出的值）")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(6)
    proc = Path(a.proc)
    items = D.load_items(proc)
    feats = Feats(items)
    gen, dot = load(a.gen_ckpt, "gen", a), load(a.dot_ckpt, "dot", a)
    hist = D.History()
    hist.add_day(D.load_day(proc, a.train_day, items))
    ev_all = D.nextday_eval(hist, D.load_day(proc, a.day, items))
    perm = np.random.default_rng(0).permutation(len(ev_all.target))     # 与 fresh_eval 相同的划分
    sets = {"tune": take(ev_all, np.sort(perm[: a.tune_n])),
            "test": take(ev_all, np.sort(perm[a.tune_n: a.tune_n + a.test_n]))}
    pool_np = items.pool(a.day)
    fresh_np = np.sort(pool_np[items.day[pool_np] == a.day])
    C, t0, z = realtime_counts(proc, a.day, items, pool_np)
    pool = torch.from_numpy(pool_np.astype(np.int64)).to(DEV)
    fresh = torch.from_numpy(fresh_np.astype(np.int64)).to(DEV)
    pos = torch.full((items.n,), -1, dtype=torch.long, device=DEV)
    pos[pool] = torch.arange(len(pool), device=DEV)
    fresh_pos = pos[fresh]
    trie = SidTrie(items.sid, pool_np, items.n, device=DEV)
    # 叶子节点（规范化后的 SID）是否是当天新视频
    leaf_fresh = torch.zeros(trie.n_nodes[-1], dtype=torch.bool, device=DEV)
    leaf_fresh[trie.path[fresh, -1]] = True
    with torch.no_grad():
        pool_vec = torch.cat([dot.item_vec(*feats.get(pool[i: i + 50_000]), pool[i: i + 50_000]).half()
                              for i in range(0, len(pool), 50_000)])

    def canon_items(idx):
        """物料 -> 同 SID 的规范物料（前缀树叶子），同 SID 视为同一个；-1 保持 -1。"""
        c = trie.lookup(feats.sid[idx.clamp(min=0)].long().reshape(-1, 8)).view(idx.shape)
        return c.masked_fill(idx < 0, -1)

    def collect(ev):
        hours = torch.from_numpy(query_hours(z, ev.users, t0)).to(DEV).clamp(max=C.shape[0] - 1)
        tgt = canon_items(torch.from_numpy(ev.target.astype(np.int64)).to(DEV))
        out = {"gen": [], "dot": [], "hot": [], "fresh": []}
        for lo in range(0, len(ev.target), a.bs):
            hi = min(lo + a.bs, len(ev.target))
            N = hi - lo
            brow, bitem = banned_of(ev, lo, hi)
            hr = hours[lo:hi]
            with torch.no_grad():
                h = user_states(gen, feats, ev, lo, hi)
                c, s = beam_search(gen, h, 200, trie, trie.banned_index(brow, bitem))
                g = trie.lookup(c.reshape(-1, 8)).view(c.shape[:2])
                out["gen"].append(g.masked_fill(~torch.isfinite(s), -1))
                u = dot.user_vec(user_states(dot, feats, ev, lo, hi))
                di, _ = topk_chunked(lambda l2, h2: u @ pool_vec[l2:h2].float().T, pool, 200, brow, bitem, N)
                out["dot"].append(canon_items(di))
                hi_, _ = topk_chunked(lambda l2, h2: C[:, l2:h2][hr], pool, 200, brow, bitem, N)
                out["hot"].append(canon_items(hi_))
                fi, _ = topk_chunked(lambda l2, h2: (u @ pool_vec[fresh_pos[l2:h2]].float().T) / 0.05
                                     + a.w * torch.log1p(C[:, fresh_pos[l2:h2]][hr]), fresh, 100, brow, bitem, N)
                out["fresh"].append(canon_items(fi))
        return {k: torch.cat(v) for k, v in out.items()}, tgt

    def evaluate(L, tgt, isf, main, K, a_frac, b_frac):
        na, nb = int(round(K * a_frac)), int(round(K * b_frac))
        hit, keys = merge_hit([L["fresh"], L["hot"], L[main]], [nb, na, K], K, tgt)
        valid = keys >= 0
        share = (leaf_fresh[keys.clamp(min=0)] & valid).sum(1).float() / valid.sum(1).clamp(min=1)
        h = hit.float()
        return {"HR": round(h.mean().item(), 5), "fresh_target_HR": round(h[isf].mean().item(), 5),
                "old_target_HR": round(h[~isf].mean().item(), 5), "fresh_share": round(share.mean().item(), 4)}

    res = {"config": vars(a)}
    grid_a = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    grid_b = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    for split in ("tune", "test"):
        ev = sets[split]
        log(f"{split}：收集各路候选（{len(ev.target):,} 个查询）")
        L, tgt = collect(ev)
        isf = torch.from_numpy(items.day[ev.target] == a.day).to(DEV)
        r = {}
        for main in ("gen", "dot"):
            for K in (50, 200):
                for af in grid_a:
                    for bf in grid_b:
                        r[f"{main}|K{K}|hot{af}|fresh{bf}"] = evaluate(L, tgt, isf, main, K, af, bf)
        for K in (50, 200):   # 只用实时热门
            r[f"hot_only|K{K}"] = evaluate(L, tgt, isf, "hot", K, 0.0, 0.0)
        res[split] = r
    # 在调参集上为每个 (主路, K) 选配额
    chosen = {}
    for main in ("gen", "dot"):
        for K in (50, 200):
            keys = [k for k in res["tune"] if k.startswith(f"{main}|K{K}|")]
            best = max(keys, key=lambda k: res["tune"][k]["HR"])
            chosen[f"{main}|K{K}"] = {"config": best, "tune": res["tune"][best], "test": res["test"][best],
                                      "single_channel_test": res["test"][f"{main}|K{K}|hot0.0|fresh0.0"],
                                      "hot_only_test": res["test"][f"hot_only|K{K}"]}
            c = chosen[f"{main}|K{K}"]
            log(f"{main} K={K}: 选定 {best}  测试 HR {c['test']['HR']:.4f}（单路 {c['single_channel_test']['HR']:.4f}，"
                f"实时热门 {c['hot_only_test']['HR']:.4f}），新视频目标 {c['test']['fresh_target_HR']:.4f}，"
                f"新内容占比 {c['test']['fresh_share']:.3f}")
    res["chosen"] = chosen
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log("完成", a.out)


if __name__ == "__main__":
    main()
