"""第六轮探针（官方协议验证集）：长尾和新视频两个问题上，召回侧的改法先在这里选取值。

1) 第五轮去偏主召回的副作用：先验只用查询日之前的点击，当天发布的视频点击数是 0，被当成“极冷门”大幅加分；
   昨天刚发布、刚火起来的视频被当成热门压分（官方协议发布 1 天的目标 −46%，发布 2 天 −80%）。
   比较三种先验：raw（第五轮）；yzero（上线不满 young-age+1 天的视频点击数记 0）；
   yneut（这些视频的点击数记成老视频的平均值：没有完整的历史，既不奖励也不惩罚）。
2) 第 2 层前缀展开通道在簇里怎么排序：第五轮只用与最近点击的内容余弦。这里比较余弦、生成式第 3 层的累计 log p
   （beam 展开第 3 层时本来就算了，不加开销）、第 3 层节点的热度惩罚、双塔分，各自按查询标准化后加权。

按目标的当天点击数（长尾 / 中部 / 头部）和发布天数分桶报告。只在验证集上跑；选出的取值再接进粗排，在测试集上评测。
用法：python r6_probe.py --day 8 --split val --n 30000 --out ../results/r6/val_d8
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data as D
from decode import beam_search
from multichannel_eval import load
from rerank import build_queries, subset
from tail import LeafEmb, expand_rows, leaf_range, node_prior, seg_topk, seg_z, user_profile
from train import DEV, Feats, banned_of, log, pool_vectors, user_states
from trie import SidTrie

K = 200
SCORERS = {  # (余弦, 第 3 层累计 log p, 第 3 层节点热度（减）, 双塔分)，各自按查询标准化
    "cos": (1, 0, 0, 0), "lp3": (0, 1, 0, 0), "lp3-pop.5": (0, 1, .5, 0), "lp3-pop1": (0, 1, 1, 0), "dot": (0, 0, 0, 1),
    "cos-pop.5": (1, 0, .5, 0), "cos+lp3.5": (1, .5, 0, 0), "cos+lp3": (1, 1, 0, 0), "cos+lp3-pop.5": (1, 1, .5, 0),
    "cos+lp3.5-pop.5": (1, .5, .5, 0), "cos+dot.5": (1, 0, 0, .5), "cos+dot": (1, 0, 0, 1),
    "cos+lp3+dot": (1, 1, 0, 1), "cos+lp3-pop.5+dot": (1, 1, .5, 1), "cos+lp3.5-pop.5+dot.5": (1, .5, .5, .5),
}


def masks(dc, age):
    m = {"all": np.ones(len(dc), dtype=bool), "longtail": dc <= 100, "mid": (dc > 100) & (dc <= 1000), "head": dc > 1000,
         "age0": age == 0, "age1": age == 1, "age2": age == 2, "age>=3": age >= 3}
    return m


def hit(r, k):
    return (r >= 0) & (r < k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--ckpt-dir", default="/root/autodl-tmp/jobprep/recsys/ckpt")
    ap.add_argument("--gen", default="off_gen_d512.pt")
    ap.add_argument("--dot", default="off_dot_d512.pt")
    ap.add_argument("--day", type=int, default=8)
    ap.add_argument("--first-day", type=int, default=7)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--alphas", default="0.1,0.2,0.3")
    ap.add_argument("--priors", default="raw,yzero,yneut")
    ap.add_argument("--young-age", type=int, default=1, help="发布天数 ≤ 这个值的视频算新视频")
    ap.add_argument("--tail-alpha", type=float, default=1.2)
    ap.add_argument("--tail-from", type=int, default=3)
    ap.add_argument("--exp-level", type=int, default=2)
    ap.add_argument("--exp-p", type=int, default=200)
    ap.add_argument("--S", type=int, default=20)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_all = time.time()
    proc = Path(a.proc)
    items = D.load_items(proc)
    feats = Feats(items)
    hist = D.History()
    prev = []
    for d in range(a.first_day, a.day):
        lg_d = D.load_day(proc, d, items)
        hist.add_day(lg_d, items.day)
        prev.append(lg_d.item[lg_d.click == 1])
    lg = D.load_day(proc, a.day, items)
    pool_np = items.pool(a.day)
    pool = torch.from_numpy(pool_np.astype(np.int64)).to(DEV)
    trie = SidTrie(items.sid, pool_np, items.n, device=DEV)
    nL = trie.n_nodes[-1]
    leaf_of = trie.path[:, -1].contiguous()
    rep = torch.full((nL,), -1, dtype=torch.long, device=DEV)
    rep[leaf_of[pool]] = pool
    lpath = trie.path[rep]
    iday = torch.from_numpy(items.day.astype(np.int64)).to(DEV)
    pc = leaf_of[torch.from_numpy(np.concatenate(prev).astype(np.int64)).to(DEV)]
    cnt = torch.bincount(pc[pc >= 0], minlength=nL).float()
    young = (a.day - iday[rep]) <= a.young_age
    cnts = {"raw": cnt, "yzero": cnt.masked_fill(young, 0.0), "yneut": torch.where(young, cnt[~young].mean(), cnt)}
    pri = {p: node_prior(trie, lpath, cnts[p], start=0) for p in a.priors.split(",")}
    p_raw = pri.get("raw") or node_prior(trie, lpath, cnt, start=0)
    p_tail = node_prior(trie, lpath, cnt, start=a.tail_from - 1)
    kx = a.exp_level - 1
    lo_k, hi_k = leaf_range(lpath, kx, trie.n_nodes[kx], nL)
    code_next = torch.from_numpy(items.sid[:, kx + 1].astype(np.int64)).to(DEV)[rep]    # 叶子在展开层下一层的码
    node_next = lpath[:, kx + 1]
    E = LeafEmb(feats.emb, rep)
    tc = leaf_of[torch.from_numpy(lg.item[lg.click == 1].astype(np.int64)).to(DEV)]
    day_clk = torch.bincount(tc[tc >= 0], minlength=nL)
    gen = load(Path(a.ckpt_dir) / a.gen, "gen", a)
    dot = load(Path(a.ckpt_dir) / a.dot, "dot", a)
    pvec = pool_vectors(dot, feats, pool)
    ppos = torch.full((items.n,), -1, dtype=torch.long, device=DEV)
    ppos[pool] = torch.arange(len(pool), device=DEV)
    log(f"池 {len(pool_np):,}，新视频叶子占 {float(young.float().mean()):.3f}，老视频平均点击 {float(cnt[~young].mean()):.2f}，"
        f"GPU 已用 {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB")

    ev, qpos = build_queries(hist, lg, "official", a.split)
    n_all = len(ev.target)
    ev, qpos = subset(ev, qpos, a.n, 0 if a.split == "test" else 1)
    Q = len(ev.target)
    log(f"day{a.day} {a.split}：查询 {n_all:,}，用 {Q:,}")
    alphas = [float(x) for x in a.alphas.split(",")]
    tgt = leaf_of[torch.from_numpy(ev.target.astype(np.int64)).to(DEV)]
    dc = day_clk[tgt.clamp(min=0)].masked_fill(tgt < 0, 0).cpu().numpy()
    age = (a.day - items.day[ev.target]).astype(np.int64)

    names = ["gen0", "tail"] + [f"{p}_a{al}" for p in pri for al in alphas] + [f"exp_{s}" for s in SCORERS]
    R = {n: np.full(Q, -1, dtype=np.int64) for n in names}
    sizes = []
    t1 = time.time()

    def rank_of(lst, tg):
        eq = (lst == tg.unsqueeze(1)) & (tg >= 0).unsqueeze(1)
        return torch.where(eq.any(1), eq.float().argmax(1), torch.full_like(tg, -1)).cpu().numpy()

    for lo in range(0, Q, a.bs):
        hi = min(lo + a.bs, Q)
        b = hi - lo
        brow, bitem = banned_of(ev, lo, hi)
        h = user_states(gen, feats, ev, lo, hi)
        banned = trie.banned_index(brow, bitem)
        tg = tgt[lo:hi]
        c, s, tr = beam_search(gen, h, K, trie, banned, trace=True, full_at=kx + 1)
        R["gen0"][lo:hi] = rank_of(tr["nodes"][-1].masked_fill(~torch.isfinite(s), -1), tg)
        for p in pri:
            for al in alphas:
                c2, s2 = beam_search(gen, h, K, trie, banned, prior=pri[p], alpha=al)
                R[f"{p}_a{al}"][lo:hi] = rank_of(trie.lookup(c2.reshape(-1, 8)).view(b, K).masked_fill(~torch.isfinite(s2), -1), tg)
        c3, s3 = beam_search(gen, h, K, trie, banned, prior=p_tail, alpha=a.tail_alpha)
        R["tail"][lo:hi] = rank_of(trie.lookup(c3.reshape(-1, 8)).view(b, K).masked_fill(~torch.isfinite(s3), -1), tg)
        # 前缀展开：一次展开，各种排序方式共用
        prof = user_profile(feats.emb, torch.from_numpy(ev.hist[lo:hi].astype(np.int64)).to(DEV),
                            torch.from_numpy(ev.hist_len[lo:hi].astype(np.int64)).to(DEV), a.S)
        u = dot.user_vec(user_states(dot, feats, ev, lo, hi))
        bl0 = leaf_of[bitem]
        ban_key = (brow * nL + bl0.clamp(min=0))[bl0 >= 0]
        full = tr["full"]
        for c0 in range(0, b, 16):
            c1 = min(c0 + 16, b)
            nb = c1 - c0
            rows, leaf, j, size = expand_rows(tr["nodes"][kx][c0:c1], tr["keys"][kx][c0:c1], a.exp_p, lo_k, hi_k)
            sizes.append(size.cpu())
            keep = ~torch.isin((c0 + rows) * nL + leaf, ban_key)
            rows, leaf, j = rows[keep], leaf[keep], j[keep]
            if len(rows) == 0:
                continue
            g = c0 + rows
            comp = [(E[leaf].float() * prof[g]).sum(1),
                    full[g, j, code_next[leaf]],
                    p_raw[kx + 1][node_next[leaf]],
                    torch.cat([(u[g[i:i + 65536]] * pvec[ppos[rep[leaf[i:i + 65536]]]].float()).sum(1)
                               for i in range(0, len(g), 65536)])]                # 分段算，省显存
            z = [seg_z(rows, x, nb) for x in comp]
            for sn, w in SCORERS.items():
                sc = w[0] * z[0] + w[1] * z[1] - w[2] * z[2] + w[3] * z[3]
                r, pos, o = seg_topk(rows, sc, nb, K)
                m = leaf[o] == tg[c0 + r]
                R[f"exp_{sn}"][lo + c0 + r[m].cpu().numpy()] = pos[m].cpu().numpy()
        if lo // a.bs % 50 == 0:
            log(f"  {hi:,}/{Q:,}（{time.time() - t1:.0f}s）")

    bm = masks(dc, age)
    res = {"config": vars(a), "n_query": Q, "share": {k: float(v.mean()) for k, v in bm.items()},
           "size_mean": float(torch.cat(sizes).float().mean()), "methods": {}}
    base = hit(R["gen0"], 200) | hit(R["tail"], 200) | hit(R.get("raw_a0.2", R["gen0"]), 200)
    for n in names:
        row = {}
        for bn, m in bm.items():
            row[bn] = {"HR@50": round(float(hit(R[n][m], 50).mean()), 5), "HR@200": round(float(hit(R[n][m], 200).mean()), 5),
                       "with_gen200": round(float((hit(R[n][m], 200) | hit(R["gen0"][m], 200)).mean()), 5),
                       "new_vs_gen_tail_gdb": round(float((hit(R[n][m], 200) & ~base[m]).mean()), 5)}
        res["methods"][n] = row
        log(f"{n:24s} " + "  ".join(f"{bn} {row[bn]['HR@50']:.4f}/{row[bn]['HR@200']:.4f}" for bn in bm))
    log("（每格：HR@50 / HR@200）")
    for n in names:
        log(f"{n:24s} 与原生成式并集@200 " + "  ".join(f"{bn} {res['methods'][n][bn]['with_gen200']:.4f}" for bn in bm)
            + f"；相对 生成式+长尾通道+去偏(raw,0.2) 新增 " + "  ".join(
                f"{bn} {res['methods'][n][bn]['new_vs_gen_tail_gdb']:.4f}" for bn in ("all", "longtail", "age0", "age1")))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"完成，用时 {(time.time() - t_all) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
