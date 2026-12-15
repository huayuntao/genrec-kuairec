"""第五轮探针：生成式召回在长尾上为什么几乎是 0，以及两种不改模型的补救（官方协议）。

1) 诊断：beam（200）每一层保留的前缀里有没有目标的前缀，按目标当天点击数分桶（长尾 ≤100 / 中部 / 头部）；
   只解码到第 k 层、展开前 P 个前缀下的全部物料，能覆盖多少目标、要展开多少物料。
2) 去热度偏置解码：beam 每层按“累计 log p − α · log π(节点)”排序，π 是查询日之前的点击落在该节点上的
   平滑频率（不用当天的点击）；α=0 就是原来的约束解码。--deb-from 指定从第几层开始去偏（浅层不动）。
3) 前缀展开通道：取第 k 层前 P 个前缀，展开下面当天池里的全部物料，按与用户最近点击的多模态向量相似度
   （不看热度）取前 200，屏蔽已看。

取值只在验证集上选；测试集只跑选出的取值，并保存逐查询名次，和第四轮的五路并集对比。
用法：python tail_probe.py --day 8 --split val --n 30000 --out ../results/tail/val_d8
      python tail_probe.py --day 8 --split test --n 0 --alphas 0,0.3 --expand 3:20 --out ../results/tail/test_d8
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
from tail import expand_topk, leaf_range, node_prior, user_profile
from train import DEV, Feats, banned_of, log, user_states
from trie import LEVELS, SidTrie

K = 200
BUCKETS = (("longtail", 0, 100), ("mid", 101, 1000), ("head", 1001, 1 << 40))


def bucket_masks(dc):
    m = {name: (dc >= lo) & (dc <= hi) for name, lo, hi in BUCKETS}
    m["all"] = np.ones(len(dc), dtype=bool)
    return m


def hr(r, k):
    return (r >= 0) & (r < k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--ckpt-dir", default="/root/autodl-tmp/jobprep/recsys/ckpt")
    ap.add_argument("--gen", default="off_gen_d512.pt")
    ap.add_argument("--day", type=int, default=8)
    ap.add_argument("--first-day", type=int, default=7)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--alphas", default="0,0.05,0.1,0.2,0.3,0.5")
    ap.add_argument("--expand", default="1:2,2:5,2:10,3:10,3:20,3:50,4:20,4:50",
                    help="第 k 层（从 1 数）:前 P 个前缀，逗号分隔")
    ap.add_argument("--deb-from", type=int, default=1,
                    help="从第几层（从 1 数）开始去偏；浅层是选兴趣簇，深层才是在簇里挑具体视频")
    ap.add_argument("--S", type=int, default=20, help="用户画像用最近几次点击")
    ap.add_argument("--max-size", type=int, default=20000, help="平均展开物料数超过这个值的组合不跑通道")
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
    prev_clicks = []
    for d in range(a.first_day, a.day):
        lg_d = D.load_day(proc, d, items)
        hist.add_day(lg_d, items.day)
        prev_clicks.append(lg_d.item[lg_d.click == 1])
    lg = D.load_day(proc, a.day, items)
    pool_np = items.pool(a.day)
    pool = torch.from_numpy(pool_np.astype(np.int64)).to(DEV)
    trie = SidTrie(items.sid, pool_np, items.n, device=DEV)
    nL = trie.n_nodes[-1]
    leaf_of = trie.path[:, -1].contiguous()
    rep = torch.full((nL,), -1, dtype=torch.long, device=DEV)
    rep[leaf_of[pool]] = pool
    lpath = trie.path[rep]                                              # [nL,8]
    pc = leaf_of[torch.from_numpy(np.concatenate(prev_clicks).astype(np.int64)).to(DEV)]
    leaf_cnt = torch.bincount(pc[pc >= 0], minlength=nL).float()
    prior = node_prior(trie, lpath, leaf_cnt, start=a.deb_from - 1)
    tc = leaf_of[torch.from_numpy(lg.item[lg.click == 1].astype(np.int64)).to(DEV)]
    day_clk = torch.bincount(tc[tc >= 0], minlength=nL)
    E = F.normalize(feats.emb[rep].float(), dim=1).half()               # 叶子的多模态向量
    gen = load(Path(a.ckpt_dir) / a.gen, "gen", a)
    stats = {"pool": len(pool_np), "leaves": nL, "nodes": trie.n_nodes,
             "items_per_node": [round(len(pool_np) / n, 1) for n in trie.n_nodes],
             "prior_days": list(range(a.first_day, a.day)), "prior_clicks": int(leaf_cnt.sum())}
    log(f"池 {len(pool_np):,}，每层节点 {trie.n_nodes}")

    ev, qpos = build_queries(hist, lg, "official", a.split)
    n_all = len(ev.target)
    ev, qpos = subset(ev, qpos, a.n, 0 if a.split == "test" else 1)
    Q = len(ev.target)
    log(f"day{a.day} {a.split}：查询 {n_all:,}，用 {Q:,}")
    alphas = [float(x) for x in a.alphas.split(",")]
    assert 0.0 in alphas, "alphas 里要有 0（原来的解码，作对照，也用来展开前缀）"
    exps = [tuple(int(v) for v in x.split(":")) for x in a.expand.split(",") if x]
    tgt = leaf_of[torch.from_numpy(ev.target.astype(np.int64)).to(DEV)]
    tpath = lpath[tgt.clamp(min=0)].masked_fill((tgt < 0).unsqueeze(1), -2)
    dc = day_clk[tgt.clamp(min=0)].masked_fill(tgt < 0, 0).cpu().numpy()

    ranks = {al: [] for al in alphas}
    reach = {al: [] for al in alphas}
    cover = {e: [] for e in exps}                 # 第 k 层前 P 个前缀里有没有目标的前缀
    sizes = {e: [] for e in exps}
    xrank = {e: [] for e in exps}
    ranges = {}
    t1 = time.time()
    for lo in range(0, Q, a.bs):
        hi = min(lo + a.bs, Q)
        b = hi - lo
        brow, bitem = banned_of(ev, lo, hi)
        h = user_states(gen, feats, ev, lo, hi)
        banned = trie.banned_index(brow, bitem)
        tg, tp = tgt[lo:hi], tpath[lo:hi]
        for al in alphas:
            _, sk, tr = beam_search(gen, h, K, trie, banned, prior=prior, alpha=al, trace=True)
            fin = torch.isfinite(sk)
            leaves = tr["nodes"][-1].masked_fill(~fin, -1)
            eq = (leaves == tg.unsqueeze(1)) & (tg >= 0).unsqueeze(1)
            ranks[al].append(torch.where(eq.any(1), eq.float().argmax(1), torch.full_like(tg, -1)))
            reach[al].append(torch.stack([(tr["nodes"][lv] == tp[:, lv:lv + 1]).any(1) for lv in range(LEVELS)], 1))
            if al != 0.0:
                continue
            tr0 = tr
            for e in exps:
                k, P = e[0] - 1, e[1]
                nd, ky = tr["nodes"][k], tr["keys"][k]
                cover[e].append((nd[:, :P] == tp[:, k:k + 1]).any(1))
                if k not in ranges:
                    ranges[k] = leaf_range(lpath, k, trie.n_nodes[k], nL)
                okn = torch.isfinite(ky[:, :P]) & (nd[:, :P] >= 0)
                ln = (ranges[k][1] - ranges[k][0])[nd[:, :P].clamp(min=0)] * okn
                sizes[e].append(ln.sum(1))
        if lo == 0:
            # 第一批就估计展开规模，太大的组合不跑通道
            run = [e for e in exps if float(sizes[e][0].float().mean()) <= a.max_size]
            log(f"  展开规模（第一批）：" + "，".join(f"{e[0]}:{e[1]}={float(sizes[e][0].float().mean()):.0f}" for e in exps)
                + f"；跑通道的组合 {run}")
        if run:
            hist_t = torch.from_numpy(ev.hist[lo:hi].astype(np.int64)).to(DEV)
            hl = torch.from_numpy(ev.hist_len[lo:hi].astype(np.int64)).to(DEV)
            prof = user_profile(feats.emb, hist_t, hl, a.S)
            ban_key = brow * nL + leaf_of[bitem].clamp(min=0)
            ban_key = ban_key[leaf_of[bitem] >= 0].unique()
            for e in run:
                k, P = e[0] - 1, e[1]
                xl, _, _ = expand_topk(tr0["nodes"][k], tr0["keys"][k], P, ranges[k][0], ranges[k][1], E, prof,
                                       ban_key, nL, K)
                eq = (xl == tg.unsqueeze(1)) & (tg >= 0).unsqueeze(1)
                xrank[e].append(torch.where(eq.any(1), eq.float().argmax(1), torch.full_like(tg, -1)))
        if lo // a.bs % 50 == 0:
            log(f"  {hi:,}/{Q:,}（{time.time() - t1:.0f}s）")

    bm = bucket_masks(dc)
    res = {"config": vars(a), "stats": stats, "n_query": Q, "share": {k: float(v.mean()) for k, v in bm.items()},
           "alpha": {}, "expand": {}}
    R = {al: torch.cat(ranks[al]).cpu().numpy() for al in alphas}
    for al in alphas:
        rc = torch.cat(reach[al]).cpu().numpy()
        row = {}
        for bn, m in bm.items():
            row[bn] = {"HR@50": round(float(hr(R[al][m], 50).mean()), 5), "HR@200": round(float(hr(R[al][m], 200).mean()), 5),
                       "reach_by_level": [round(float(x), 4) for x in rc[m].mean(0)]}
        res["alpha"][str(al)] = row
        log(f"α={al}：" + "，".join(f"{bn} HR@50 {row[bn]['HR@50']} HR@200 {row[bn]['HR@200']}" for bn in bm)
            + f"；长尾逐层前缀在 beam 里 {row['longtail']['reach_by_level']}")
    g0 = R[0.0] if 0.0 in R else None
    XR = {}
    for e in exps:
        cv = torch.cat(cover[e]).cpu().numpy()
        sz = torch.cat(sizes[e]).float().cpu().numpy()
        row = {"size_mean": round(float(sz.mean()), 1), "size_p90": round(float(np.percentile(sz, 90)), 1)}
        for bn, m in bm.items():
            row[bn] = {"prefix_cover": round(float(cv[m].mean()), 4)}
        if xrank[e]:
            xr = torch.cat(xrank[e]).cpu().numpy()
            XR[e] = xr
            for bn, m in bm.items():
                row[bn].update({"HR@50": round(float(hr(xr[m], 50).mean()), 5),
                                "HR@200": round(float(hr(xr[m], 200).mean()), 5),
                                "new_vs_gen200": round(float((hr(xr[m], 200) & ~hr(g0[m], 200)).mean()), 5)})
        res["expand"][f"{e[0]}:{e[1]}"] = row
        log(f"展开 第{e[0]}层前{e[1]}个：平均 {row['size_mean']:.0f} 个物料；" +
            "，".join(f"{bn} {row[bn]}" for bn in bm))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.split == "test":
        np.savez_compressed(out.with_suffix(".npz"), target=ev.target, day_clk=dc,
                            age=(a.day - items.day[ev.target]).astype(np.int64),
                            **{f"gen_a{al}": R[al] for al in alphas},
                            **{f"exp_{e[0]}_{e[1]}": XR[e] for e in XR})
    log(f"完成，用时 {(time.time() - t_all) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
