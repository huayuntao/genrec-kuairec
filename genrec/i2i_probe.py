"""在官方协议的验证集（粗排的训练集，倒数第二次点击）上看实时 i2i 通道的覆盖率，用来选 W / S / M / tau。不碰测试集。

输出每组取值下 i2i 前 50 / 200 的覆盖率、长尾（目标全天点击 ≤100）和发布 1 天视频的覆盖率，以及和双塔前 200 取并集后的覆盖率。
README 6.6 里的取值（W=3、S=20、种子权重 0.9、M=1000、tau=24h）是这里双塔并集覆盖率最高的一组；W=5 在 12 GB 显卡上放不下。

用法：python i2i_probe.py --day 8
"""
import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import data as D
from fresh_eval import topk_chunked
from i2i import I2I, seeds_of
from rerank import DELAY, HOUR, DayCtx, build_queries, subset
from train import DEV, Feats, banned_of, user_states

GRID_S = [(1, 0.75), (3, 0.75), (5, 0.75), (10, 0.75), (10, 0.9), (20, 0.9)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--ckpt-dir", default="/root/autodl-tmp/jobprep/recsys/ckpt")
    ap.add_argument("--day", type=int, default=8)
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--W", default="1,3")
    ap.add_argument("--M", default="300,1000")
    ap.add_argument("--tau", default="6,24")
    args = ap.parse_args()
    proc, ck, day = Path(args.proc), Path(args.ckpt_dir), args.day
    a = SimpleNamespace(d=512, layers=6, heads=8, L=64, bs=128, hot_carry=1, i2i_w=1)
    items = D.load_items(proc)
    feats = Feats(items)
    ctx = DayCtx(proc, items, feats, day, range(7, day), ck / "off_gen_d512.pt", ck / "off_dot_d512.pt", a)
    ev, qpos = build_queries(ctx.hist, ctx.lg, "official", "val")
    ev, qpos = subset(ev, qpos, args.n, 1)
    Q = len(ev.target)
    tgt = ctx.leaf_of[torch.from_numpy(ev.target.astype(np.int64)).to(DEV)]
    qt = torch.from_numpy(ctx.time[qpos] - ctx.t0).to(DEV)
    day_clk = torch.bincount(ctx.clk_leaf[ctx.clk_t >= 0], minlength=ctx.nL)[tgt.clamp(min=0)].cpu().numpy()
    age = (day - items.day[ev.target]).astype(int)
    LT, A1 = day_clk <= 100, age == 1
    print(f"验证集查询 {Q:,}，长尾占 {LT.mean():.3f}，发布 1 天占 {A1.mean():.3f}")

    def rank_in(lst):
        eq = (lst == tgt.unsqueeze(1)) & (tgt >= 0).unsqueeze(1)
        return torch.where(eq.any(1), eq.float().argmax(1), torch.full_like(tgt, -1)).cpu().numpy()

    def cov(r, k, m=None):
        h = (r >= 0) & (r < k)
        return float(h.mean() if m is None else h[m].mean())

    DL = []
    for lo in range(0, Q, a.bs):
        hi = min(lo + a.bs, Q)
        brow, bitem = banned_of(ev, lo, hi)
        u = ctx.dot.user_vec(user_states(ctx.dot, feats, ev, lo, hi))
        di, _ = topk_chunked(lambda l2, h2: u @ ctx.pool_vec[l2:h2].float().T, ctx.pool, 200, brow, bitem, hi - lo)
        DL.append(ctx.leaf_of[di.clamp(min=0)].masked_fill(di < 0, -1))
    rd = rank_in(torch.cat(DL))
    print(f"双塔 @50 {cov(rd, 50):.4f} @200 {cov(rd, 200):.4f} | 长尾@200 {cov(rd, 200, LT):.4f} 发布1天@200 {cov(rd, 200, A1):.4f}")
    prev = D.load_day(proc, day - 1, items)
    prev_t = np.load(proc / f"seq_day{day - 1}.npz")["time"]
    del ctx.i2i
    torch.cuda.empty_cache()
    for W in [int(x) for x in args.W.split(",")]:
        t1 = time.time()
        ii = I2I([(prev, prev_t), (ctx.lg, ctx.time)], ctx.leaf_of, ctx.t0, W=W)
        print(f"W={W}：共现 {ii.n:,} 条（{time.time() - t1:.0f}s）")
        for S, dec in GRID_S:
            sw = dec ** torch.arange(S, device=DEV).float()
            for M in [int(x) for x in args.M.split(",")]:
                for tau in [float(x) for x in args.tau.split(",")]:
                    L = []
                    for lo in range(0, Q, a.bs):
                        hi = min(lo + a.bs, Q)
                        brow, bitem = banned_of(ev, lo, hi)
                        bl = ctx.leaf_of[bitem]
                        okb = bl >= 0
                        hist = torch.from_numpy(ev.hist[lo:hi].astype(np.int64)).to(DEV)
                        hl = torch.from_numpy(ev.hist_len[lo:hi].astype(np.int64)).to(DEV)
                        out, _, _ = ii.query(seeds_of(hist, hl, S), sw, (qt[lo:hi] - DELAY).clamp(min=0), brow[okb],
                                             bl[okb], ctx.nL, 200, M, tau * HOUR)
                        L.append(out)
                    ri = rank_in(torch.cat(L))
                    both = ((ri >= 0) & (ri < 200)) | ((rd >= 0) & (rd < 200))
                    print(f"  S={S} 衰减={dec} M={M} tau={tau:g}h：i2i @50 {cov(ri, 50):.4f} @200 {cov(ri, 200):.4f} | "
                          f"长尾@200 {cov(ri, 200, LT):.4f} 发布1天@200 {cov(ri, 200, A1):.4f} | "
                          f"并双塔 @200 {both.mean():.4f}，长尾 {both[LT].mean():.4f}")
        del ii
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
