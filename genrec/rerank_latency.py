"""粗排打分和实时 i2i 查询的单请求延迟（CPU 单线程，不含特征读取和网络）。

- 粗排：两层 MLP 对一个请求的全部候选打分（第四轮 900 个候选 × 32 个特征；第三轮 700 × 25 作对照）；
- i2i：用第 day-1、day 两天的真实点击构造共现表（约 7 千万条），随机抽当天的点击作为请求：
  种子是这次点击之前的最近 20 次点击，屏蔽这个用户当天在此之前曝光过的物料（比线上的屏蔽集合小一些）。

用法：python rerank_latency.py --day 8 --out ../results/rerank_v4/latency.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import data as D
from i2i import I2I, seeds_of
from rerank import DELAY, FEATS, FEATS3, HOUR, Scorer
from trie import SidTrie


def pct(ts):
    ms = np.array(ts) * 1000
    return {"p50_ms": round(float(np.percentile(ms, 50)), 3), "p99_ms": round(float(np.percentile(ms, 99)), 3),
            "mean_ms": round(float(ms.mean()), 3), "n": len(ms)}


@torch.no_grad()
def bench_scorer(C, F, reps):
    m = Scorer(F).eval()
    x = torch.randn(1, C, F)
    for _ in range(50):
        m(x)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        m(x).topk(50)
        ts.append(time.perf_counter() - t)
    return pct(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--day", type=int, default=8)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--S", type=int, default=20)
    ap.add_argument("--M", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = {"threads": 1, "scorer_v4_900x%d" % len(FEATS): bench_scorer(900, len(FEATS), a.reps),
           "scorer_v3_700x%d" % len(FEATS3): bench_scorer(700, len(FEATS3), a.reps)}
    print(res)

    proc = Path(a.proc)
    items = D.load_items(proc)
    pool = items.pool(a.day)
    trie = SidTrie(items.sid, pool, items.n, device="cpu")
    leaf_of, nL = trie.path[:, -1].contiguous(), trie.n_nodes[-1]
    prev, lg = D.load_day(proc, a.day - 1, items), D.load_day(proc, a.day, items)
    t_prev = np.load(proc / f"seq_day{a.day - 1}.npz")["time"]
    tm = np.load(proc / f"seq_day{a.day}.npz")["time"].astype(np.int64)
    t0 = int(tm.min())
    t1 = time.time()
    ii = I2I([(prev, t_prev), (lg, tm)], leaf_of, t0, W=3)
    res["i2i_build_s"] = round(time.time() - t1, 1)
    res["i2i_pairs"] = ii.n
    rng = np.random.default_rng(0)
    sw = 0.9 ** torch.arange(a.S).float()
    ts, n_ban = [], []
    users = rng.permutation(len(lg.users))
    for ui in users:
        if len(ts) >= a.reps:
            break
        s = lg.user_slice(ui)
        cp = np.nonzero(lg.click[s] == 1)[0]
        if len(cp) <= a.S:
            continue
        k = int(cp[rng.integers(a.S, len(cp))])
        hist = torch.from_numpy(lg.item[s][cp[cp < k]][-50:].astype(np.int64)).unsqueeze(0)
        hl = torch.tensor([hist.shape[1]])
        bl = leaf_of[torch.from_numpy(np.unique(lg.item[s][:k]).astype(np.int64))]
        bl = bl[bl >= 0]
        tq = torch.tensor([int(tm[s][k]) - t0 - DELAY])
        t = time.perf_counter()
        ii.query(seeds_of(hist, hl, a.S), sw, tq, torch.zeros_like(bl), bl, nL, 200, a.M, 24 * HOUR)
        ts.append(time.perf_counter() - t)
        n_ban.append(len(bl))
    res["i2i_query"] = pct(ts[20:])
    res["i2i_query"]["ban_median"] = int(np.median(n_ban))
    print(res)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
