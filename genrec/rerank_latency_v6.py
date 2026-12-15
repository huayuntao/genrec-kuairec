"""第六轮粗排的单请求延迟（不含特征读取和网络）：

- 粗排 MLP：一个请求的全部候选打分并取前 50，CPU 单线程。候选数取第六轮的平均（1,153 个不重复候选）和上限（1,900），
  特征 48 个；第四轮的 900 × 32 作对照；
- 所有候选的生成式前 3 层累计 log p（第六轮新增的 g_l2 / g_l3 特征）：用真实的生成式模型（d512）和当天池里随机抽的
  真实 SID，一个请求一次算完，GPU 和 CPU 单线程各测一次。用户状态用随机向量（延迟和取值无关）。

用法：python rerank_latency_v6.py --gen off_gen_d512.pt --out ../results/rerank_v6/latency.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import data as D
from decode import prefix_logp
from multichannel_eval import load
from rerank import FEATS, FEATS4, Scorer


def pct(ts):
    ms = np.array(ts) * 1000
    return {"p50_ms": round(float(np.percentile(ms, 50)), 3), "p99_ms": round(float(np.percentile(ms, 99)), 3),
            "mean_ms": round(float(ms.mean()), 3), "n": len(ms)}


@torch.no_grad()
def bench_scorer(C, F, reps):
    m = Scorer(F).eval()
    x = torch.randn(1, C, F)
    for _ in range(50):
        m(x).topk(50)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        m(x).topk(50)
        ts.append(time.perf_counter() - t)
    return pct(ts)


@torch.no_grad()
def bench_prefix(model, codes, dev, reps):
    h = torch.randn(1, model.level.weight.shape[1], device=dev)
    c = codes.to(dev)
    for _ in range(10):
        prefix_logp(model, h, c, 3)
    ts = []
    for _ in range(reps):
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        prefix_logp(model, h, c, 3)
        if dev == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return pct(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--ckpt-dir", default="/root/autodl-tmp/jobprep/recsys/ckpt")
    ap.add_argument("--gen", default="off_gen_d512.pt")
    ap.add_argument("--day", type=int, default=8)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = {"threads": 1, "features_v6": len(FEATS)}
    for C in (1153, 1900):
        res[f"scorer_v6_{C}x{len(FEATS)}"] = bench_scorer(C, len(FEATS), a.reps)
    res[f"scorer_v4_900x{len(FEATS4)}"] = bench_scorer(900, len(FEATS4), a.reps)
    print(json.dumps(res, ensure_ascii=False), flush=True)

    items = D.load_items(Path(a.proc))
    pool = items.pool(a.day)
    rng = np.random.default_rng(0)
    for dev in ("cuda", "cpu"):
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        import train
        train.DEV = dev
        import multichannel_eval
        multichannel_eval.DEV = dev
        model = load(Path(a.ckpt_dir) / a.gen, "gen", a).to(dev)
        for C in (1153, 1900):
            sel = rng.choice(pool, C, replace=False)
            codes = torch.from_numpy(items.sid[sel, :3].astype(np.int64)).unsqueeze(0)
            res[f"gen_prefix3_{dev}_{C}"] = bench_prefix(model, codes, dev, a.reps if dev == "cuda" else max(a.reps // 10, 50))
            print(dev, C, res[f"gen_prefix3_{dev}_{C}"], flush=True)
        del model
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
