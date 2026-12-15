"""第五轮：探针里的新召回（去偏解码、长尾通道、前缀展开）和第四轮五路并集逐条对比（官方协议第 8 天全部测试查询）。

两份结果来自同一批查询、同样的顺序，先按目标核对；再核对 α=0 的生成式名次和第四轮的生成式单路一致。
用法：python tail_union.py --v4 ../results/rerank_v4/off_d8_full.npz --probe ../results/tail/test_d8_a.npz ../results/tail/test_d8_b.npz \
          --out ../results/tail/union_d8.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

CH = ("gen_only", "dot_only", "hot_only", "fresh_only", "i2i_only")


def boot_ci(x, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [round(float(np.percentile(m, 2.5)), 5), round(float(np.percentile(m, 97.5)), 5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4", required=True)
    ap.add_argument("--probe", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    v4 = np.load(a.v4)
    inl = {c: v4[c] >= 0 for c in CH}
    u5 = np.zeros(len(v4["target"]), dtype=bool)
    for c in CH:
        u5 |= inl[c]
    assert np.array_equal(u5, v4["union_oracle"] >= 0), "五路并集和各路名次对不上"
    dc = v4["attr_day_clk"]
    buckets = {"all": np.ones(len(dc), bool), "longtail(<=100)": dc <= 100, "mid(101-1000)": (dc > 100) & (dc <= 1000),
               "head(>1000)": dc > 1000}
    new = {}
    for f in a.probe:
        z = np.load(f)
        assert np.array_equal(z["target"], v4["target"]), f"{f} 的查询和第四轮对不上"
        for k in z.files:
            if k.startswith(("gen_a", "exp_")):
                new[k] = z[k]
    g0 = (new["gen_a0.0"] >= 0) & (new["gen_a0.0"] < 200)
    agree = float((g0 == inl["gen_only"]).mean())
    res = {"n": int(len(dc)), "gen_a0_agree_with_v4": agree, "buckets": {}}
    print(f"α=0 生成式和第四轮生成式单路一致的比例 {agree:.4f}")
    others = inl["dot_only"] | inl["hot_only"] | inl["fresh_only"] | inl["i2i_only"]
    for bn, m in buckets.items():
        row = {"share": round(float(m.mean()), 4), "union5": round(float(u5[m].mean()), 5)}
        for k, r in new.items():
            hit = (r >= 0) & (r < 200)
            if k.startswith("gen_a") and k != "gen_a0.0":
                # 替换主召回：五路里的生成式换成去偏解码
                rep = others | hit
                row[f"replace_gen_with_{k}"] = {"union": round(float(rep[m].mean()), 5),
                                                "delta": round(float((rep[m] & ~u5[m]).mean() - (u5[m] & ~rep[m]).mean()), 5)}
            if k != "gen_a0.0":
                add = hit & ~u5
                row[f"add_{k}"] = {"channel_HR@200": round(float(hit[m].mean()), 5),
                                   "new_vs_union5": round(float(add[m].mean()), 5),
                                   "new_ci": boot_ci(add[m].astype(float)),
                                   "overlap_with_i2i": round(float((hit & inl["i2i_only"])[m].sum() / max(hit[m].sum(), 1)), 4)}
        res["buckets"][bn] = row
        print(bn, json.dumps(row, ensure_ascii=False))
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
