"""粗排各组的“3 个种子平均”比较：把同一组 3 个种子的命中按查询取平均，再做配对 bootstrap。

为什么要这样做（README 6.8）：rerank.py 和 summarize_rerank.py 的置信区间只用种子 0，只含查询抽样的随机性。
同一个配置在两次运行之间，组间差异可以差出 2 个百分点、分桶差异可以从 −5% 摆到 +14%。3 个种子平均后
再比，区间里包含了一部分粗排训练的随机性；另外报告 3 个种子各自的差值范围。

用法：python seed_avg.py --runs ../results/rerank_v5,../results/rerank_v6 --out ../results/seed_avg
      （官方协议读 off_d8_full.npz，次日协议合并 nex_d*to*.npz）
"""
import argparse
import json
from pathlib import Path

import numpy as np

PAIRS = [("v5", "v4"), ("v6", "v5"), ("v6", "v4")]
BUCKETS = {"长尾（全天点击 ≤100）": lambda dc, age: dc <= 100, "发布 1 天": lambda dc, age: age == 1,
           "当天发布": lambda dc, age: age == 0, "全部": lambda dc, age: np.ones(len(dc), bool)}


def hits(r, k):
    return ((r >= 0) & (r < k)).astype(np.float64)


def boot(a, b, n=2000, seed=0):
    """配对 bootstrap：b 相对 a 的相对提升及 95% 区间。"""
    rng = np.random.default_rng(seed)
    rel = []
    for _ in range(0, n, 50):                                    # 分块，避免一次生成 n × 查询数的下标矩阵
        idx = rng.integers(0, len(a), size=(50, len(a)))
        rel.append(b[idx].mean(1) / a[idx].mean(1) - 1)
    rel = np.concatenate(rel)
    return float(b.mean() / a.mean() - 1), float(np.percentile(rel, 2.5)), float(np.percentile(rel, 97.5))


def load(run, proto):
    files = [Path(run) / "off_d8_full.npz"] if proto == "official" else sorted(Path(run).glob("nex_d*to*.npz"))
    zs = [dict(np.load(f)) for f in files if f.exists()]
    if not zs:
        return None
    out = {"day_clk": np.concatenate([z["attr_day_clk"] for z in zs]), "age": np.concatenate([z["attr_age"] for z in zs])}
    for key in zs[0]:
        if key.startswith("rerank_"):
            if all(key in z for z in zs):
                out[key] = np.concatenate([z[key] for z in zs])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="../results/rerank_v5,../results/rerank_v6")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--out", default="../results/seed_avg")
    a = ap.parse_args()
    res, L = {}, ["# 粗排各组的 3 个种子平均比较", "", f"HR@{a.k}。“3 种子平均”：同一组 3 个种子的命中按查询取平均后做配对 bootstrap"
                 "（2,000 次）；“各种子的差”：种子 i 对种子 i 的相对差，列出 3 个值。", ""]
    for proto in ("official", "nextday"):
        for run in a.runs.split(","):
            z = load(run, proto)
            if z is None:
                continue
            name = f"{proto} @ {Path(run).name}"
            L += [f"## {'官方协议' if proto == 'official' else '次日协议（合并 4 天）'}，{Path(run).name} 那次运行（{len(z['age']):,} 个查询）", "",
                  "| 比较 | 目标类型 | 基线 | 新方法 | 3 种子平均：相对提升 [95% 区间] | 各种子的差 |", "|---|---|---|---|---|---|"]
            res[name] = {}
            for new, base in PAIRS:
                if f"rerank_{new}_s2" not in z or f"rerank_{base}_s2" not in z:
                    continue
                for bn, f in BUCKETS.items():
                    m = f(z["day_clk"], z["age"])
                    A = np.mean([hits(z[f"rerank_{base}_s{i}"], a.k)[m] for i in range(3)], 0)
                    B = np.mean([hits(z[f"rerank_{new}_s{i}"], a.k)[m] for i in range(3)], 0)
                    rel, lo, hi = boot(A, B)
                    per = [hits(z[f"rerank_{new}_s{i}"], a.k)[m].mean() / hits(z[f"rerank_{base}_s{i}"], a.k)[m].mean() - 1
                           for i in range(3)]
                    res[name][f"{new}_vs_{base}|{bn}"] = {"a": float(A.mean()), "b": float(B.mean()), "rel": rel, "ci": [lo, hi],
                                                         "per_seed": per}
                    L.append(f"| {new} vs {base} | {bn} | {A.mean():.4f} | {B.mean():.4f} | {rel * 100:+.1f}% [{lo * 100:+.1f}%, {hi * 100:+.1f}%] | "
                             + " / ".join(f"{x * 100:+.1f}%" for x in per) + " |")
            L.append("")
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
