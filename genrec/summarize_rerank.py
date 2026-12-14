"""汇总 rerank.py 的多天结果：逐天表 + 合并所有天的配对 bootstrap。

用法：python summarize_rerank.py --dir ../../results/rerank --pairs 8:9,9:10,10:11,11:12 --out ../../results/rerank/summary
"""
import argparse
import json
from pathlib import Path

import numpy as np

from online_eval import paired_boot

ROWS = [("gen_only", "生成式单路"), ("dot_only", "双塔单路"), ("hot_only", "实时热门单路"),
        ("quota_gen_K50", "配额合并（K=50，前一天调参）"), ("quota_gen_K200", "配额合并（K=200，前一天调参）"),
        ("rrf_tuned", "加权 RRF（前一天调参）"), ("rerank_personal_s0", "粗排：只用个性化特征"),
        ("rerank_popular_s0", "粗排：只用热度/时效特征"), ("rerank_noexpo_s0", "粗排：去掉曝光量特征"),
        ("rerank_full_s0", "粗排：全部特征")]


def hits(z, key, k):
    r = z[key]
    if key.startswith("quota_"):
        return r.astype(np.float64)       # 配额合并存的是是否命中（K 固定）
    return ((r >= 0) & (r < k)).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pairs", default="8:9,9:10,10:11,11:12")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pairs = [tuple(int(x) for x in p.split(":")) for p in a.pairs.split(",")]
    zs = {}
    for tr, ev in pairs:
        f = Path(a.dir) / f"nex_d{tr}to{ev}.npz"
        if f.exists():
            zs[ev] = dict(np.load(f))
    days = sorted(zs)
    res = {"days": days, "per_day": {}, "pooled": {}, "bootstrap": {}}
    md = ["| 方法 | " + " | ".join(f"第 {d} 天 HR@50" for d in days) + " | 合并 HR@10 | 合并 HR@50 | 合并 HR@200 |",
          "|---|" + "---|" * (len(days) + 3)]
    for key, name in ROWS:
        if not all(key in zs[d] for d in days):
            continue
        per = {}
        for d in days:
            if key == "quota_gen_K200":
                per[d] = None
            else:
                per[d] = round(float(hits(zs[d], key, 50).mean()), 5)
        pooled = {}
        for k in (10, 50, 200):
            if key.startswith("quota_") and f"K{k}" not in key:
                continue
            pooled[f"HR@{k}"] = round(float(np.concatenate([hits(zs[d], key, k) for d in days]).mean()), 5)
        res["per_day"][key], res["pooled"][key] = per, pooled
        cells = [("—" if per[d] is None else f"{per[d]:.4f}") for d in days]
        md.append(f"| {name} | " + " | ".join(cells) + " | " +
                  " | ".join(f"{pooled[f'HR@{k}']:.4f}" if f"HR@{k}" in pooled else "—" for k in (10, 50, 200)) + " |")
    comps = [("rerank_full_s0", "gen_only", (10, 50, 200)), ("rerank_full_s0", "hot_only", (10, 50, 200)),
             ("rerank_full_s0", "rrf_tuned", (10, 50, 200)), ("rerank_full_s0", "rerank_popular_s0", (10, 50, 200)),
             ("rerank_full_s0", "rerank_noexpo_s0", (10, 50, 200)), ("rerank_noexpo_s0", "quota_gen_K50", (50,)),
             ("rerank_noexpo_s0", "quota_gen_K200", (200,)), ("rerank_full_s0", "quota_gen_K50", (50,)),
             ("rerank_full_s0", "quota_gen_K200", (200,))]
    md += ["", "| 对比（合并所有天，配对 bootstrap） | K | 基线 | 新方法 | 相对提升 | 95% 置信区间 |", "|---|---|---|---|---|---|"]
    for new, base, ks in comps:
        if not all(new in zs[d] and base in zs[d] for d in days):
            continue
        for k in ks:
            b = paired_boot(np.concatenate([hits(zs[d], base, k) for d in days]),
                            np.concatenate([hits(zs[d], new, k) for d in days]))
            res["bootstrap"][f"{new}_vs_{base}@{k}"] = b
            md.append(f"| {new} vs {base} | {k} | {b['a']:.4f} | {b['b']:.4f} | {b['rel'] * 100:+.1f}% | "
                      f"[{b['rel_ci'][0] * 100:+.1f}%, {b['rel_ci'][1] * 100:+.1f}%] |")
    # 逐天：全部特征粗排 vs 配额合并（K=50）
    md += ["", "| 第几天 | 粗排 vs 配额合并 HR@50 | 95% 置信区间 |", "|---|---|---|"]
    for d in days:
        if "quota_gen_K50" in zs[d]:
            b = paired_boot(hits(zs[d], "quota_gen_K50", 50), hits(zs[d], "rerank_full_s0", 50))
            res["bootstrap"][f"day{d}_full_vs_quota@50"] = b
            md.append(f"| {d} | {b['rel'] * 100:+.1f}% | [{b['rel_ci'][0] * 100:+.1f}%, {b['rel_ci'][1] * 100:+.1f}%] |")
    Path(a.out + ".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.out + ".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
