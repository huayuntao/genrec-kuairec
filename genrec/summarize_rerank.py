"""汇总 rerank.py 的多天结果：逐天表 + 合并所有天的配对 bootstrap + 分桶（长尾、发布天数）。

用法：python summarize_rerank.py --dir ../../results/rerank_v5 --pairs 8:9,9:10,10:11,11:12 --out ../../results/rerank_v5/summary
第三、四轮的结果（results/rerank/、results/rerank_v4/）同样能汇总：没有的方法自动跳过。
主方法默认取最新一轮（v6 → v5 → v4 → 第三轮的 full），逐天表和分桶再和上一轮比。
"""
import argparse
import json
from pathlib import Path

import numpy as np

from online_eval import paired_boot

ROWS = [("gen_only", "生成式单路"), ("gdb_only", "去偏生成式单路（α=0.2）"), ("tail_only", "生成式长尾通道"),
        ("exp_only", "第 2 层前缀展开通道"),
        ("dot_only", "双塔单路"), ("hot_only", "实时热门单路"), ("i2i_only", "实时 i2i 单路"),
        ("quota_gen_K50", "配额合并（K=50，前一天调参）"), ("quota_gen_K200", "配额合并（K=200，前一天调参）"),
        ("rrf_tuned", "加权 RRF（前一天调参）"),
        # 第三轮
        ("rerank_personal_s0", "粗排：只用个性化特征"), ("rerank_popular_s0", "粗排：只用热度/时效特征"),
        ("rerank_noexpo_s0", "粗排：去掉曝光量特征"), ("rerank_full_s0", "粗排：全部特征"),
        # 第四轮
        ("rerank_v3_s0", "粗排 v3（第三轮特征，四路候选）"), ("rerank_v3_i2i_s0", "v3 + i2i 通道"),
        ("rerank_v4_noi2i_s0", "v3 + 跨天时间特征"), ("rerank_v4_noexpo_s0", "粗排 v4 去掉曝光量特征"),
        ("rerank_v4_s0", "粗排 v4（五路候选 + 全部特征）"),
        # 第五轮
        ("rerank_v5_db_s0", "v4 + 去偏主召回"), ("rerank_v5_tail_s0", "v4 + 两路长尾召回"),
        ("rerank_v5_noexpo_s0", "粗排 v5 去掉曝光量特征"), ("rerank_v5_s0", "粗排 v5（第五轮全部改动）"),
        # 第六轮
        ("gdb2_only", "新视频中性先验的去偏生成式单路"), ("exp2_only", "前缀展开（新排序）单路"),
        ("rerank_v5_gall_s0", "v5 + 所有候选的生成式分"), ("rerank_v6_oldch_s0", "v6 但用第五轮的两路通道"),
        ("rerank_v6_nogen_s0", "v6 不保留原生成式"), ("rerank_v6_nogall_s0", "v6 不加所有候选的生成式分"),
        ("rerank_v6_noexpo_s0", "粗排 v6 去掉曝光量特征"), ("rerank_v6_s0", "粗排 v6（第六轮全部改动）")]
COMPS = [("rerank_full_s0", "gen_only", (10, 50, 200)), ("rerank_full_s0", "hot_only", (10, 50, 200)),
         ("rerank_full_s0", "rrf_tuned", (10, 50, 200)), ("rerank_full_s0", "rerank_popular_s0", (10, 50, 200)),
         ("rerank_full_s0", "rerank_noexpo_s0", (10, 50, 200)), ("rerank_noexpo_s0", "quota_gen_K50", (50,)),
         ("rerank_noexpo_s0", "quota_gen_K200", (200,)), ("rerank_full_s0", "quota_gen_K50", (50,)),
         ("rerank_full_s0", "quota_gen_K200", (200,)),
         ("rerank_v4_s0", "rerank_v3_s0", (10, 50, 200)), ("rerank_v3_i2i_s0", "rerank_v3_s0", (10, 50, 200)),
         ("rerank_v4_noi2i_s0", "rerank_v3_s0", (10, 50, 200)), ("rerank_v4_s0", "rerank_v4_noexpo_s0", (50,)),
         ("rerank_v4_s0", "gen_only", (10, 50, 200)), ("rerank_v4_s0", "rrf_tuned", (50,)),
         ("rerank_v4_s0", "quota_gen_K50", (50,)), ("rerank_v4_s0", "quota_gen_K200", (200,)),
         ("rerank_v4_noexpo_s0", "quota_gen_K50", (50,)), ("rerank_v4_noexpo_s0", "quota_gen_K200", (200,)),
         ("gdb_only", "gen_only", (50, 200)),
         ("rerank_v5_s0", "rerank_v4_s0", (10, 50, 200)), ("rerank_v5_db_s0", "rerank_v4_s0", (10, 50, 200)),
         ("rerank_v5_tail_s0", "rerank_v4_s0", (10, 50, 200)), ("rerank_v5_s0", "rerank_v5_noexpo_s0", (50,)),
         ("rerank_v5_s0", "quota_gen_K50", (50,)), ("rerank_v5_s0", "quota_gen_K200", (200,)),
         ("rerank_v5_noexpo_s0", "quota_gen_K50", (50,)), ("rerank_v5_noexpo_s0", "quota_gen_K200", (200,)),
         ("gdb2_only", "gdb_only", (50, 200)), ("exp2_only", "exp_only", (50, 200)),
         ("rerank_v6_s0", "rerank_v5_s0", (10, 50, 200)), ("rerank_v6_s0", "rerank_v4_s0", (10, 50, 200)),
         ("rerank_v5_gall_s0", "rerank_v5_s0", (50, 200)), ("rerank_v6_s0", "rerank_v6_oldch_s0", (50, 200)),
         ("rerank_v6_s0", "rerank_v6_nogen_s0", (50, 200)), ("rerank_v6_s0", "rerank_v6_nogall_s0", (50, 200)),
         ("rerank_v6_s0", "rerank_v6_noexpo_s0", (50,)), ("rerank_v6_s0", "gen_only", (10, 50, 200)),
         ("rerank_v6_s0", "quota_gen_K50", (50,)), ("rerank_v6_s0", "quota_gen_K200", (200,)),
         ("rerank_v6_noexpo_s0", "quota_gen_K50", (50,))]
BUCKETS = [("longtail", "长尾（全天点击 ≤100）"), ("mid", "中部（101～1000）"), ("head", "头部（>1000）"),
           ("age0", "当天发布"), ("age1", "发布 1 天"), ("age2", "发布 2 天"), ("age3+", "发布 ≥3 天")]


def hits(z, key, k):
    r = z[key]
    if key.startswith("quota_"):
        return r.astype(np.float64)       # 配额合并存的是是否命中（K 固定）
    return ((r >= 0) & (r < k)).astype(np.float64)


def bucket_mask(z, name):
    dc, age = z["attr_day_clk"], z["attr_age"]
    return {"longtail": dc <= 100, "mid": (dc > 100) & (dc <= 1000), "head": dc > 1000, "age0": age == 0,
            "age1": age == 1, "age2": age == 2, "age3+": age >= 3}[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pairs", default="8:9,9:10,10:11,11:12")
    ap.add_argument("--main", default="", help="逐天表里的主方法，默认 v4（没有就用第三轮的 full）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pairs = [tuple(int(x) for x in p.split(":")) for p in a.pairs.split(",")]
    zs = {}
    for tr, ev in pairs:
        f = Path(a.dir) / f"nex_d{tr}to{ev}.npz"
        if f.exists():
            zs[ev] = dict(np.load(f))
    days = sorted(zs)

    def have(key):
        return all(key in zs[d] for d in days)

    main_key = a.main or next(k for k in ("rerank_v6_s0", "rerank_v5_s0", "rerank_v4_s0", "rerank_full_s0") if have(k))
    prev_key = {"rerank_v6_s0": "rerank_v5_s0", "rerank_v5_s0": "rerank_v4_s0", "rerank_v4_s0": "rerank_v3_s0"}.get(main_key, "")
    prev_name = {"rerank_v5_s0": "粗排 v5", "rerank_v4_s0": "粗排 v4", "rerank_v3_s0": "粗排 v3"}.get(prev_key, "")
    tag = f"{main_key.split('_')[1]} vs {prev_key.split('_')[1]}" if prev_key else ""
    res = {"days": days, "per_day": {}, "pooled": {}, "bootstrap": {}, "buckets": {}}
    md = ["| 方法 | " + " | ".join(f"第 {d} 天 HR@50" for d in days) + " | 合并 HR@10 | 合并 HR@50 | 合并 HR@200 |",
          "|---|" + "---|" * (len(days) + 3)]
    for key, name in ROWS:
        if not have(key):
            continue
        per = {d: (None if key == "quota_gen_K200" else round(float(hits(zs[d], key, 50).mean()), 5)) for d in days}
        pooled = {}
        for k in (10, 50, 200):
            if key.startswith("quota_") and f"K{k}" not in key:
                continue
            pooled[f"HR@{k}"] = round(float(np.concatenate([hits(zs[d], key, k) for d in days]).mean()), 5)
        res["per_day"][key], res["pooled"][key] = per, pooled
        cells = [("—" if per[d] is None else f"{per[d]:.4f}") for d in days]
        md.append(f"| {name} | " + " | ".join(cells) + " | " +
                  " | ".join(f"{pooled[f'HR@{k}']:.4f}" if f"HR@{k}" in pooled else "—" for k in (10, 50, 200)) + " |")
    md += ["", "| 对比（合并所有天，配对 bootstrap） | K | 基线 | 新方法 | 相对提升 | 95% 置信区间 |", "|---|---|---|---|---|---|"]
    for new, base, ks in COMPS:
        if not (have(new) and have(base)):
            continue
        for k in ks:
            b = paired_boot(np.concatenate([hits(zs[d], base, k) for d in days]),
                            np.concatenate([hits(zs[d], new, k) for d in days]))
            res["bootstrap"][f"{new}_vs_{base}@{k}"] = b
            md.append(f"| {new} vs {base} | {k} | {b['a']:.4f} | {b['b']:.4f} | {b['rel'] * 100:+.1f}% | "
                      f"[{b['rel_ci'][0] * 100:+.1f}%, {b['rel_ci'][1] * 100:+.1f}%] |")
    # 逐天：主方法 vs 配额合并（K=50）；再比上一轮
    bases = [("quota_gen_K50", "配额合并")] + ([(prev_key, prev_name)] if prev_key and have(prev_key) else [])
    md += ["", "| 第几天 | " + " | ".join(f"{main_key} vs {n}，HR@50（95% 置信区间）" for _, n in bases) + " |",
           "|---|" + "---|" * len(bases)]
    for d in days:
        cells = []
        for bkey, _ in bases:
            b = paired_boot(hits(zs[d], bkey, 50), hits(zs[d], main_key, 50))
            res["bootstrap"][f"day{d}_{main_key}_vs_{bkey}@50"] = b
            cells.append(f"{b['rel'] * 100:+.1f}% [{b['rel_ci'][0] * 100:+.1f}%, {b['rel_ci'][1] * 100:+.1f}%]")
        md.append(f"| {d} | " + " | ".join(cells) + " |")
    # 分桶（合并所有天）
    if days and all("attr_day_clk" in zs[d] for d in days):
        cols = [k for k in ("gen_only", "dot_only", "i2i_only", "gdb_only", "gdb2_only", "tail_only", "exp_only", "exp2_only",
                            "quota_gen_K50", "rerank_v3_s0", "rerank_v4_s0", "rerank_v5_s0", "rerank_v6_s0") if have(k)]
        md += ["", "| 分桶（合并所有天） | 占比 | " + " | ".join(f"{c} HR@50" for c in cols) + f" | {tag}（95% 置信区间） |",
               "|---|---|" + "---|" * (len(cols) + 1)]
        for bname, label in BUCKETS:
            ms = [bucket_mask(zs[d], bname) for d in days]
            row = {"share": round(float(np.concatenate(ms).mean()), 4)}
            for c in cols:
                row[c] = round(float(np.concatenate([hits(zs[d], c, 50)[m] for d, m in zip(days, ms)]).mean()), 5)
            cell = "—"
            if prev_key and have(prev_key):
                b = paired_boot(np.concatenate([hits(zs[d], prev_key, 50)[m] for d, m in zip(days, ms)]),
                                np.concatenate([hits(zs[d], main_key, 50)[m] for d, m in zip(days, ms)]))
                row[f"{tag.replace(' ', '_')}@50"] = b
                cell = f"{b['rel'] * 100:+.1f}% [{b['rel_ci'][0] * 100:+.1f}%, {b['rel_ci'][1] * 100:+.1f}%]"
            res["buckets"][bname] = row
            md.append(f"| {label} | {row['share']:.3f} | " + " | ".join(f"{row[c]:.4f}" for c in cols) + f" | {cell} |")
    Path(a.out + ".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.out + ".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
