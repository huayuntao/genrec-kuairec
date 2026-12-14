"""汇总多天 online_eval 的结果：逐天表格 + 把各天测试查询拼起来做配对 bootstrap。

用法：python summarize_online.py --dir ../results/online --days 8,9,10,11,12
输出：<dir>/summary.json 和 <dir>/summary.md
"""
import argparse
import json
from pathlib import Path

import numpy as np

from online_eval import paired_boot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="../results/online")
    ap.add_argument("--days", default="8,9,10,11,12")
    a = ap.parse_args()
    root = Path(a.dir)
    days = [int(x) for x in a.days.split(",")]
    R, Z = {}, {}
    for d in days:
        f = root / f"online_d{d}.json"
        if f.exists():
            R[d] = json.loads(f.read_text(encoding="utf-8"))
            Z[d] = dict(np.load(root / f"online_d{d}.npz"))
    days = sorted(R)
    variants = R[days[0]]["config"]["variants"].split(",")
    md, out = [], {"days": days}
    md.append(f"评测日：{days}，每天测试 {R[days[0]]['test']['n']:,} 个查询（另有 {R[days[0]]['tune']['n']:,} 个调参查询）\n")

    # 1) 新视频通道（只看新视频目标）
    md.append("### 新视频通道 HR@50（新视频目标）\n")
    md.append("| 评测日 | " + " | ".join(f"{v} 只看热度" for v in variants) + " | " + " | ".join(f"{v} 双塔+热度" for v in variants) + " |")
    md.append("|" + "---|" * (1 + 2 * len(variants)))
    fc = {}
    for d in days:
        row = []
        for kind in ("rt_only", "w"):
            for v in variants:
                st = R[d]["test"][f"fresh_channel|{v}"]
                k = "rt_only" if kind == "rt_only" else [x for x in st if x.startswith("w")][0]
                row.append(st[k]["HR@50"])
                fc.setdefault(f"{v}|{kind}", []).append(st[k]["HR@50"])
        md.append(f"| {d} | " + " | ".join(f"{x:.4f}" for x in row) + " |")
    md.append("| 平均 | " + " | ".join(f"{np.mean(fc[f'{v}|{k}']):.4f}" for k in ("rt_only", "w") for v in variants) + " |\n")
    out["fresh_channel_HR50"] = {k: [round(float(x), 5) for x in v] for k, v in fc.items()}

    # 2) 多路合并：逐天 + 拼接后的 bootstrap
    for main in ("gen", "dot"):
        for K in (50, 200):
            key = f"{main}|K{K}"
            md.append(f"### 多路合并 {main} K={K}（测试 HR；每种热度的配额都在当天调参集上选）\n")
            md.append("| 评测日 | 只用主召回 | 实时热门(m60) | " + " | ".join(f"合并({v})" for v in variants) + " | 新内容占比(m60 合并) |")
            md.append("|" + "---|" * (4 + len(variants)))
            for d in days:
                c = R[d]["chosen"][key]
                pv = c["per_variant"]
                md.append(f"| {d} | {c['single_channel_test']['HR']:.4f} | {pv['m60']['hot_only_test']['HR']:.4f} | "
                          + " | ".join(f"{pv[v]['test']['HR']:.4f}" for v in variants)
                          + f" | {pv['m60']['test']['fresh_share']:.2f} |")
            cat = lambda name: np.concatenate([Z[d][name] for d in days])
            single = cat(f"{main}__K{K}__single")
            hot = cat(f"hot_only__K{K}__m60")
            merged = {v: cat(f"{main}__K{K}__{v}__merged") for v in variants}
            lv = np.concatenate([Z[d]["lv"] for d in days])
            isf = np.concatenate([Z[d]["isf"] for d in days])
            md.append(f"| 合计 | {single.mean():.4f} | {hot.mean():.4f} | " + " | ".join(f"{merged[v].mean():.4f}" for v in variants) + " | |\n")
            b = {"merged(m60)_vs_main_only": paired_boot(single, merged["m60"]),
                 "merged(m60)_vs_hot_only(m60)": paired_boot(hot, merged["m60"])}
            for v in variants:
                if v != "m60":
                    b[f"merged({v})_vs_merged(m60)"] = paired_boot(merged["m60"], merged[v])
                    b[f"merged({v})_vs_hot_only(m60)"] = paired_boot(hot, merged[v])
            split = {}
            for name, h in [("main_only", single), ("hot_only(m60)", hot)] + [(f"merged({v})", merged[v]) for v in variants]:
                split[name] = {"lv_target_HR": round(float(h[lv].mean()), 5), "nonlv_target_HR": round(float(h[~lv].mean()), 5),
                               "fresh_target_HR": round(float(h[isf].mean()), 5), "old_target_HR": round(float(h[~isf].mean()), 5)}
            out[key] = {"bootstrap_pooled": b, "split_pooled": split,
                        "per_day": {d: {"single": R[d]["chosen"][key]["single_channel_test"]["HR"],
                                        "hot_only_m60": R[d]["chosen"][key]["per_variant"]["m60"]["hot_only_test"]["HR"],
                                        **{f"merged_{v}": R[d]["chosen"][key]["per_variant"][v]["test"]["HR"] for v in variants},
                                        "best_variant_by_tune": R[d]["chosen"][key]["best_variant"]} for d in days}}
            md.append("拼接 bootstrap（相对提升，95% 置信区间）：")
            for name, x in b.items():
                md.append(f"- {name}：{x['rel'] * 100:+.1f}%  [{x['rel_ci'][0] * 100:+.1f}%, {x['rel_ci'][1] * 100:+.1f}%]")
            md.append("\n按目标拆开：")
            for name, x in split.items():
                md.append(f"- {name}：长播目标 {x['lv_target_HR']:.4f} / 非长播 {x['nonlv_target_HR']:.4f}；"
                          f"新视频目标 {x['fresh_target_HR']:.4f} / 老视频 {x['old_target_HR']:.4f}")
            md.append("")

    # 3) 个性化配额：逐天的相对提升
    md.append("### 个性化配额 vs 统一配额（测试 HR 相对提升，括号为 95% 置信区间）\n")
    pq = {}
    for main in ("gen", "dot"):
        for K in (50, 200):
            key = f"{main}|K{K}"
            cons = [k for k in R[days[0]]["personalized_quota"][key] if k.startswith("share_")]
            md.append(f"**{main} K={K}**\n")
            md.append("| 约束 | " + " | ".join(f"第 {d} 天" for d in days) + " | 平均 |")
            md.append("|" + "---|" * (2 + len(days)))
            for c in cons:
                cells, rels = [], []
                for d in days:
                    x = R[d]["personalized_quota"][key].get(c)
                    if x is None:
                        cells.append("—")
                        continue
                    bt = x["boot"]
                    rels.append(bt["rel"])
                    cells.append(f"{bt['rel'] * 100:+.1f}% [{bt['rel_ci'][0] * 100:+.0f}, {bt['rel_ci'][1] * 100:+.0f}]"
                                 f"（占比 {x['global']['test']['fresh_share']:.2f}→{x['personal']['test']['fresh_share']:.2f}）")
                md.append(f"| {c} | " + " | ".join(cells) + f" | {np.mean(rels) * 100:+.1f}% |")
                pq[f"{key}|{c}"] = [round(float(r), 4) for r in rels]
            md.append("")
    out["personalized_rel"] = pq
    (root / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    (root / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
