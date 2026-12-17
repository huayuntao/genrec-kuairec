"""推广搜上线演练 C1（实时流异常）+ C2（分级降级）的报告：各场景和基线是同一批请求，逐请求配对比较。

用法：python replay_drill.py <演练结果目录> [--full results/replay/online_d12.npz]
方案见 results/replay/DRILL.md。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from online_eval import paired_boot

MIN = 60_000
DENSE = (490, 545)          # run_drill.sh 里全取的窗口（分钟）
OUTAGE, CATCHUP = (493, 523), 5.0


def hr(r, k):
    return ((r >= 0) & (r < k)).astype(np.float64)


def fmt(x):
    if x["a"] == 0:                                 # 基线一个都没命中，相对变化没有意义
        return f"{x['a']:.4f} → {x['b']:.4f}（基线没有命中，算不出变化）"
    lo, hi = x["rel_ci"] if "rel_ci" in x else (None, None)
    s = f"{x['a']:.4f} → {x['b']:.4f}（{x['rel'] * 100:+.2f}%"
    return s + (f"，[{lo * 100:+.2f}%, {hi * 100:+.2f}%]）" if lo is not None else "）")


def stage_ms(z):
    m = json.loads(str(z["meta"]))
    return {k: v / m["n"] * 1000 for k, v in m["stage_secs"].items()}, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--full", default="")
    a = ap.parse_args()
    d = Path(a.dir)
    z = {p.stem: np.load(p) for p in sorted(d.glob("*.npz")) if p.stem != "smoke"}
    cold = {p.stem: np.load(p) for p in sorted((d / "cold").glob("*.npz"))} if (d / "cold").is_dir() else {}
    base = z["base"]
    qm = base["qt"] / MIN
    for k, v in z.items():
        assert np.array_equal(v["users"], base["users"]) and np.array_equal(v["qt"], base["qt"]), k
    glob_ = (qm < DENSE[0]) | (qm >= DENSE[1])          # 全天均匀抽样的那部分（每 20 个取 1 个）
    L = ["# 推广搜上线演练：实时流异常与分级降级", "",
         "方案见 [DRILL.md](DRILL.md)。第 12 天真实日志流式回放（与 [report.md](report.md) 同一套在线服务代码），只算线上默认的 1 分钟延迟。"
         f"请求：全天每 20 个取 1 个（{glob_.sum():,} 个），最忙的 {DENSE[0]}–{DENSE[1]} 分钟全取（{(~glob_).sum():,} 个）。"
         "各场景与基线是同一批请求，逐请求配对比较，95% 置信区间来自按请求重采样的 bootstrap。", ""]
    if a.full:   # 基线和正式全量回放在同一批请求上应当一致（只是合批不同）
        f = np.load(a.full)
        key = {(int(u), int(t)): i for i, (u, t) in enumerate(zip(f["users"], f["qt"]))}
        idx = np.array([key[(int(u), int(t))] for u, t in zip(base["users"], base["qt"])])
        same = (f["rank_d0"][idx] == base["rank_d0"]).mean()
        L += [f"仿真自检：演练基线和正式全量回放在这 {len(idx):,} 个请求上的目标名次相同比例 {same:.4%}（差别只来自合批不同）。", ""]

    # ---------------- C1 流异常
    L += ["## C1 实时流异常", "", "| 场景 | 请求 | HR@50（基线 → 场景，相对变化，95% CI） | HR@200 | 名次完全相同 |", "|---|---|---|---|---|"]
    for s, title in (("dup5", "5% 事件被重复投递（消费端没去重）"), ("drop5", "5% 事件丢失")):
        if s not in z:
            continue
        r0, r1 = base["rank_d0"][glob_], z[s]["rank_d0"][glob_]
        L.append(f"| {title} | 全天抽样 {glob_.sum():,} | {fmt(paired_boot(hr(r0, 50), hr(r1, 50)))} | "
                 f"{fmt(paired_boot(hr(r0, 200), hr(r1, 200)))} | {(r0 == r1).mean():.1%} |")
    if "outage" in z:
        T0, T1 = OUTAGE
        t_done = T1 + (T1 - T0) / (CATCHUP - 1)
        segs = [("中断前（同一时段）", DENSE[0], T0 + 1), (f"中断中（数据停在第 {T0} 分钟）", T0 + 1, T1 + 1),
                (f"追积压（{CATCHUP:.0f} 倍速，约 {t_done - T1:.1f} 分钟追平）", T1 + 1, t_done + 1),
                ("追平之后", t_done + 1, DENSE[1])]
        for name, lo, hi in segs:
            m = (qm >= lo) & (qm < hi)
            if m.sum() == 0:
                continue
            r0, r1 = base["rank_d0"][m], z["outage"]["rank_d0"][m]
            L.append(f"| 实时管道中断 30 分钟：{name} | {m.sum():,} | {fmt(paired_boot(hr(r0, 50), hr(r1, 50)))} | "
                     f"{fmt(paired_boot(hr(r0, 200), hr(r1, 200)))} | {(r0 == r1).mean():.1%} |")
    L.append("")

    # ---------------- C2 降级
    L += ["## C2 分级降级", "",
          "| 档位 | 还在的召回 | HR@50（全天抽样，相对基线） | HR@200 | 每请求耗时：模型侧 / 实时 / 粗排（毫秒，合批均摊） |",
          "|---|---|---|---|---|"]
    bms, _ = stage_ms(base)
    L.append(f"| 0 全量 | 8 路 | {hr(base['rank_d0'][glob_], 50).mean():.4f} | {hr(base['rank_d0'][glob_], 200).mean():.4f} | "
             f"{bms['model']:.1f} / {bms['realtime']:.1f} / {bms['score']:.1f} |")
    for s, title, ch in (("deg1", "1 生成式模型不可用", "双塔、热门、新视频、i2i"),
                         ("deg2", "2 生成式和双塔都不可用", "热门、新视频（按热度）、i2i")):
        if s not in z:
            continue
        r0, r1 = base["rank_d0"][glob_], z[s]["rank_d0"][glob_]
        ms, _ = stage_ms(z[s])
        L.append(f"| {title} | {ch} | {fmt(paired_boot(hr(r0, 50), hr(r1, 50)))} | {fmt(paired_boot(hr(r0, 200), hr(r1, 200)))} | "
                 f"{ms['model']:.1f} / {ms['realtime']:.1f} / {ms['score']:.1f} |")
    src = base["src_hot"][glob_]
    L.append(f"| 3 只剩实时热门（粗排也不可用，直接按热度出） | 热门 | {hr(src, 50).mean():.4f}（相对全量 "
             f"{hr(src, 50).mean() / hr(base['rank_d0'][glob_], 50).mean() - 1:+.1%}） | {hr(src, 200).mean():.4f} | 几乎为 0 |")
    L.append("")
    L += ["- 降级时缺失的模型特征（生成式的打分、前缀概率，档位 2 再加双塔分）用粗排训练时的均值填补，粗排模型不重训。",
          "- 档位 3 的 HR 直接取基线里实时热门这一路自己的名次（热门列表本身就是按热度排好的）。", ""]

    # ---------------- C4 模型日更失败
    stale = [(s, t) for s, t in (("stale_t10", "生成式和双塔都晚一天（t10）"), ("stale_t9", "生成式和双塔都晚两天（t9）"),
                                 ("stale_gen_t10", "只有生成式晚一天（t10），双塔是新的")) if s in z]
    if stale:
        L += ["## C4 模型日更失败：第 12 天继续用旧的召回模型", "",
              "| 召回模型 | HR@50（全天抽样，相对基线） | HR@200 | 名次完全相同 | 生成式召回命中目标的比例（基线 → 场景） |",
              "|---|---|---|---|---|"]
        for s, title in stale:
            r0, r1 = base["rank_d0"][glob_], z[s]["rank_d0"][glob_]
            g0, g1 = (base["src_gen"][glob_] >= 0).mean(), (z[s]["src_gen"][glob_] >= 0).mean()
            L.append(f"| {title} | {fmt(paired_boot(hr(r0, 50), hr(r1, 50)))} | {fmt(paired_boot(hr(r0, 200), hr(r1, 200)))} | "
                     f"{(r0 == r1).mean():.1%} | {g0:.1%} → {g1:.1%} |")
        L.append("")

    # ---------------- C6 刷量污染实时热门
    bots = [(s, t) for s, t in (("bots", "粗暴刷量（10 个账号 × 每分钟 20 次），无防护"), ("bots_guard", "粗暴刷量 + 按用户限频"), ("guard", "无刷量，只开防护（看误伤）"),
                              ("bots_stealth_guard", "分散低频刷量（50 个账号 × 每分钟 4 次）+ 同样的限频")) if s in z]
    if bots:
        win = ~glob_                                                     # 刷量时段就是全取的 490–545 分钟
        # 被刷的 20 个视频（叶子编号）。各刷量场景随机种子相同，选中的是同一批视频；只有后跑的场景存了编号
        bl = next((z[s]["bot_leaf"] for s, _ in bots if "bot_leaf" in z[s].files and len(z[s]["bot_leaf"])), None)

        def share(x):
            if bl is None:
                return "—"
            t = x["top50"][win]
            hit = np.isin(t, bl)
            return f"{hit.sum() / (t >= 0).sum():.2%}（{hit.any(1).mean():.1%} 的请求至少有一个）"
        L += ["## C6 刷量污染实时热门", "",
              f"刷量时段（第 {DENSE[0]}–{DENSE[1]} 分钟）的全部请求 {win.sum():,} 个，与基线逐请求配对比较。", "",
              "| 场景 | HR@50（相对基线，95% CI） | HR@200 | 热门这一路命中目标（基线 → 场景） | 被刷视频在热门榜前 50 里的平均个数 | 被刷视频占最终推出的前 50 的比例 | 防护挡掉的账号（真实 / 刷量） |",
              "|---|---|---|---|---|---|---|",
              f"| 基线（无刷量，无防护） | — | — | — | — | {share(base)} | — |"]
        for s, title in bots:
            r0, r1 = base["rank_d0"][win], z[s]["rank_d0"][win]
            h0, h1 = (base["src_hot"][win] >= 0).mean(), (z[s]["src_hot"][win] >= 0).mean()
            meta = json.loads(str(z[s]["meta"]))
            w = [x for x in (meta.get("hot_watch") or []) if DENSE[0] * MIN <= x[0] < DENSE[1] * MIN]
            top50 = f"{np.mean([x[2] for x in w]):.1f}" if w else "—"
            g = meta.get("guard")
            gs = f"{g['flagged_users_real']} / {g['flagged_users_bot']}" if g else "—"
            L.append(f"| {title} | {fmt(paired_boot(hr(r0, 50), hr(r1, 50)))} | {fmt(paired_boot(hr(r0, 200), hr(r1, 200)))} | "
                     f"{h0:.1%} → {h1:.1%} | {top50} | {share(z[s])} | {gs} |")
        L.append("")

    # ---------------- C3 短历史用户（另一批请求）
    if "base" in cold:
        cb = cold["base"]
        L += ["## C3 短历史用户（历史点击 1～19 次，正式评测不包含）", "",
              f"第 12 天首次点击的短历史用户全部请求 {len(cb['users']):,} 个（与上面不是同一批请求），各档位逐请求配对比较。", "",
              "| 历史点击数 | 请求 | 全量 HR@50 | 档位 2（热门 + 新视频 + i2i）相对全量 | 只用热门 相对全量 |", "|---|---|---|---|---|"]
        for lo, hi in ((1, 5), (5, 10), (10, 20), (1, 20)):
            m = (cb["hist_len"] >= lo) & (cb["hist_len"] < hi)
            if m.sum() == 0:
                continue
            r0 = cb["rank_d0"][m]
            d2 = fmt(paired_boot(hr(r0, 50), hr(cold["deg2"]["rank_d0"][m], 50))) if "deg2" in cold else "—"
            hot = fmt(paired_boot(hr(r0, 50), hr(cb["src_hot"][m], 50)))
            L.append(f"| {lo}～{hi - 1} | {m.sum():,} | {hr(r0, 50).mean():.4f} | {d2} | {hot} |")
        L.append("")
    text = "\n".join(L) + "\n"
    (d / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
