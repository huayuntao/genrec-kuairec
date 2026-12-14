"""数据摸底：物料池、行为比例、物料新鲜度、SID 碰撞、序列顺序。

用法：python stats.py --data DIR --day 7 [--day 8]
"""
import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def load_items(data: Path, upto: int):
    ids, days, sids = [], [], []
    for d in range(1, upto + 1):
        p = data / f"items_day{d}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        ids.append(z["item_id"]); days.append(z["day"]); sids.append(z["sid"])
    return np.concatenate(ids), np.concatenate(days), np.concatenate(sids)


def sid_key(sid: np.ndarray) -> np.ndarray:
    """8 个 9 位码 -> 两个 int64 拼成的结构化键，用于统计碰撞。"""
    s = sid.astype(np.int64)
    hi = (s[:, 0] << 27) | (s[:, 1] << 18) | (s[:, 2] << 9) | s[:, 3]
    lo = (s[:, 4] << 27) | (s[:, 5] << 18) | (s[:, 6] << 9) | s[:, 7]
    return np.stack([hi, lo], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--day", type=int, action="append", required=True)
    a = ap.parse_args()
    data = Path(a.data)

    for day in a.day:
        print(f"\n===== day {day} =====")
        ids, cday, sid = load_items(data, day)
        print(f"物料（第 1-{day} 天）：{len(ids):,} 行，去重后 {len(np.unique(ids)):,}")
        for d in range(1, day + 1):
            print(f"  第 {d} 天新增 {np.sum(cday == d):,}")
        pool = cday >= day - 6
        print(f"第 {day} 天物料池（第 {max(1, day - 6)}-{day} 天创建）：{pool.sum():,}")
        k = sid_key(sid[pool])
        uk = np.unique(k, axis=0)
        print(f"  池内 SID 去重 {len(uk):,}，碰撞率 {1 - len(uk) / pool.sum():.4%}")
        for lv in (1, 2, 3, 4):
            print(f"  前 {lv} 位前缀数 {len(np.unique(sid[pool][:, :lv], axis=0)):,}")

        t = pq.read_table(data / f"inter_day{day}.parquet")
        df = {c: t[c].to_numpy() for c in t.column_names}
        n = len(df["user"])
        print(f"交互 {n:,} 条，用户 {len(np.unique(df['user'])):,}，物料 {len(np.unique(df['item'])):,}")
        for c in ("is_click", "is_long_view", "is_like", "is_follow", "is_forward", "is_comment", "is_hate",
                  "is_search", "is_profile_enter"):
            print(f"  {c:18s} {df[c].mean():.4%}")
        click = df["is_click"] == 1
        print(f"  点击中长播占比 {df['is_long_view'][click].mean():.3%}；hate 中点击占比 "
              f"{df['is_click'][df['is_hate'] == 1].mean():.3%}")

        maxid = int(max(ids.max(), df["item"].max())) + 1
        day_of = np.full(maxid, -1, dtype=np.int16)
        day_of[ids] = cday
        age = np.where(day_of[df["item"]] >= 0, day - day_of[df["item"]], -1)
        print("按物料年龄（当天 - 创建日）：曝光占比 / 点击占比 / 点击率")
        for g in sorted(set(age.tolist())):
            m = age == g
            print(f"  age={g:3d}  曝光 {m.mean():7.3%}  点击 {(m & click).sum() / click.sum():7.3%}  "
                  f"CTR {df['is_click'][m].mean():.3%}")

        u, tm = df["user"], df["time_ms"]
        same = u[1:] == u[:-1]
        print(f"文件按用户分块：相邻行同用户 {same.mean():.3%}；同用户内时间倒退 "
              f"{np.mean(tm[1:][same] < tm[:-1][same]):.4%}；时间相等 {np.mean(tm[1:][same] == tm[:-1][same]):.3%}")
        cu = np.bincount(u[click])
        cu = cu[cu > 0]
        print(f"每用户点击数：中位 {np.median(cu):.0f}，P10 {np.percentile(cu, 10):.0f}，P90 {np.percentile(cu, 90):.0f}，"
              f"≥20 的用户 {np.sum(cu >= 20):,}")


if __name__ == "__main__":
    main()
