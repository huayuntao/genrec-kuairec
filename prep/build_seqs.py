"""按用户整理每天的交互（全部曝光，按时间稳定排序），存成 CSR。

输出 seq_day{d}.npz：
  users[int32, U]   当天出现的用户（升序）
  ptr[int64, U+1]   每个用户的事件区间
  item[int32]、time[int64]、click/long_view/like/hate[int8]（按用户、时间、原始行序排好）
另外输出 items_all.npz：按 item_id 对齐的全局数组（sid int16[N,8]、emb float16[N,64]、day int8，-1 表示没有）

用法：python build_seqs.py --data DIR --item-days 1-8 --inter-days 7-8
"""
import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from convert import days


def build_items(data: Path, item_days: list[int]):
    parts = [np.load(data / f"items_day{d}.npz") for d in item_days]
    ids = np.concatenate([p["item_id"] for p in parts])
    n = int(ids.max()) + 1
    sid = np.zeros((n, 8), dtype=np.int16)
    emb = np.zeros((n, 64), dtype=np.float16)
    day = np.full(n, -1, dtype=np.int8)
    for p in parts:
        sid[p["item_id"]] = p["sid"]
        emb[p["item_id"]] = p["emb"]
        day[p["item_id"]] = p["day"]
    np.savez(data / "items_all.npz", sid=sid, emb=emb, day=day)
    print(f"items_all: id 上界 {n:,}，有物料的 {np.sum(day >= 0):,}", flush=True)


def build_day(data: Path, d: int):
    t = pq.read_table(data / f"inter_day{d}.parquet",
                      columns=["time_ms", "user", "item", "is_click", "is_long_view", "is_like", "is_hate"])
    user = t["user"].to_numpy()
    tm = t["time_ms"].to_numpy()
    order = np.lexsort((np.arange(len(user)), tm, user))  # 用户 -> 时间 -> 原始行序
    user = user[order]
    users, start = np.unique(user, return_index=True)
    ptr = np.append(start, len(user)).astype(np.int64)
    out = dict(users=users.astype(np.int32), ptr=ptr,
               item=t["item"].to_numpy()[order].astype(np.int32), time=tm[order])
    for src, dst in (("is_click", "click"), ("is_long_view", "long_view"), ("is_like", "like"), ("is_hate", "hate")):
        out[dst] = t[src].to_numpy()[order].astype(np.int8)
    np.savez(data / f"seq_day{d}.npz", **out)
    nclick = int(out["click"].sum())
    print(f"seq day{d}: 用户 {len(users):,}，事件 {len(user):,}，点击 {nclick:,}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--item-days", default="1-8")
    ap.add_argument("--inter-days", default="7-8")
    a = ap.parse_args()
    data = Path(a.data)
    build_items(data, days(a.item_days))
    for d in days(a.inter_days):
        build_day(data, d)


if __name__ == "__main__":
    main()
