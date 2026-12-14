"""精排样本：第 d 天的每一条曝光 -> (用户实时行为序列, 物料, 稠密特征, 4 个目标)。

目标：click、long_view、like、hate（曝光级别）。
特征都只用这次曝光之前的信息：
  用户序列   前几天累积的点击（最多 200 个）+ 当天在这次曝光之前的点击，训练时取最后 H 个
  物料实时   当天截至“这次曝光前 1 分钟”的曝光数 / 点击数 / 长播数 / 点赞数 / 不感兴趣数
  物料昨日   前一天的曝光数 / 点击数 / 长播数 / 点赞数（新视频为 0）
  用户当天   这次曝光之前当天已经看了几条、点了几条
  其他       物料发布了几天、当前小时
输出 data/rank/day{d}.npz。

用法：python build_rank.py --day 8   （需要 seq_day7.npz ... seq_day{d}.npz）
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "genrec"))
import data as D  # noqa: E402

DELAY = 60_000   # 实时统计的延迟：只统计 1 分钟以前的事件


def realtime_item_counts(item, tm, labels, day_start):
    """每条曝光：同一物料在当天、time < 本次时间 - DELAY 的曝光数和各标签数。"""
    off = (tm - day_start).astype(np.int64)
    assert off.min() >= 0 and off.max() < (1 << 27)
    key = item.astype(np.int64) << 27 | off
    order = np.argsort(key, kind="stable")
    ks = key[order]
    cum = np.zeros((len(ks) + 1, labels.shape[1]), dtype=np.int64)
    cum[1:] = np.cumsum(labels[order], 0)
    q = item.astype(np.int64) << 27 | np.maximum(off - DELAY, 0)
    lo = np.searchsorted(ks, item.astype(np.int64) << 27, side="left")
    hi = np.searchsorted(ks, q, side="left")
    return np.concatenate([(hi - lo)[:, None], cum[hi] - cum[lo]], 1).astype(np.float32)


DENSE_NAMES = ["rt_imp", "rt_click", "rt_lv", "rt_like", "rt_hate", "y_imp", "y_click", "y_lv", "y_like",
               "rt_ctr", "rt_lvr", "y_ctr", "u_pos", "u_click", "u_ctr", "u_hist"]


def dense_features(rt, yday, upos, uclk, n_prev, prior_ctr, prior_lv):
    """稠密特征（log 变换 + 平滑后的比率）。rt [n,5]、yday [n,4]、其余 [n]。精排训练和召回串联评测共用。"""
    return np.concatenate([
        np.log1p(rt), np.log1p(yday),
        ((rt[:, 1] + 20 * prior_ctr) / (rt[:, 0] + 20))[:, None],
        ((rt[:, 2] + 20 * prior_lv) / (rt[:, 0] + 20))[:, None],
        ((yday[:, 1] + 20 * prior_ctr) / (yday[:, 0] + 20))[:, None],
        np.log1p(upos)[:, None], np.log1p(uclk)[:, None],
        ((uclk + 5 * prior_ctr) / (upos + 5))[:, None],
        np.log1p(n_prev)[:, None],
    ], 1).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--out", default="/root/autodl-tmp/jobprep/recsys/data/rank")
    ap.add_argument("--first-day", type=int, default=7)
    ap.add_argument("--day", type=int, required=True)
    ap.add_argument("--keep", type=int, default=200)
    a = ap.parse_args()
    t0 = time.time()
    proc, d = Path(a.proc), a.day
    items = D.load_items(proc)
    hist = D.History(keep=a.keep)
    prev = None
    for dd in range(a.first_day, d):
        prev = D.load_day(proc, dd, items)
        hist.add_day(prev)
    z = dict(np.load(proc / f"seq_day{d}.npz"))
    lg = D.load_day(proc, d, items)
    n = len(lg.item)
    labels = np.stack([lg.click, lg.long_view, lg.like, lg.hate], 1).astype(np.int8)
    tm = z["time"].astype(np.int64)
    day_start = (int(tm.min()) // 3_600_000) * 3_600_000
    print(f"day{d}: 曝光 {n:,}，用户 {len(lg.users):,}（{time.time() - t0:.0f}s）", flush=True)

    # 用户点击流：前几天的点击 + 当天的点击
    U = len(lg.users)
    s_item, s_lv, off, n_prev = [], [], np.zeros(U, np.int64), np.zeros(U, np.int64)
    hist_end = np.zeros(n, np.int64)
    upos = np.zeros(n, np.int32)
    uclk = np.zeros(n, np.int32)
    cur = 0
    for ui, u in enumerate(lg.users.tolist()):
        s = lg.user_slice(ui)
        pc = hist.clicks.get(u, np.empty(0, np.int32))
        pl = hist.lv.get(u, np.empty(0, np.int8))
        c = lg.click[s] == 1
        s_item += [pc, lg.item[s][c]]
        s_lv += [pl, lg.long_view[s][c]]
        before = np.concatenate([[0], np.cumsum(c)[:-1]])          # 这次曝光之前当天的点击数
        off[ui], n_prev[ui] = cur, len(pc)
        hist_end[s] = cur + len(pc) + before
        upos[s] = np.arange(s.stop - s.start)
        uclk[s] = before
        cur += len(pc) + int(c.sum())
    s_item = np.concatenate(s_item).astype(np.int32)
    s_lv = np.concatenate(s_lv).astype(np.int8)
    uidx = np.repeat(np.arange(U), np.diff(lg.ptr)).astype(np.int32)
    print(f"  点击流 {len(s_item):,}（{time.time() - t0:.0f}s）", flush=True)

    rt = realtime_item_counts(lg.item, tm, labels, day_start)                       # [n,5]
    if prev is not None and prev.day == d - 1:
        pv = np.stack([np.ones_like(prev.click), prev.click, prev.long_view, prev.like], 1).astype(np.float32)
        tot = np.zeros((items.n, 4), np.float32)
        np.add.at(tot, prev.item, pv)
        yday = tot[lg.item]
    else:
        yday = np.zeros((n, 4), np.float32)
    age = np.clip(d - items.day[lg.item].astype(np.int64), 0, 7).astype(np.int8)
    hour = ((tm - day_start) // 3_600_000).clip(0, 23).astype(np.int8)
    prior_ctr, prior_lv = labels[:, 0].mean(), labels[:, 1].mean()
    dense = dense_features(rt, yday, upos, uclk, n_prev[uidx], prior_ctr, prior_lv)
    names = DENSE_NAMES
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out = Path(a.out) / f"day{d}.npz"
    np.savez(out, users=lg.users, uidx=uidx, item=lg.item, time=tm, labels=labels, dense=dense,
             dense_names=np.array(names), age=age, hour=hour, hist_start=off[uidx], hist_end=hist_end,
             s_item=s_item, s_lv=s_lv)
    print(f"  写出 {out}；标签均值 {labels.mean(0).round(4).tolist()}（{time.time() - t0:.0f}s）", flush=True)


if __name__ == "__main__":
    main()
