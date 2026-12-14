"""数据：物料特征、按用户的点击序列、两种评测协议的样本。

物料用连续下标（dense idx），由 items_all.npz 里 day>=0 的 item_id 映射得到。
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Items:
    ids: np.ndarray        # dense -> 原始 item_id
    sid: np.ndarray        # int16 [N, 8]
    emb: np.ndarray        # float16 [N, 64]
    day: np.ndarray        # int8 [N] 创建日
    id2dense: np.ndarray   # int32 [max_id+1]，-1 表示不存在

    @property
    def n(self) -> int:
        return len(self.ids)

    def pool(self, day: int, window: int = 7) -> np.ndarray:
        """第 day 天的物料池：第 day-window+1 ~ day 天创建的物料（dense idx）。"""
        return np.nonzero((self.day >= day - window + 1) & (self.day <= day))[0]


def load_items(proc: Path) -> Items:
    z = np.load(proc / "items_all.npz")
    day = z["day"]
    ids = np.nonzero(day >= 0)[0].astype(np.int32)
    id2dense = np.full(len(day), -1, dtype=np.int32)
    id2dense[ids] = np.arange(len(ids), dtype=np.int32)
    return Items(ids=ids, sid=z["sid"][ids], emb=z["emb"][ids], day=day[ids], id2dense=id2dense)


@dataclass
class DayLog:
    users: np.ndarray      # int32 [U]
    ptr: np.ndarray        # int64 [U+1]
    item: np.ndarray       # dense idx，int32
    click: np.ndarray
    long_view: np.ndarray
    like: np.ndarray
    hate: np.ndarray
    day: int = -1

    def user_slice(self, ui: int) -> slice:
        return slice(self.ptr[ui], self.ptr[ui + 1])


def load_day(proc: Path, d: int, items: Items) -> DayLog:
    z = np.load(proc / f"seq_day{d}.npz")
    item = items.id2dense[z["item"]]
    assert (item >= 0).all(), "交互里有不在物料表里的 item"
    return DayLog(users=z["users"], ptr=z["ptr"], item=item, click=z["click"],
                  long_view=z["long_view"], like=z["like"], hate=z["hate"], day=d)


class History:
    """逐天累积每个用户的点击序列（物料 + 是否长播），以及曝光过、点过 hate 的物料集合。"""

    def __init__(self, keep: int = 200):
        self.keep = keep
        self.clicks: dict[int, np.ndarray] = {}
        self.lv: dict[int, np.ndarray] = {}
        self.seen: dict[int, np.ndarray] = {}
        self.hated: dict[int, np.ndarray] = {}
        self.n_click: dict[int, int] = {}
        self.n_fresh: dict[int, int] = {}      # 点击当天发布的视频的次数（需要 add_day 传 item_day）

    def day_clicks(self, log: DayLog, ui: int):
        s = log.user_slice(ui)
        m = log.click[s] == 1
        return log.item[s][m], log.long_view[s][m]

    def add_day(self, log: DayLog, item_day: np.ndarray | None = None):
        for ui, u in enumerate(log.users.tolist()):
            s = log.user_slice(ui)
            it, lv = self.day_clicks(log, ui)
            if item_day is not None and log.day >= 0:
                self.n_click[u] = self.n_click.get(u, 0) + len(it)
                self.n_fresh[u] = self.n_fresh.get(u, 0) + int((item_day[it] == log.day).sum())
            if u in self.clicks:
                self.clicks[u] = np.concatenate([self.clicks[u], it])[-self.keep:]
                self.lv[u] = np.concatenate([self.lv[u], lv])[-self.keep:]
                self.seen[u] = np.union1d(self.seen[u], log.item[s])
            else:
                self.clicks[u], self.lv[u] = it[-self.keep:], lv[-self.keep:]
                self.seen[u] = np.unique(log.item[s])
            h = log.item[s][log.hate[s] == 1]
            if len(h):
                self.hated[u] = np.union1d(self.hated.get(u, np.empty(0, np.int32)), h)


@dataclass
class Windows:
    """因果训练用的定长窗口：inputs[k] 是物料序列，tgt_mask[k, j]=1 表示用位置 j 的隐状态预测 inputs[k, j+1]。"""
    items: np.ndarray      # int32 [W, L]，右侧用 -1 填充
    lv: np.ndarray         # int8 [W, L]
    tgt_mask: np.ndarray   # bool [W, L]


def make_windows(seqs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], L: int = 64, S: int = 32) -> Windows:
    """seqs：每个用户 (items, lv, trainable)；trainable[t]=True 表示第 t 个物料可以作为训练目标。"""
    W_items, W_lv, W_mask = [], [], []
    for items, lv, ok in seqs:
        n = len(items)
        if n < 2:
            continue
        s = 0
        while True:
            e = min(s + L, n)
            lo = 1 if s == 0 else s + (L - S)
            m = np.zeros(L, dtype=bool)
            a = max(lo, s + 1)
            if a < e:
                m[a - s - 1: e - s - 1] = ok[a:e]
            if m.any():
                row = np.full(L, -1, dtype=np.int32)
                row[: e - s] = items[s:e]
                rl = np.zeros(L, dtype=np.int8)
                rl[: e - s] = lv[s:e]
                W_items.append(row); W_lv.append(rl); W_mask.append(m)
            if s + L >= n:
                break
            s += S
    return Windows(np.stack(W_items), np.stack(W_lv), np.stack(W_mask))


@dataclass
class EvalSet:
    users: np.ndarray      # int32 [Q]
    hist: np.ndarray       # int32 [Q, H]，右侧 -1 填充
    hist_lv: np.ndarray    # int8 [Q, H]
    hist_len: np.ndarray   # int32 [Q]
    target: np.ndarray     # int32 [Q] dense idx
    ban_ptr: np.ndarray    # int64 [Q+1]，每个查询要屏蔽的物料（之前曝光过的）
    ban_items: np.ndarray  # int32

    def subset(self, n: int, seed: int = 0) -> "EvalSet":
        if n <= 0 or n >= len(self.users):
            return self
        sel = np.sort(np.random.default_rng(seed).choice(len(self.users), n, replace=False))
        segs = [self.ban_items[self.ban_ptr[q]: self.ban_ptr[q + 1]] for q in sel]
        ptr = np.zeros(n + 1, dtype=np.int64)
        ptr[1:] = np.cumsum([len(x) for x in segs])
        return EvalSet(self.users[sel], self.hist[sel], self.hist_lv[sel], self.hist_len[sel], self.target[sel],
                       ptr, np.concatenate(segs) if segs else np.empty(0, np.int32))


def pack_eval(rows: list[tuple], H: int) -> EvalSet:
    """rows: (user, hist_items, hist_lv, target, banned_items)"""
    Q = len(rows)
    hist = np.full((Q, H), -1, dtype=np.int32)
    hlv = np.zeros((Q, H), dtype=np.int8)
    hl = np.zeros(Q, dtype=np.int32)
    users = np.zeros(Q, dtype=np.int32)
    tgt = np.zeros(Q, dtype=np.int32)
    ban_ptr = np.zeros(Q + 1, dtype=np.int64)
    bans = []
    for q, (u, h, lv, t, ban) in enumerate(rows):
        h, lv = h[-H:], lv[-H:]
        hist[q, : len(h)] = h
        hlv[q, : len(h)] = lv
        hl[q], users[q], tgt[q] = len(h), u, t
        bans.append(ban.astype(np.int32))
        ban_ptr[q + 1] = ban_ptr[q] + len(ban)
    ban_items = np.concatenate(bans) if bans else np.empty(0, np.int32)
    return EvalSet(users, hist, hlv, hl, tgt, ban_ptr, ban_items)


def official_round(hist: History, log: DayLog, H: int = 50, min_len: int = 20, L: int = 64, S: int = 32):
    """官方流式协议的一轮：当天每个用户最后一次点击做测试、倒数第二次做验证，其余做训练。
    历史 = 之前累积的点击 + 当天目标之前的点击，最多 H 个，少于 min_len 的样本不评测。"""
    seqs, val_rows, test_rows = [], [], []
    for ui, u in enumerate(log.users.tolist()):
        it, lv = hist.day_clicks(log, ui)
        s = log.user_slice(ui)
        click_pos = np.nonzero(log.click[s] == 1)[0]
        n_new = len(it)
        if n_new == 0:
            continue
        prev = hist.clicks.get(u, np.empty(0, np.int32))
        prev_lv = hist.lv.get(u, np.empty(0, np.int8))
        prev, prev_lv = prev[-H:], prev_lv[-H:]
        full = np.concatenate([prev, it]); full_lv = np.concatenate([prev_lv, lv])
        p = len(prev)
        ok = np.zeros(len(full), dtype=bool)
        ok[p: p + max(0, n_new - 2)] = True
        seqs.append((full, full_lv, ok))
        for k, rows in ((n_new - 1, test_rows), (n_new - 2, val_rows)):
            if k < 0:
                continue
            tau = p + k
            h0 = max(0, tau - H)
            if tau - h0 >= min_len:
                before = log.item[s][: click_pos[k]]
                ban = np.union1d(hist.seen.get(u, np.empty(0, np.int32)), before)
                rows.append((u, full[h0:tau], full_lv[h0:tau], int(full[tau]), ban))
    return make_windows(seqs, L, S), pack_eval(val_rows, H), pack_eval(test_rows, H)


def train_day(hist: History, log: DayLog, H: int = 50, L: int = 64, S: int = 32) -> Windows:
    """次日协议的训练：当天所有点击都可以作为目标（历史带上之前累积的点击）。"""
    seqs = []
    for ui, u in enumerate(log.users.tolist()):
        it, lv = hist.day_clicks(log, ui)
        if len(it) == 0:
            continue
        prev = hist.clicks.get(u, np.empty(0, np.int32))[-H:]
        prev_lv = hist.lv.get(u, np.empty(0, np.int8))[-H:]
        full = np.concatenate([prev, it]); full_lv = np.concatenate([prev_lv, lv])
        ok = np.zeros(len(full), dtype=bool)
        ok[len(prev):] = True
        seqs.append((full, full_lv, ok))
    return make_windows(seqs, L, S)


def nextday_eval(hist: History, log: DayLog, H: int = 50, min_len: int = 20, target: str = "click") -> EvalSet:
    """次日协议的评测：历史截至前一天结束。
    target="click"：目标是用户当天第一次点击；target="lv"：目标是当天第一次长播（有效播放）的点击。
    屏蔽集合 = 历史上曝光过的 + 当天目标之前曝光过的。"""
    rows = []
    for ui, u in enumerate(log.users.tolist()):
        if u not in hist.clicks:
            continue
        s = log.user_slice(ui)
        m = log.click[s] == 1
        if target == "lv":
            m = m & (log.long_view[s] == 1)
        pos = np.nonzero(m)[0]
        if len(pos) == 0:
            continue
        h, lv = hist.clicks[u][-H:], hist.lv[u][-H:]
        if len(h) >= min_len:
            first = pos[0]
            ban = np.union1d(hist.seen[u], log.item[s][:first])
            rows.append((u, h, lv, int(log.item[s][first]), ban))
    return pack_eval(rows, H)


def target_long_view(log: DayLog, users: np.ndarray) -> np.ndarray:
    """target="click" 时，每个查询的目标点击是不是长播。"""
    uidx = np.searchsorted(log.users, users)
    out = np.zeros(len(users), dtype=bool)
    for q, ui in enumerate(uidx):
        s = log.user_slice(ui)
        first = np.nonzero(log.click[s] == 1)[0][0]
        out[q] = log.long_view[s][first] == 1
    return out
