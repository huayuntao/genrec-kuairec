"""在线服务的流式状态：按事件时间顺序推进，每一步只看已经发生的事件。

离线评测（rerank.py 的 DayCtx / collect）是一次性拿到全天日志，再用“时间 < 查询时刻”的二分查找取数，
本身不穿越，但它和线上的实现方式完全不同。这里按线上的做法另写一套，给流式回放（replay.py）用：

- Window：滑动窗口计数器。事件按时间进入窗口、按时间离开窗口，计数随时间单调推进（线上 Flink 窗口聚合的做法）；
- HotScore：实时热门的衰减热度，每 5 分钟整点更新一次；
- StreamI2I：实时 i2i。点击事件到达时，用每个用户“当天最近 3 次点击”的环形缓冲生成共现，追加到增量区；
  增量区每隔一段时间并进主索引（主索引 + 增量区，类似 LSM），查询同时查两边；
- 首次曝光时刻、用户当天的曝光（会话）在 replay.py 里随事件更新。

所有时间都是相对第 t 天最早一条日志的毫秒数；前一天的事件时间为负。
"""
from __future__ import annotations

import math

import numpy as np
import torch

OFF = 2 * 86_400_000          # 与 i2i.py 相同：前一天的相对时间加上偏移后非负
SHIFT = 2 ** 32


class Window:
    """事件 (叶子, 时间) 已按时间排序。advance(tq) 之后，c[叶子] = 时间落在 [tq - width, tq) 的事件数（width=None 为不限）。"""

    def __init__(self, leaf: torch.Tensor, t: np.ndarray, nL: int, width: int | None = None):
        self.leaf, self.t, self.width = leaf, t, width
        self.add = self.exp = 0
        self.c = torch.zeros(nL, device=leaf.device)

    def advance(self, tq: int):
        dev = self.leaf.device
        k = int(np.searchsorted(self.t, tq, side="left"))
        if k > self.add:
            self.c.index_add_(0, self.leaf[self.add:k], torch.ones(k - self.add, device=dev))
            self.add = k
        if self.width is not None:
            e = int(np.searchsorted(self.t, tq - self.width, side="left"))
            if e > self.exp:
                self.c.index_add_(0, self.leaf[self.exp:e], torch.full((e - self.exp,), -1.0, device=dev))
                self.exp = e


class HotScore:
    """S[叶子] = Σ_{点击时间 t < b} exp(-(b - t) / tau)，b 是 5 分钟整点。每到一个整点：先整体衰减，再加上这 5 分钟的点击。"""

    def __init__(self, leaf: torch.Tensor, t: np.ndarray, nL: int, step: int, tau: int, tt: torch.Tensor | None = None):
        self.leaf, self.t, self.step, self.tau = leaf, t, step, tau
        self.tt = tt if tt is not None else torch.from_numpy(t).to(leaf.device)
        self.S = torch.zeros(nL, device=leaf.device)
        self.b, self.j = None, 0

    def advance(self, b: int):
        """推进到整点 b（相对时间、step 的整数倍、单调不减）。第一次调用时把 b 之前的点击一次性加进来（服务启动时的初始化），
        之后逐个整点更新，和线上定时任务一样。"""
        if self.b is None:
            self._tick(b, first=True)
        while self.b < b:
            self._tick(self.b + self.step)

    def _tick(self, b: int, first: bool = False):
        if not first:
            self.S.mul_(math.exp(-(b - self.b) / self.tau))
        k = int(np.searchsorted(self.t, b, side="left"))
        if k > self.j:
            self.S.index_add_(0, self.leaf[self.j:k], torch.exp(-(b - self.tt[self.j:k]).float() / self.tau))
        self.j, self.b = k, b


class PairGen:
    """按时间顺序到达的点击 -> i2i 共现。每个用户保留当天最近 W 次点击（环形缓冲，每天清空）；
    新点击 B 和缓冲里第 k 近的点击 A（k=1..W）组成 A→B，权重 1/k；B 必须在当天池里，A≠B。"""

    def __init__(self, n_users: int, W: int = 3, day_tag: int = 0):
        self.W, self.day_tag = W, day_tag
        self.ring = np.full((n_users, W), -1, dtype=np.int64)          # 最新的在最后一列

    def push(self, cu: np.ndarray, ci: np.ndarray, ct: np.ndarray, lof: np.ndarray, row: np.ndarray):
        """一批按时间（同时刻按日志行序）排好的点击：用户下标、物料、相对时间、这次点击在当天“按用户排列的点击序列”里的序号。
        返回 (键 a*SHIFT+t+OFF, 叶子, 权重, 次序)。次序 = (天, k, 点击序号)，只用来给键相同的共现定先后，
        与离线 i2i.I2I 的稳定排序一致（同一种子、同一时刻的共现在“最近 M 条”的截断处才有影响）。"""
        if len(cu) == 0:
            return np.empty(0, np.int64), np.empty(0, np.int32), np.empty(0, np.float16), np.empty(0, np.int64)
        o = np.argsort(cu, kind="stable")                               # 按用户分组，组内保持时间顺序
        cu, ci, ct, row = cu[o], ci[o], ct[o], row[o]
        uu, start, cnt = np.unique(cu, return_index=True, return_counts=True)
        grp = np.repeat(np.arange(len(uu)), cnt)
        j = np.arange(len(cu)) - start[grp]                             # 这次点击是该用户本批的第几次
        lb = lof[ci]
        keys, leaves, ws, ords = [], [], [], []
        for k in range(1, self.W + 1):
            from_batch = j >= k
            a = np.where(from_batch, ci[np.maximum(np.arange(len(cu)) - k, 0)],
                         self.ring[cu, np.clip(self.W - (k - j), 0, self.W - 1)])
            ok = (a >= 0) & (lb >= 0) & (a != ci)
            keys.append(a[ok] * SHIFT + (ct[ok] + OFF))
            leaves.append(lb[ok].astype(np.int32))
            ws.append(np.full(int(ok.sum()), 1.0 / k, dtype=np.float16))
            ords.append((self.day_tag * 4 + k) * 2 ** 40 + row[ok])
        # 更新环形缓冲：每个用户最近 W 次 = 旧缓冲接上本批点击后的最后 W 个
        end = start + cnt
        new = np.empty((len(uu), self.W), dtype=np.int64)
        for m in range(self.W):                                         # 第 m 新的点击放在第 W-1-m 列
            from_b = cnt > m
            new[:, self.W - 1 - m] = np.where(from_b, ci[np.maximum(end - 1 - m, 0)],
                                              self.ring[uu, np.clip(self.W - 1 - (m - cnt), 0, self.W - 1)])
        self.ring[uu] = new
        return np.concatenate(keys), np.concatenate(leaves), np.concatenate(ws), np.concatenate(ords)


class StreamI2I:
    """主索引（按 (键, 次序) 排序，常驻 GPU）+ 增量区（最近到达的共现）。查询结果与离线 i2i.I2I 一致：
    增量区里的共现都比主索引里的新，所以每个种子“最近的 M 条”先从增量区取，不够再从主索引补。
    这要求每次 append 的一批包含完整的同一时刻事件（回放时按时间切块，满足；同一时刻的共现不会被拆到两边）。"""

    def __init__(self, dev, merge_every: int = 4_000_000):
        self.dev, self.merge_every = dev, merge_every
        self.mk = np.empty(0, np.int64)
        self.ml = np.empty(0, np.int32)
        self.mw = np.empty(0, np.float16)
        self.mo = np.empty(0, np.int64)
        self.dk, self.dl, self.dw, self.do = [], [], [], []
        self.nd = 0
        self.g_main = self.g_delta = None
        self.n = 0
        self.merges = 0

    def append(self, k, l, w, o):
        """写入一批共现。要求这批的时间都晚于之前写入的（回放按时间切块，满足），所以同一种子下新旧键不会相等：
        GPU 上的增量区只需把新的一小块（CPU 上按 (键, 次序) 排好）接在后面做一次按键的稳定排序，不用整体重排。"""
        if len(k):
            self.dk.append(k)
            self.dl.append(l)
            self.dw.append(w)
            self.do.append(o)
            self.nd += len(k)
            self.n += len(k)
            if self.g_delta is not None:
                oo = np.lexsort((o, k))
                dk, dl, dw = self.g_delta
                ck = torch.cat([dk, torch.from_numpy(k[oo]).to(self.dev)])
                ck, idx = torch.sort(ck, stable=True)
                self.g_delta = (ck, torch.cat([dl, torch.from_numpy(l[oo]).to(self.dev)])[idx],
                                torch.cat([dw, torch.from_numpy(w[oo]).to(self.dev)])[idx])
        if self.nd >= self.merge_every:
            self.merge()

    def merge(self):
        """增量区并进主索引（CPU 上稳定排序；主索引和增量区各自有序时接近线性）。"""
        if not self.nd:
            return
        k = np.concatenate([self.mk] + self.dk)
        od = np.concatenate([self.mo] + self.do)
        o = np.lexsort((od, k))
        self.mk, self.mo = k[o], od[o]
        self.ml = np.concatenate([self.ml] + self.dl)[o]
        self.mw = np.concatenate([self.mw] + self.dw)[o]
        self.dk, self.dl, self.dw, self.do, self.nd = [], [], [], [], 0
        self.g_main = self.g_delta = None
        self.merges += 1

    def _gpu(self):
        if self.g_main is None:
            self.g_main = (torch.from_numpy(self.mk).to(self.dev), torch.from_numpy(self.ml).to(self.dev),
                           torch.from_numpy(self.mw).to(self.dev))
        if self.g_delta is None:
            if self.nd:
                k = np.concatenate(self.dk)
                o = np.lexsort((np.concatenate(self.do), k))
                self.g_delta = (torch.from_numpy(k[o]).to(self.dev), torch.from_numpy(np.concatenate(self.dl)[o]).to(self.dev),
                                torch.from_numpy(np.concatenate(self.dw)[o]).to(self.dev))
            else:
                e = torch.empty(0, dtype=torch.long, device=self.dev)
                self.g_delta = (e, e.int(), e.half())
        return self.g_main, self.g_delta

    @staticmethod
    def _recent(key, seeds, tq, M):
        """每个种子在这个索引里时间 < tq 的最近 M 条：返回下标 [b,S,M] 和有效位、有效条数 [b,S]。"""
        base = seeds.clamp(min=0) * SHIFT
        lo = torch.searchsorted(key, base)
        hi = torch.searchsorted(key, base + (tq + OFF).unsqueeze(1))
        idx = hi.unsqueeze(2) - 1 - torch.arange(M, device=seeds.device)
        valid = (idx >= lo.unsqueeze(2)) & (seeds >= 0).unsqueeze(2)
        return idx.clamp(min=0), valid, (hi - lo).clamp(max=M)

    @torch.no_grad()
    def query(self, seeds, seed_w, tq, brow, bleaf, nL: int, K: int, M: int, tau: float):
        """与 i2i.I2I.query 的定义相同（种子权重 × 共现权重 × 时间衰减，按叶子累加，屏蔽已看，取前 K）。"""
        (mk, ml, mw), (dk, dl, dw) = self._gpu()
        b, S = seeds.shape
        parts = []
        nd = torch.zeros(b, S, dtype=torch.long, device=seeds.device)
        if len(dk):
            di, dv, nd = self._recent(dk, seeds, tq, M)
            parts.append((dk, dl, dw, di, dv))
        if len(mk):
            mi, mv, _ = self._recent(mk, seeds, tq, M)
            mv = mv & (torch.arange(M, device=seeds.device) < (M - nd).unsqueeze(2))   # 增量区取了 nd 条，主索引只补 M-nd 条
            parts.append((mk, ml, mw, mi, mv))
        fks, scs = [], []
        for key, leaf, w, idx, valid in parts:
            t = (key[idx] & (SHIFT - 1)) - OFF
            age = (tq.view(b, 1, 1) - t).clamp(min=0).float()
            sc = seed_w.view(1, S, 1) * w[idx].float() * torch.exp(-age / tau)
            fk = torch.arange(b, device=seeds.device).view(b, 1, 1) * nL + leaf[idx].long()
            fks.append(fk[valid])
            scs.append(sc[valid])
        out = torch.full((b, K), -1, dtype=torch.long, device=seeds.device)
        if not fks:
            e = torch.empty(0, dtype=torch.long, device=seeds.device)
            return out, e, e.float()
        fk, sc = torch.cat(fks), torch.cat(scs)
        if len(bleaf):
            drop = torch.isin(fk, brow * nL + bleaf)
            fk, sc = fk[~drop], sc[~drop]
        if len(fk) == 0:
            return out, fk, sc
        uk, inv = torch.unique(fk, return_inverse=True)
        us = torch.zeros(len(uk), device=seeds.device).index_add_(0, inv, sc)
        r = uk // nL
        o = torch.argsort(us, descending=True, stable=True)
        o = o[torch.argsort(r[o], stable=True)]
        rs = r[o]
        rank = torch.arange(len(o), device=seeds.device) - torch.searchsorted(rs, torch.arange(b, device=seeds.device))[rs]
        keep = rank < K
        out[rs[keep], rank[keep]] = (uk[o] % nL)[keep]
        return out, uk, us
