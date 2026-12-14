"""GPU 上的 SID 前缀树：按层存排序后的键（父节点 id * 512 + 码），节点 id 就是键在数组里的下标。

- allowed(level, parent)：给出每个父节点下允许的码（掩码）和对应的子节点 id，全部向量化；
- 按用户屏蔽（已看、负反馈）：屏蔽集合沿路径累加到每层节点上，子节点“池内物料数 - 该用户屏蔽数 > 0”才允许；
- lookup(codes)：查一个 8 位 SID 是否在池里（给无约束解码算无效率）。
"""
import numpy as np
import torch

LEVELS, CODES = 8, 512


class SidTrie:
    def __init__(self, sid: np.ndarray, items: np.ndarray, n_total: int, device="cuda"):
        """sid：全量物料的 SID [N,8]；items：进树的物料（dense idx）；n_total：dense idx 的上界。"""
        self.device = device
        s = sid[items].astype(np.int64)
        parent = np.zeros(len(items), dtype=np.int64)
        self.keys, self.count = [], []
        path = np.zeros((len(items), LEVELS), dtype=np.int64)
        for lv in range(LEVELS):
            key = parent * CODES + s[:, lv]
            uk, inv = np.unique(key, return_inverse=True)
            self.keys.append(torch.from_numpy(uk).to(device))
            self.count.append(torch.from_numpy(np.bincount(inv, minlength=len(uk))).to(device))
            path[:, lv] = inv
            parent = inv
        self.n_nodes = [len(k) for k in self.keys]
        # dense idx -> 在树里的路径（不在树里为 -1）
        self.path = torch.full((n_total, LEVELS), -1, dtype=torch.long, device=device)
        self.path[torch.from_numpy(items.astype(np.int64)).to(device)] = torch.from_numpy(path).to(device)
        self.n_items = len(items)

    # ---------- 用户屏蔽 ----------
    def banned_index(self, rows: torch.Tensor, items: torch.Tensor):
        """rows[k] 号查询屏蔽 items[k]（dense idx）。返回每层的 (排序键, 计数)，键 = 查询号 * 节点数 + 节点 id。"""
        p = self.path[items]                      # [K, 8]
        keep = p[:, 0] >= 0                       # 不在池里的物料不用管
        rows, p = rows[keep], p[keep]
        out = []
        for lv in range(LEVELS):
            k = rows * self.n_nodes[lv] + p[:, lv]
            uk, cnt = torch.unique(k, return_counts=True)
            out.append((uk, cnt))
        return out

    @staticmethod
    def _lookup_count(index, keys):
        uk, cnt = index
        if len(uk) == 0:
            return torch.zeros_like(keys)
        i = torch.searchsorted(uk, keys).clamp(max=len(uk) - 1)
        return torch.where(uk[i] == keys, cnt[i], torch.zeros_like(keys))

    # ---------- 解码约束 ----------
    def allowed(self, lv: int, parent: torch.Tensor, qrow: torch.Tensor | None = None, banned=None):
        """parent [M]：第 lv 层的父节点 id（lv=0 时全为 0）；qrow [M]：每行属于哪个查询（用于屏蔽）。
        返回 mask [M,512] bool、child [M,512] long（不允许处为 -1）。"""
        keys = self.keys[lv]
        M = parent.shape[0]
        base = parent * CODES
        lo = torch.searchsorted(keys, base)
        hi = torch.searchsorted(keys, base + CODES)
        cnt = hi - lo
        rows = torch.repeat_interleave(torch.arange(M, device=parent.device), cnt)
        start = torch.cumsum(cnt, 0) - cnt
        pos = lo[rows] + (torch.arange(len(rows), device=parent.device) - start[rows])
        codes = keys[pos] - base[rows]
        if banned is not None:
            avail = self.count[lv][pos] - self._lookup_count(banned[lv], qrow[rows] * self.n_nodes[lv] + pos)
            ok = avail > 0
            rows, codes, pos = rows[ok], codes[ok], pos[ok]
        mask = torch.zeros((M, CODES), dtype=torch.bool, device=parent.device)
        child = torch.full((M, CODES), -1, dtype=torch.long, device=parent.device)
        mask[rows, codes] = True
        child[rows, codes] = pos
        return mask, child

    def lookup(self, codes: torch.Tensor) -> torch.Tensor:
        """codes [M,8] -> 叶子节点 id，不在池里为 -1。"""
        node = torch.zeros(codes.shape[0], dtype=torch.long, device=codes.device)
        ok = torch.ones_like(node, dtype=torch.bool)
        for lv in range(LEVELS):
            keys = self.keys[lv]
            k = node * CODES + codes[:, lv].long()
            i = torch.searchsorted(keys, k).clamp(max=len(keys) - 1)
            ok &= keys[i] == k
            node = torch.where(ok, i, torch.zeros_like(i))
        return torch.where(ok, node, torch.full_like(node, -1))
