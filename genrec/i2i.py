"""实时 i2i（item-to-item）召回：同一个用户点了 A 之后紧接着点了 B，记一条 A→B 的共现。

bad case 分析里，当天点击 ≤100 的长尾视频占官方测试查询的 55%，四路召回的并集只覆盖其中 0.8%：
生成式和双塔对它们打分都低，热门和新视频通道按热度选，天然选不到。i2i 不看物料本身热不热，
只看“刚点过的视频后面别人接着点了什么”，是业务里召回长尾和中长尾的常用通道。

- 共现来自前一天和当天的点击序列：每次点击往后看 W 次点击，权重 1/间隔；
- 只用查询时刻之前发生的共现（调用方传入的 tq 已经减掉统计延迟），没有未来信息；
- 每个种子（用户最近 S 次点击，越近权重越大）取它最近的 M 条共现，按 种子权重 × 共现权重 × 时间衰减 累加；
- B 必须在当天物料池里，结果按 SID 叶子去重，并去掉用户看过的物料。
"""
import numpy as np
import torch

OFF = 2 * 86_400_000          # 前一天的相对时间是负数，加上偏移后非负
SHIFT = 2 ** 32


class I2I:
    def __init__(self, days, leaf_of: torch.Tensor, t0: int, W: int = 3):
        """days：[(DayLog, 每行的时间戳 ndarray)]；leaf_of：dense idx -> 当天物料池里的叶子（-1 表示不在池里）。"""
        # 在 CPU 上构造和排序（两天约 7 千万条，GPU 上排序要额外 1 GB 以上），排好后只把结果搬到 GPU
        dev = leaf_of.device
        lof = leaf_of.cpu().numpy()
        keys, leaves, ws = [], [], []
        for lg, tm in days:
            clk = lg.click == 1
            ci = lg.item[clk].astype(np.int64)
            ct = tm[clk].astype(np.int64) - t0
            cu = np.repeat(np.arange(len(lg.users)), np.diff(lg.ptr))[clk]
            for k in range(1, W + 1):
                same = cu[:-k] == cu[k:]
                a, b, t = ci[:-k][same], ci[k:][same], ct[k:][same]
                lb = lof[b]
                ok = (lb >= 0) & (a != b)
                keys.append(a[ok] * SHIFT + (t[ok] + OFF))
                leaves.append(lb[ok].astype(np.int32))
                ws.append(np.full(int(ok.sum()), 1.0 / k, dtype=np.float16))
        key = np.concatenate(keys)
        o = np.argsort(key, kind="stable")
        self.key = torch.from_numpy(key[o]).to(dev)
        self.leaf = torch.from_numpy(np.concatenate(leaves)[o]).to(dev)       # int32，查询时再转 long
        self.w = torch.from_numpy(np.concatenate(ws)[o]).to(dev)
        self.n = len(key)

    @torch.no_grad()
    def query(self, seeds, seed_w, tq, brow, bleaf, nL: int, K: int, M: int = 300, tau: float = 12 * 3_600_000):
        """seeds [b,S]：种子物料 dense idx（-1 无效）；seed_w [S]；tq [b]：查询的相对时间（已减统计延迟）；
        brow/bleaf：要屏蔽的 (行, 叶子)。返回 (top-K 叶子 [b,K]，-1 填充；所有被打分的键 row*nL+leaf 与分数)。"""
        dev = seeds.device
        b, S = seeds.shape
        base = seeds.clamp(min=0) * SHIFT
        lo = torch.searchsorted(self.key, base)
        hi = torch.searchsorted(self.key, base + (tq + OFF).unsqueeze(1))
        idx = hi.unsqueeze(2) - 1 - torch.arange(M, device=dev)                       # 每个种子最近的 M 条
        valid = (idx >= lo.unsqueeze(2)) & (seeds >= 0).unsqueeze(2)
        idx = idx.clamp(min=0)
        t = (self.key[idx] & (SHIFT - 1)) - OFF
        age = (tq.view(b, 1, 1) - t).clamp(min=0).float()
        sc = seed_w.view(1, S, 1) * self.w[idx].float() * torch.exp(-age / tau)
        fk = torch.arange(b, device=dev).view(b, 1, 1) * nL + self.leaf[idx].long()
        fk, sc = fk[valid], sc[valid]
        if len(bleaf):
            drop = torch.isin(fk, brow * nL + bleaf)
            fk, sc = fk[~drop], sc[~drop]
        out = torch.full((b, K), -1, dtype=torch.long, device=dev)
        if len(fk) == 0:
            return out, fk, sc
        uk, inv = torch.unique(fk, return_inverse=True)
        us = torch.zeros(len(uk), device=dev).index_add_(0, inv, sc)
        r = uk // nL
        o = torch.argsort(us, descending=True, stable=True)
        o = o[torch.argsort(r[o], stable=True)]                                         # 先按行、行内按分数降序
        rs = r[o]
        rank = torch.arange(len(o), device=dev) - torch.searchsorted(rs, torch.arange(b, device=dev))[rs]
        keep = rank < K
        out[rs[keep], rank[keep]] = (uk[o] % nL)[keep]
        return out, uk, us


def score_of(uk, us, rows, leaves, nL: int):
    """查候选 (行, 叶子) 的 i2i 分数，没被打分的为 0。rows/leaves 同形状。"""
    if len(uk) == 0:
        return torch.zeros(leaves.shape, device=leaves.device)
    q = rows * nL + leaves.clamp(min=0)
    p = torch.searchsorted(uk, q).clamp(max=len(uk) - 1)
    hit = (uk[p] == q) & (leaves >= 0)
    return torch.where(hit, us[p], torch.zeros_like(us[p]))


def seeds_of(hist: torch.Tensor, hl: torch.Tensor, S: int):
    """用户最近 S 次点击（最近的在第 0 列），不足的位置为 -1。hist [b,H] 右侧 -1 填充，hl [b]。"""
    pos = hl.unsqueeze(1) - 1 - torch.arange(S, device=hist.device)
    ok = pos >= 0
    return torch.where(ok, hist.gather(1, pos.clamp(min=0)), torch.full_like(pos, -1))
