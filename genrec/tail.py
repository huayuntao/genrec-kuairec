"""第五轮：生成式召回的长尾补救（去热度偏置的先验、前缀展开通道）。

- node_prior：叶子上的点击数 -> 每层节点的 log 平滑频率，供 decode.beam_search 去偏用；
- leaf_range：第 lv 层每个节点下面的叶子 id 区间（叶子 id 按路径排序，所以是连续的一段）；
- user_profile：用户最近 S 次点击的多模态向量（越近权重越大）；
- LeafEmb：叶子的归一化向量，按需计算；
- expand_rows / seg_z：展开前缀下的全部叶子；按查询标准化分数；
- expand_topk：取 beam 在某一层的前 P 个前缀，展开下面当天池里的全部物料，按与用户画像的余弦相似度取前 K，屏蔽已看。
"""
import torch
import torch.nn.functional as F

from i2i import seeds_of
from trie import LEVELS


def node_prior(trie, lpath, leaf_cnt, s=1.0, start=0):
    """lpath [nL,8]：每个叶子的路径；leaf_cnt [nL]：点击数。start 之前的层先验置 0（不去偏）。"""
    out = []
    for lv in range(LEVELS):
        c = torch.zeros(trie.n_nodes[lv], device=leaf_cnt.device).index_add_(0, lpath[:, lv], leaf_cnt)
        p = torch.log((c + s) / (c.sum() + s * len(c)))
        out.append(p if lv >= start else torch.zeros_like(p))
    return out


def leaf_range(lpath, lv, n_nodes, nL):
    """返回第 lv 层每个节点下面叶子的 [lo, hi)。"""
    dev = lpath.device
    ar = torch.arange(nL, device=dev)
    lo = torch.full((n_nodes,), nL, dtype=torch.long, device=dev).scatter_reduce(0, lpath[:, lv], ar, "amin")
    hi = torch.zeros(n_nodes, dtype=torch.long, device=dev).scatter_reduce(0, lpath[:, lv], ar, "amax") + 1
    n = torch.bincount(lpath[:, lv], minlength=n_nodes)
    assert bool(((hi - lo) == n).all()), "叶子 id 不连续"
    return lo, hi


def user_profile(emb, hist, hl, S=20, decay=0.9):
    """emb：物料多模态向量 [N,64]；hist [b,H] 右侧 -1 填充；返回归一化的画像 [b,64]。"""
    sd = seeds_of(hist, hl, S)
    w = (decay ** torch.arange(S, device=hist.device).float()) * (sd >= 0)
    se = F.normalize(emb[sd.clamp(min=0)].float(), dim=2)
    return F.normalize((se * w.unsqueeze(-1)).sum(1), dim=1)


class LeafEmb:
    """叶子的归一化多模态向量，用到时从物料向量现算：不常驻一份 [叶子数, 64] 的拷贝（后几天的物料池有约 500 万个叶子，
    12 GB 显卡放不下）。和预先整块算好再转 fp16 的结果只差浮点舍入。"""

    def __init__(self, emb, rep):
        self.emb, self.rep = emb, rep

    def __getitem__(self, idx):
        return F.normalize(self.emb[self.rep[idx]].float(), dim=-1).half()


def seg_topk(rows, score, b, k):
    """按行取分数最高的 k 个：返回 (行, 行内名次, 原下标)。"""
    o = torch.argsort(score, descending=True, stable=True)
    o = o[torch.argsort(rows[o], stable=True)]
    r = rows[o]
    cnt = torch.bincount(r, minlength=b)
    pos = torch.arange(len(r), device=rows.device) - (torch.cumsum(cnt, 0) - cnt)[r]
    keep = pos < k
    return r[keep], pos[keep], o[keep]


def expand_rows(nodes, keys, P, lo_k, hi_k):
    """nodes/keys [b,B]：beam 在第 k 层保留的节点和排序分（已按分数降序）。展开前 P 个前缀下面的全部叶子。
    返回 (行 [M]，叶子 [M]，来自第几个前缀 [M]，每行展开的物料数 [b])。"""
    b = nodes.shape[0]
    dev = nodes.device
    nd = nodes[:, :P]
    ok = torch.isfinite(keys[:, :P]) & (nd >= 0)
    st = lo_k[nd.clamp(min=0)]
    ln = ((hi_k - lo_k)[nd.clamp(min=0)] * ok).reshape(-1)
    size = ln.view(b, -1).sum(1)
    tot = int(ln.sum())
    if tot == 0:
        e = torch.empty(0, dtype=torch.long, device=dev)
        return e, e, e, size
    rows = torch.arange(b, device=dev).repeat_interleave(nd.shape[1]).repeat_interleave(ln)
    j = torch.arange(nd.shape[1], device=dev).repeat(b).repeat_interleave(ln)
    base = st.reshape(-1).repeat_interleave(ln)
    within = torch.arange(tot, device=dev) - (torch.cumsum(ln, 0) - ln).repeat_interleave(ln)
    return rows, base + within, j, size


def seg_z(rows, x, b):
    """按行标准化（每个查询展开出来的物料各自减均值、除标准差）；-inf 先换成该行最小值减 1。"""
    fin = torch.isfinite(x)
    big = torch.full((b,), float("inf"), device=x.device).scatter_reduce(0, rows[fin], x[fin], "amin")
    x = torch.where(fin, x, big[rows].nan_to_num(posinf=0.0) - 1.0)
    n = torch.bincount(rows, minlength=b).clamp(min=1).float()
    m = torch.zeros(b, device=x.device).index_add_(0, rows, x) / n
    v = torch.zeros(b, device=x.device).index_add_(0, rows, (x - m[rows]) ** 2) / n
    return (x - m[rows]) / v.sqrt().clamp(min=1e-6)[rows]


@torch.no_grad()
def expand_topk(nodes, keys, P, lo_k, hi_k, E, prof, ban_key, nL, K=200, chunk=16, score_fn=None):
    """展开 beam 第 k 层前 P 个前缀下的物料，屏蔽已看，按分数取前 K。E [nL,64]：叶子的归一化向量。
    ban_key：查询号 * nL + 叶子。score_fn(c0, 块内行号, 叶子, 前缀序号, 余弦, 块内查询数) -> 分数；不给就只用余弦（第五轮）。
    返回 (叶子 [b,K]，不足为 -1；分数 [b,K]；展开的物料数 [b])。"""
    b = nodes.shape[0]
    dev = nodes.device
    out = torch.full((b, K), -1, dtype=torch.long, device=dev)
    outs = torch.full((b, K), float("-inf"), device=dev)
    size = torch.zeros(b, dtype=torch.long, device=dev)
    for c0 in range(0, b, chunk):
        c1 = min(c0 + chunk, b)
        nb = c1 - c0
        rows, leaf, j, size[c0:c1] = expand_rows(nodes[c0:c1], keys[c0:c1], P, lo_k, hi_k)
        if len(rows) == 0:
            continue
        keep = ~torch.isin((c0 + rows) * nL + leaf, ban_key)
        rows, leaf, j = rows[keep], leaf[keep], j[keep]
        sc = (E[leaf].float() * prof[c0 + rows]).sum(1)
        if score_fn is not None:
            sc = score_fn(c0, rows, leaf, j, sc, nb)
        r, pos, o = seg_topk(rows, sc, nb, K)
        out[c0 + r, pos] = leaf[o]
        outs[c0 + r, pos] = sc[o]
    return out, outs, size
