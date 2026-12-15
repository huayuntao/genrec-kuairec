"""解码与评测：

- beam_search：分层 SID beam search，可选前缀树约束（物料池）和按用户屏蔽（已看、负反馈）；
- prefix_logp：给定物料逐层打分（teacher forcing），第六轮给粗排的所有候选算生成式分；
- quota_merge：新内容保量。主 beam 在全池树上搜，保量 beam 只在新物料树上搜，前 K 里保证 q 个新物料，按模型分数统一排序；
- dot_retrieve：点积双塔在物料池上全量打分取前 K，可选屏蔽；
- metrics：HR@K、NDCG@K（按 SID 相等判命中，与官方评测一致）。
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from trie import CODES, LEVELS, SidTrie


@torch.no_grad()
def beam_search(model, h, B: int, trie: SidTrie | None = None, banned=None, mem=None, mem_mask=None,
                prior=None, alpha: float = 0.0, trace: bool = False, full_at: int | None = None):
    """h [N,d] -> codes [N,B,8]、scores [N,B]（无效位置分数为 -inf）。mem/mem_mask 供 xattn 头使用。

    去热度偏置（需要前缀树）：prior[lv] 是第 lv 层每个节点的 log 先验频率，beam 每一层按
    “累计 log p − alpha · prior[lv][节点]” 排序和剪枝，累计 log p 本身不变；返回的 scores 是排序用的分数。
    alpha=0 或 prior=None 时与原来完全一致。
    trace=True 时多返回 {"nodes": 每层保留的节点 id [N,B]，"keys": 每层排序分 [N,B]，"raw": 最终的累计 log p}；
    再给 full_at=lv 时，还返回第 lv 层剪枝前的全部累计 log p（"full" [N,上一层保留的 beam 数,512]，不允许处为 -inf，
    不含去偏项）：第 j 个 beam 对应 trace["nodes"][lv-1][:, j]。"""
    N, d = h.shape
    dev = h.device
    off = model.offset
    adj = prior is not None and alpha != 0.0 and trie is not None
    zero = torch.zeros(N, d, device=dev)
    lp = F.log_softmax(model.level_logits(h, zero, 0, mem, mem_mask), -1)          # [N,512]
    child = None
    if trie is not None:
        mask, child = trie.allowed(0, torch.zeros(N, dtype=torch.long, device=dev),
                                   torch.arange(N, device=dev), banned)
        lp = lp.masked_fill(~mask, float("-inf"))
    key = lp - alpha * prior[0][child.clamp(min=0)] if adj else lp
    skey, codes = key.topk(min(B, CODES), dim=-1)                    # [N,B]
    scores = lp.gather(1, codes) if adj else skey
    Bc = scores.shape[1]
    seq = codes.unsqueeze(-1)
    ps = model.prefix(codes + off[0])                                # [N,B,d]
    parent = child.gather(1, codes) if trie is not None else None    # [N,B]
    tr = {"nodes": [parent], "keys": [skey]} if trace else None
    qrow = torch.arange(N, device=dev).repeat_interleave(Bc)
    for lv in range(1, LEVELS):
        logits = model.level_logits(h.unsqueeze(1).expand(-1, Bc, -1), ps, lv, mem, mem_mask)   # [N,B,512]
        lp = F.log_softmax(logits, -1) + scores.unsqueeze(-1)
        if trie is not None:
            par = parent.reshape(-1)
            valid = par >= 0
            mask, ch = trie.allowed(lv, par.clamp(min=0), qrow, banned)
            mask &= valid.unsqueeze(-1)
            lp = lp.masked_fill(~mask.view(N, Bc, CODES), float("-inf"))
            ch = ch.view(N, Bc, CODES)
        if trace and lv == full_at:
            tr["full"] = lp.view(N, Bc, CODES).clone()
        key = lp - alpha * prior[lv][ch.clamp(min=0)] if adj else lp
        skey, ix = key.view(N, Bc * CODES).topk(Bc, dim=-1)
        scores = lp.view(N, Bc * CODES).gather(1, ix) if adj else skey
        bi, ci = ix // CODES, ix % CODES
        seq = torch.cat([seq.gather(1, bi.unsqueeze(-1).expand(-1, -1, seq.shape[-1])), ci.unsqueeze(-1)], -1)
        ps = ps.gather(1, bi.unsqueeze(-1).expand(-1, -1, d)) + model.prefix(ci + off[lv])
        if trie is not None:
            parent = ch[torch.arange(N, device=dev).unsqueeze(1), bi, ci]
        if trace:
            tr["nodes"].append(parent)
            tr["keys"].append(skey)
    if trace:
        tr["raw"] = scores
        return seq, skey, tr
    return seq, skey


@torch.no_grad()
def prefix_logp(model, h, codes, L: int, lp0=None, chunk: int = 32768):
    """给定物料的 SID 逐层打分（teacher forcing）：h [N,d]，codes [N,C,>=L]（无效候选随便给个合法码）
    -> 前 L 层逐层累计 log p [N,C,L]。与 beam search 用的是同一个 level_logits，所以 beam 里的物料分数一致。
    lp0 [N,512]：第 1 层的 log_softmax（只依赖用户，可以复用已经算好的）。按行分块，显存与候选数无关。"""
    N, C = codes.shape[:2]
    out = torch.empty(N * C, L, device=h.device)
    cf = codes.reshape(N * C, -1)[:, :L].long()
    r = torch.arange(N, device=h.device).repeat_interleave(C)
    off = model.offset
    for i in range(0, N * C, chunk):
        rr, cc = r[i: i + chunk], cf[i: i + chunk]
        hh = h[rr]
        ps = torch.zeros_like(hh)
        if lp0 is not None:
            acc = lp0[rr].float().gather(1, cc[:, :1]).squeeze(1)
        else:
            acc = F.log_softmax(model.level_logits(hh, ps, 0), -1).gather(1, cc[:, :1]).squeeze(1)
        out[i: i + chunk, 0] = acc
        for lv in range(1, L):
            ps = ps + model.prefix(cc[:, lv - 1] + off[lv - 1])
            acc = acc + F.log_softmax(model.level_logits(hh, ps, lv), -1).gather(1, cc[:, lv: lv + 1]).squeeze(1)
            out[i: i + chunk, lv] = acc
    return out.view(N, C, L)


def quota_merge(main_codes, main_scores, fresh_codes, fresh_scores, K: int, q: int):
    """主列表取前 K-q（去掉与保量列表重复的），保量列表取前 q 个有效项，合并后按分数排序。"""
    N = main_codes.shape[0]
    fc, fs = fresh_codes[:, :q], fresh_scores[:, :q]
    # 主列表里与保量列表重复的项分数置 -inf
    dup = (main_codes.unsqueeze(2) == fc.unsqueeze(1)).all(-1).any(-1)   # [N,Bm]
    ms = main_scores.masked_fill(dup, float("-inf"))
    n_fresh_valid = torch.isfinite(fs).sum(1, keepdim=True)
    # 每行主列表取 K - 有效保量数 个
    order = ms.argsort(dim=1, descending=True)
    mc, ms = main_codes.gather(1, order.unsqueeze(-1).expand(-1, -1, LEVELS)), ms.gather(1, order)
    take = (torch.arange(mc.shape[1], device=mc.device).unsqueeze(0) < (K - n_fresh_valid))
    ms = ms.masked_fill(~take, float("-inf"))
    codes = torch.cat([mc, fc], 1)
    scores = torch.cat([ms, fs], 1)
    o = scores.argsort(dim=1, descending=True)[:, :K]
    return codes.gather(1, o.unsqueeze(-1).expand(-1, -1, LEVELS)), scores.gather(1, o)


@torch.no_grad()
def dot_retrieve(user_vec, item_vec_fn, pool: torch.Tensor, K: int, banned_rows=None, banned_items=None,
                 chunk: int = 400_000):
    """user_vec [N,d]；item_vec_fn(idx)->[n,d]；pool：物料池 dense idx。返回 top-K 的 dense idx [N,K] 与分数。"""
    N = user_vec.shape[0]
    best_s = torch.full((N, K), float("-inf"), device=user_vec.device)
    best_i = torch.full((N, K), -1, dtype=torch.long, device=user_vec.device)
    for s in range(0, len(pool), chunk):
        idx = pool[s: s + chunk]
        sc = user_vec @ item_vec_fn(idx).T                            # [N,c]
        if banned_rows is not None:
            # 把屏蔽的 (行, 物料) 置 -inf：先找物料在本块里的位置
            pos = torch.searchsorted(idx, banned_items).clamp(max=len(idx) - 1)
            hit = idx[pos] == banned_items
            sc[banned_rows[hit], pos[hit]] = float("-inf")
        s2, i2 = sc.topk(min(K, sc.shape[1]), dim=1)
        cat_s = torch.cat([best_s, s2], 1)
        cat_i = torch.cat([best_i, idx[i2]], 1)
        o = cat_s.topk(K, dim=1).indices
        best_s, best_i = cat_s.gather(1, o), cat_i.gather(1, o)
    return best_i, best_s


def hit_rank(pred_codes, pred_scores, tgt_codes):
    """返回每个查询命中的名次（0 起），未命中为 -1。按 SID 相等判命中。"""
    eq = (pred_codes == tgt_codes.unsqueeze(1)).all(-1) & torch.isfinite(pred_scores)
    first = torch.where(eq.any(1), eq.float().argmax(1), torch.full_like(eq[:, 0], -1, dtype=torch.long))
    return first


def metrics(ranks: np.ndarray, ks=(10, 20, 50, 100, 200)) -> dict:
    out = {}
    n = len(ranks)
    for k in ks:
        hit = (ranks >= 0) & (ranks < k)
        out[f"HR@{k}"] = hit.sum() / n
        out[f"NDCG@{k}"] = np.sum(1.0 / np.log2(ranks[hit] + 2)) / n
    return out
