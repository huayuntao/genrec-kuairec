"""CPU 小规模测试：xattn 头的训练损失、带约束 beam search、屏蔽、保量合并；实时 i2i 的因果性、屏蔽和打分；
去热度偏置解码和前缀下叶子 id 连续；前缀展开通道（只出展开范围内、按相似度降序、屏蔽生效）。"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "genrec"))
from types import SimpleNamespace  # noqa: E402

from decode import beam_search, prefix_logp, hit_rank, quota_merge  # noqa: E402
from i2i import I2I, score_of, seeds_of  # noqa: E402
from model import SeqRec  # noqa: E402
from tail import LeafEmb, expand_topk, leaf_range  # noqa: E402
from trie import SidTrie  # noqa: E402

torch.manual_seed(0)
rng = np.random.default_rng(0)
N_ITEMS = 300
sid = rng.integers(0, 4, size=(N_ITEMS, 8)).astype(np.int16)   # 码只用 0-3，前缀共享多
sid[:, 0] = rng.integers(0, 3, size=N_ITEMS)
emb = rng.standard_normal((N_ITEMS, 64)).astype(np.float16)


def test_trie_and_beam(xattn):
    m = SeqRec(d=32, layers=1, heads=2, max_len=16, head="gen", xattn=xattn)
    B, L = 4, 16
    items = torch.from_numpy(rng.integers(0, N_ITEMS, size=(B, L))).long()
    s, e = torch.from_numpy(sid)[items], torch.from_numpy(emb)[items]
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[0, 10:] = False
    h = m.encode(s, e, torch.zeros(B, L, dtype=torch.long), items, mask)
    tgt = torch.from_numpy(sid)[torch.roll(items, -1, 1)]
    tm = mask.clone(); tm[:, -1] = False
    loss = m.gen_loss(h, tgt, tm)
    assert loss.shape == (8,) and torch.isfinite(loss).all()
    loss.mean().backward()
    m.eval()
    pool = np.arange(0, N_ITEMS, 2)
    trie = SidTrie(sid, pool, N_ITEMS, device="cpu")
    hl = h.detach()[:, 5]
    mem, mm = (h.detach(), ~mask) if xattn else (None, None)
    with torch.no_grad():
        c, sc = beam_search(m, hl, 20, trie, mem=mem, mem_mask=mm)
        leaf = trie.lookup(c.reshape(-1, 8)).view(c.shape[:2])
        assert ((leaf >= 0) | ~torch.isfinite(sc)).all(), "约束解码产生了池外 SID"
        # 屏蔽：每个查询屏蔽池里前 100 个物料
        rows = torch.arange(B).repeat_interleave(100)
        ban_items = torch.from_numpy(np.tile(pool[:100], B)).long()
        c2, s2 = beam_search(m, hl, 20, trie, trie.banned_index(rows, ban_items), mem=mem, mem_mask=mm)
        banned_codes = torch.from_numpy(sid[pool[:100]]).long()
        unbanned_codes = torch.from_numpy(sid[pool[100:]]).long()
        for q in range(B):
            for j in range(20):
                if not torch.isfinite(s2[q, j]):
                    continue
                code = c2[q, j]
                in_banned = (banned_codes == code).all(1).any()
                in_ok = (unbanned_codes == code).all(1).any()
                assert in_ok or not in_banned, "屏蔽的物料被生成出来了"
        # 无约束也能跑
        c3, s3 = beam_search(m, hl, 20, mem=mem, mem_mask=mm)
        r = hit_rank(c3, s3, torch.from_numpy(sid[[0, 1, 2, 3]]).long())
        assert r.shape == (B,)
        # 保量合并
        fc, fs = beam_search(m, hl, 10, SidTrie(sid, pool[:50], N_ITEMS, device="cpu"), mem=mem, mem_mask=mm)
        mc, ms = quota_merge(c2, s2, fc, fs, K=10, q=3)
        assert mc.shape == (B, 10, 8)
    print(f"ok xattn={xattn}")


def test_i2i():
    # 用户 0 依次点 1、2、3（时刻 10、20、30）；用户 1 点 1、2（100、200）；用户 2 点 1、4（5000、5100，在查询之后）
    lg = SimpleNamespace(users=np.array([0, 1, 2]), ptr=np.array([0, 3, 5, 7]),
                         item=np.array([1, 2, 3, 1, 2, 1, 4], np.int32), click=np.ones(7, np.int8))
    tm = np.array([10, 20, 30, 100, 200, 5000, 5100])
    ii = I2I([(lg, tm)], torch.arange(10), t0=0, W=2)       # 叶子 = dense idx，都在池里
    assert ii.n == 5, "跨用户的点击不能配成对"
    seeds, sw, nb = torch.tensor([[1, -1]]), torch.tensor([1.0, 0.5]), torch.empty(0, dtype=torch.long)

    def q(tq, brow=nb, bleaf=nb, M=10):
        return ii.query(seeds, sw, torch.tensor([tq]), brow, bleaf, nL=10, K=3, M=M, tau=1e12)
    # 1→2 两次（权重 1 + 1），1→3 隔一次点击（权重 0.5）；1→4 发生在查询之后，不能出现
    out, uk, us = q(1000)
    assert out[0].tolist() == [2, 3, -1]
    s = score_of(uk, us, torch.zeros(1, 3, dtype=torch.long), torch.tensor([[2, 3, 4]]), 10)
    assert torch.allclose(s, torch.tensor([[2.0, 0.5, 0.0]]), atol=1e-4)
    assert q(1000, torch.tensor([0]), torch.tensor([2]))[0][0].tolist() == [3, -1, -1], "屏蔽的物料被召回了"
    assert q(1000, M=1)[0][0].tolist() == [2, -1, -1], "M=1 只取最近一条共现（t=200 的 1→2）"
    assert q(25)[0][0].tolist() == [2, -1, -1], "查询时刻 25 只能看到 t=20 的 1→2"
    assert seeds_of(torch.tensor([[5, 6, 7, -1]]), torch.tensor([3]), 4).tolist() == [[7, 6, 5, -1]]
    print("ok i2i")


def test_debias():
    m = SeqRec(d=32, layers=1, heads=2, max_len=16, head="gen").eval()
    pool = np.arange(0, N_ITEMS, 2)
    trie = SidTrie(sid, pool, N_ITEMS, device="cpu")
    hl = torch.randn(3, 32)
    zero = [torch.zeros(n) for n in trie.n_nodes]
    with torch.no_grad():
        c0, s0 = beam_search(m, hl, 20, trie)
        c1, s1 = beam_search(m, hl, 20, trie, prior=zero, alpha=1.0)
        assert torch.equal(c0, c1) and torch.allclose(s0, s1), "先验全 0 时应与原解码一致"
        c2, s2, tr = beam_search(m, hl, 20, trie, trace=True)
        assert torch.equal(c0, c2)
        leaf = trie.lookup(c2.reshape(-1, 8)).view(c2.shape[:2])
        fin = torch.isfinite(s2)
        assert torch.equal(tr["nodes"][-1][fin], leaf[fin]), "trace 的最后一层节点应是叶子"
        # 逐层打分（teacher forcing）与 beam 的累计分一致；复用第 1 层分数时也一致
        sel = torch.isfinite(s0)
        tp = prefix_logp(m, hl, c0.clamp(min=0), 8)
        assert torch.allclose(tp[..., -1][sel], s0[sel], atol=1e-4), "teacher forcing 分数应等于 beam 分数"
        lp0 = F.log_softmax(m.level_logits(hl, torch.zeros_like(hl), 0), -1)
        tp2 = prefix_logp(m, hl, c0.clamp(min=0), 3, lp0=lp0, chunk=7)
        assert torch.allclose(tp2, tp[..., :3], atol=1e-4), "复用第 1 层分数、分块时应一致"
        _, _, tf = beam_search(m, hl, 20, trie, trace=True, full_at=2)
        assert torch.allclose(tf["full"].flatten(1).max(1).values, tf["keys"][2][:, 0]), "第 3 层全部累计 log p 的最大值应是保留的第一名"
        # 第 3 层第 j 个 beam 对应第 2 层保留的第 j 个节点：每个保留下来的第 3 层节点的分数应能在 full 里按（父节点, 码）找到
        par = tf["nodes"][1]
        for q in range(3):
            for k in range(5):
                n3 = int(tf["nodes"][2][q, k])
                if n3 < 0:
                    continue
                leaf_k = (trie.path[:, 2] == n3).nonzero()[0, 0]
                code = int(sid[leaf_k, 2])
                jj = (par[q] == trie.path[leaf_k, 1]).nonzero()[0, 0]
                assert torch.isclose(tf["full"][q, jj, code], tf["keys"][2][q, k]), "full 的下标对不上"
        # 第 1 层码为 0 的整棵子树先验调得极高（每层的节点都调，和真实的节点频率一样逐层一致）：
        # beam 应完全避开它（其余分支物料足够多）
        pr = [z.clone() for z in zero]
        sub = trie.path[torch.from_numpy(pool[sid[pool, 0] == 0])]
        for lv in range(8):
            pr[lv][sub[:, lv]] = 100.0
        c3, s3 = beam_search(m, hl, 20, trie, prior=pr, alpha=1.0)
        f3 = torch.isfinite(s3)
        assert (c3[..., 0][f3] != 0).all(), "去偏后仍选了被压低的分支"
        assert (s3[:, :-1] >= s3[:, 1:]).all(), "返回的排序分应降序"
    # 每个节点下面的叶子 id 连续
    nL = trie.n_nodes[-1]
    rep = torch.full((nL,), -1, dtype=torch.long)
    lf = trie.path[:, -1]
    rep[lf[torch.from_numpy(pool)]] = torch.from_numpy(pool)
    lp = trie.path[rep]
    for lv in range(8):
        for nd in lp[:, lv].unique().tolist():
            ids = torch.nonzero(lp[:, lv] == nd).squeeze(1)
            assert int(ids.max() - ids.min() + 1) == len(ids), "叶子 id 不连续"
    print("ok debias")


def test_expand():
    pool = np.arange(0, N_ITEMS, 2)
    trie = SidTrie(sid, pool, N_ITEMS, device="cpu")
    nL = trie.n_nodes[-1]
    lf = trie.path[:, -1]
    rep = torch.full((nL,), -1, dtype=torch.long)
    rep[lf[torch.from_numpy(pool)]] = torch.from_numpy(pool)
    lp = trie.path[rep]
    lo, hi = leaf_range(lp, 1, trie.n_nodes[1], nL)
    E = LeafEmb(torch.from_numpy(emb), rep)
    full = torch.nn.functional.normalize(torch.from_numpy(emb)[rep].float(), dim=1).half()
    assert torch.equal(E[torch.arange(nL)], full), "按需计算的叶子向量应与整块算好的一致"
    nodes = torch.arange(trie.n_nodes[1]).flip(0).unsqueeze(0).repeat(2, 1)   # 两个查询，前缀顺序相同
    keys = torch.zeros(nodes.shape)
    prof = torch.nn.functional.normalize(torch.randn(2, 64), dim=1)
    P = 3
    allowed = torch.cat([torch.arange(int(lo[n]), int(hi[n])) for n in nodes[0, :P].tolist()])
    ban = allowed[0]
    out, sc, size = expand_topk(nodes, keys, P, lo, hi, E, prof, torch.tensor([0 * nL + int(ban)]), nL, K=5)
    assert int(size[0]) == len(allowed)
    for q in range(2):
        got = out[q][out[q] >= 0]
        assert torch.isin(got, allowed).all(), "展开出了范围外的叶子"
        assert (sc[q][: len(got)][:-1] >= sc[q][: len(got)][1:]).all(), "应按相似度降序"
        exp = min(5, len(allowed) - (1 if q == 0 else 0))
        assert len(got) == exp
    assert int(ban) not in out[0].tolist(), "屏蔽没生效"
    print("ok expand")


test_trie_and_beam(False)
test_trie_and_beam(True)
test_i2i()
test_debias()
test_expand()
