"""CPU 小规模测试：xattn 头的训练损失、带约束 beam search、屏蔽、保量合并。"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "genrec"))
from decode import beam_search, hit_rank, quota_merge  # noqa: E402
from model import SeqRec  # noqa: E402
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


test_trie_and_beam(False)
test_trie_and_beam(True)
