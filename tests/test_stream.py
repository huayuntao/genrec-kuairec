"""在线流式状态（stream.py）和离线实现逐项对齐（CPU、合成数据）：
滑动窗口计数 = 按时间二分计数；5 分钟逐点更新的热度 = 闭式公式；流式 i2i（环形缓冲生成共现 + 主索引/增量区，
中途多次合并）= 离线一次性构造的 i2i.I2I。"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "genrec"))
from i2i import I2I  # noqa: E402
from stream import HotScore, PairGen, StreamI2I, Window  # noqa: E402

rng = np.random.default_rng(1)


def events(n, nL, t_lo, t_hi):
    t = np.sort(rng.integers(t_lo, t_hi, n))
    return torch.from_numpy(rng.integers(0, nL, n)), t


def test_window_matches_binary_search_counts():
    nL = 7
    leaf, t = events(500, nL, -5000, 20000)
    w30, wall = Window(leaf, t, nL, 3000), Window(leaf, t, nL)
    lf = leaf.numpy()
    for tq in sorted(rng.integers(-6000, 21000, 60).tolist()):
        w30.advance(tq)
        wall.advance(tq)
        for l_ in range(nL):
            m = lf == l_
            assert w30.c[l_] == ((t[m] >= tq - 3000) & (t[m] < tq)).sum()
            assert wall.c[l_] == (t[m] < tq).sum()


def test_hot_score_matches_closed_form():
    nL, step, tau = 5, 300, 1800
    leaf, t = events(400, nL, -10000, 30000)
    h = HotScore(leaf, t, nL, step, tau)
    for b in range(0, 30000, step * 7):
        h.advance(b)
        m = t < b
        ref = np.zeros(nL)
        np.add.at(ref, leaf.numpy()[m], np.exp(-(b - t[m]) / tau))
        assert np.allclose(h.S.numpy(), ref, rtol=1e-4, atol=1e-6)


def day_log(n_users, n_rows, n_items, t_lo, t_hi):
    """每个用户的行按时间排好（与 KuaiRecV2 处理后的日志一致），同一时刻可以有多行。"""
    users = np.arange(n_users)
    cnt = rng.multinomial(n_rows, np.ones(n_users) / n_users)
    ptr = np.concatenate([[0], np.cumsum(cnt)])
    item = rng.integers(0, n_items, n_rows).astype(np.int32)
    click = (rng.random(n_rows) < 0.6).astype(np.int8)
    tm = np.concatenate([np.sort(rng.integers(t_lo, t_hi, c)) // 7 * 7 for c in cnt])   # 粗粒度时间，制造同一时刻
    return SimpleNamespace(users=users, ptr=ptr, item=item, click=click), tm


def stream_i2i(days, lof, merge_every, chunk, on_cut=None):
    """按线上的方式构造：每天按时间（同一时刻按行序）把点击推给 PairGen，按时间切块（同一时刻不拆开）写入 StreamI2I。"""
    s = StreamI2I(torch.device("cpu"), merge_every=merge_every)
    for tag, (lg, tm) in enumerate(days):
        o = np.argsort(tm, kind="stable")
        cu = np.repeat(np.arange(len(lg.users)), np.diff(lg.ptr))[o]
        crank = (np.cumsum(lg.click == 1) - 1)[o]
        c = lg.click[o] == 1
        pg = PairGen(len(lg.users), 3, day_tag=tag)
        cu, ci, ct, cr = cu[c], lg.item[o][c].astype(np.int64), tm[o][c], crank[c]
        cuts = [0] + [i for i in range(chunk, len(ct), chunk) if ct[i] != ct[i - 1]] + [len(ct)]
        for i, j in zip(cuts[:-1], cuts[1:]):
            s.append(*pg.push(cu[i:j], ci[i:j], ct[i:j], lof, cr[i:j]))
            if on_cut is not None and j < len(ct):
                on_cut(s, int(ct[j]))                                   # 此刻索引里只有时间 < ct[j] 的共现
    return s


def test_stream_i2i_matches_offline_index():
    n_items, nL = 40, 40
    lof = np.arange(n_items)
    lof[rng.choice(n_items, 5, replace=False)] = -1                    # 有些物料不在当天池里
    prev = day_log(30, 600, n_items, -80000, -1)
    today = day_log(30, 700, n_items, 0, 80000)
    off = I2I([prev, today], torch.from_numpy(lof), t0=0, W=3)
    on = stream_i2i([prev, today], lof, merge_every=97, chunk=13)      # 中途合并很多次，增量区也常不为空
    assert on.n == off.n and on.merges > 3
    seeds = torch.from_numpy(rng.integers(-1, n_items, (25, 6)))
    sw = 0.9 ** torch.arange(6).float()
    brow = torch.from_numpy(rng.integers(0, 25, 30))
    bleaf = torch.from_numpy(rng.integers(0, nL, 30))
    for tq in (-50000, 100, 30000, 79999):
        tqt = torch.full((25,), tq)
        for M in (1, 4, 50):
            a = off.query(seeds, sw, tqt, brow, bleaf, nL, K=8, M=M, tau=5e4)
            b = on.query(seeds, sw, tqt, brow, bleaf, nL, K=8, M=M, tau=5e4)
            assert torch.equal(a[1], b[1]), "被打分的 (查询, 叶子) 集合不同"
            assert torch.allclose(a[2], b[2], rtol=1e-5), "分数不同"
            # 名次只在分数并列时可能不同
            for r in range(25):
                if not torch.equal(a[0][r], b[0][r]):
                    sa = {int(x): float(s) for x, s in zip(a[1], a[2]) if x // nL == r}
                    assert sorted(sa.get(r * nL + int(x), -1) for x in a[0][r]) == \
                        sorted(sa.get(r * nL + int(x), -1) for x in b[0][r])


def test_stream_i2i_interleaved_queries():
    """边写边查（线上的方式：每个请求前写入新点击，GPU 增量区增量维护）：每次查询都与离线全量索引在同一时刻的结果一致。"""
    n_items, nL = 30, 30
    lof = np.arange(n_items)
    prev = day_log(20, 300, n_items, -40000, -1)
    today = day_log(20, 400, n_items, 0, 40000)
    off = I2I([prev, today], torch.from_numpy(lof), t0=0, W=3)
    seeds = torch.from_numpy(rng.integers(-1, n_items, (10, 5)))
    sw = 0.9 ** torch.arange(5).float()
    e = torch.empty(0, dtype=torch.long)
    n_checked = [0]

    def check(s, tq):
        tqt = torch.full((10,), tq)
        a = off.query(seeds, sw, tqt, e, e, nL, K=6, M=3, tau=3e4)
        b = s.query(seeds, sw, tqt, e, e, nL, K=6, M=3, tau=3e4)
        assert torch.equal(a[1], b[1]) and torch.allclose(a[2], b[2], rtol=1e-5)
        n_checked[0] += 1
    on = stream_i2i([prev, today], lof, merge_every=60, chunk=7, on_cut=check)
    assert on.merges > 3 and n_checked[0] > 50
