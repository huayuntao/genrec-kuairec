"""推广搜的“模拟上线”：用第 t+1 天的真实日志做流式回放（方案见 results/replay/PROTOCOL.md）。

线上服务每天一早加载前一天训练好的召回模型和粗排（日更），用户画像（历史点击、已看集合）也是日更的批量数据；
白天按时间顺序到达的事件流只更新实时状态（stream.py）：当天累计 / 30 分钟 / 5 分钟的点击曝光计数、
跨天 6 / 24 小时点击、首次曝光时刻、5 分钟更新一次的衰减热度、实时 i2i 共现、用户当天的曝光。
请求 = 次日协议里每个用户当天的第一次点击（与离线评测同一批查询），到达时刻 = 这次点击的时刻。

子命令：
  train    在第 t 天的次日首点查询上训练 v6 粗排（与 rerank.py 次日协议同一流程，种子 0），保存权重；
  offline  离线批量参照：rerank.py 的 DayCtx + collect 在第 t+1 天的全部查询上算各路名次和粗排名次，另存目标候选的特征；
  online   流式回放：按事件时间推进实时状态，请求按到达顺序微批处理（模型侧按批，实时特征逐个请求在各自的时刻计算）；
           --lags 同时回放几种实时特征延迟（分钟），检验特征时效性；
  compare  对齐两边的查询，输出一致性、时效性和延迟报告。

用法（genrec/ 目录下）：
  python replay.py train   --train-day 11 --train-gen inc_gen_d512_t10.pt --train-dot inc_dot_d512_t10.pt --ranker R.pt
  python replay.py offline --eval-day 12 --eval-gen inc_gen_d512_t11.pt --eval-dot inc_dot_d512_t11.pt --ranker R.pt --res off.npz
  python replay.py online  --eval-day 12 --eval-gen inc_gen_d512_t11.pt --eval-dot inc_dot_d512_t11.pt --ranker R.pt --res on.npz
  python replay.py compare --res off.npz,on.npz --report ../../results/replay/report.md
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data as D
import rerank as R
from decode import beam_search, prefix_logp
from fresh_eval import topk_chunked
from i2i import seeds_of
from multichannel_eval import load
from stream import HotScore, PairGen, StreamI2I, Window
from tail import LeafEmb, expand_topk, leaf_range, node_prior, seg_z, user_profile
from train import DEV, Feats, banned_of, log, pool_vectors, user_states
from trie import SidTrie

NAMES, UNION = R.GROUPS["v6"]
CHANNELS = ("gen", "dot", "hot", "fresh", "i2i", "gdb2", "tail", "exp2")       # v6 的候选并集 u8n
MIN = 60_000


def args_of(argv):
    """rerank.py 的全部参数和默认值 + 本脚本的参数。"""
    ap = R.parser()
    for a in ap._actions:                      # 这几个在 rerank.py 里是必填，这里按子命令可选
        if a.dest in ("protocol", "train_day", "train_gen", "train_dot", "eval_day", "eval_gen", "eval_dot", "out"):
            a.required = False
    ap.add_argument("cmd", choices=["train", "offline", "online", "compare"])
    ap.add_argument("--ranker", default="")
    ap.add_argument("--res", default="")
    ap.add_argument("--report", default="")
    ap.add_argument("--lags", default="1,5,30,60", help="实时特征的总延迟（分钟），第一个是线上默认（与离线相同的 1 分钟）")
    ap.add_argument("--limit", type=int, default=0, help="只回放前 N 个请求（测单请求延迟用）")
    ap.add_argument("--mb", type=int, default=128, help="在线微批的最大请求数")
    ap.add_argument("--score-bs", type=int, default=32, help="微批内按批算候选特征和粗排时每块的请求数（省显存）")
    ap.add_argument("--seed", type=int, default=0)
    # 上线演练（C1 流异常、C2 降级，方案见 results/replay/DRILL.md）；默认值下与正式回放完全相同
    ap.add_argument("--sample", type=int, default=1, help="演练：每 K 个请求取 1 个（--dense 窗口内全取）")
    ap.add_argument("--dense", default="", help="演练：A,B（分钟，相对当天第一条日志）窗口内的请求全取")
    ap.add_argument("--outage", default="", help="演练：A,B（分钟）实时数据管道中断，之后按 --catchup 倍速消费积压")
    ap.add_argument("--catchup", type=float, default=5.0, help="演练：恢复后消费积压的速度（相对实时的倍数）")
    ap.add_argument("--dup", type=float, default=0.0, help="演练：实时流里被重复投递、消费端没去重的事件比例")
    ap.add_argument("--drop", type=float, default=0.0, help="演练：实时流里丢失的事件比例")
    ap.add_argument("--degrade", type=int, default=0, help="演练：降级档位。0 全量；1 生成式模型不可用；2 双塔也不可用")
    ap.add_argument("--bots", default="", help="演练 C6：N,V,R = N 个刷量账号在 --bot-window 内每分钟各点 R 次，目标是 V 个冷门视频")
    ap.add_argument("--bot-window", default="490,545", help="演练 C6：刷量时段 A,B（分钟）")
    ap.add_argument("--guard", type=int, default=0, help="演练 C6 防护：用户一分钟内点击超过这个数，从此不计入实时计数和热度（0 = 不开）")
    ap.add_argument("--users", choices=["warm", "cold"], default="warm",
                    help="演练 C3：warm = 历史点击 ≥ 20 的老用户（正式评测口径）；cold = 历史点击 1～19 的短历史用户")
    a = ap.parse_args(argv)
    a.exp2_w = [float(x) for x in a.exp2_w.split(",")]
    a.protocol = "nextday"
    return a


# ------------------------------------------------------------------ train / offline：直接用 rerank.py 的离线流程
def cmd_train(a, proc, ck, items, feats):
    day = a.train_day
    ctx = R.DayCtx(proc, items, feats, day, range(a.first_day, day), ck / a.train_gen, ck / a.train_dot, a)
    ev, qpos = R.build_queries(ctx.hist, ctx.lg, "nextday", "test")
    log(f"train day{day}：查询 {len(ev.target):,}")
    tr = R.collect(ctx, ev, qpos, feats, items, a, tune_quota=set())
    del ctx
    torch.cuda.empty_cache()
    cols = [R.FEATS.index(n) for n in NAMES]
    m, mu, sd, h = R.train_scorer(tr, cols, a, a.seed, UNION)
    log(f"粗排 v6 seed {a.seed}：验证 HR@50 逐轮 {h}")
    torch.save({"state": m.state_dict(), "mean": mu.cpu(), "std": sd.cpu(), "names": NAMES, "union": UNION,
                "train_day": day, "seed": a.seed, "val_hist": h}, a.ranker)


def load_ranker(path):
    z = torch.load(path, map_location=DEV)
    assert z["names"] == NAMES and z["union"] == UNION
    m = R.Scorer(len(NAMES)).to(DEV)
    m.load_state_dict(z["state"])
    return m.eval(), z["mean"].to(DEV), z["std"].to(DEV)


def cmd_offline(a, proc, ck, items, feats):
    day = a.eval_day
    ctx = R.DayCtx(proc, items, feats, day, range(a.first_day, day), ck / a.eval_gen, ck / a.eval_dot, a)
    ev, qpos = R.build_queries(ctx.hist, ctx.lg, "nextday", "test")
    log(f"offline day{day}：查询 {len(ev.target):,}")
    t0 = time.time()
    te = R.collect(ctx, ev, qpos, feats, items, a, tune_quota=set())
    secs = time.time() - t0
    del ctx
    torch.cuda.empty_cache()
    m, mu, sd = load_ranker(a.ranker)
    cols = [R.FEATS.index(n) for n in NAMES]
    rank = R.eval_ranks(m, mu, sd, te, cols, UNION)
    lab = te["lab"][te["qidx"]]
    xt = te["X"][torch.arange(len(lab)), torch.from_numpy(lab)][:, cols].float().numpy()   # 目标候选的特征
    np.savez_compressed(a.res, users=ev.users, target=ev.target, rank=rank, x_target=xt, x_qidx=te["qidx"],
                        secs=secs, **{f"src_{k}": v for k, v in te["src_rank"].items()})
    log(f"offline HR@50 {R.hits(rank, 50).mean():.5f}，用时 {secs:.0f}s")


# ------------------------------------------------------------------ online：在线服务 + 流式回放
class Static:
    """日更的离线产物：召回模型、前缀树、物料池向量、去偏先验（只用前几天的点击）。与 rerank.DayCtx 的非实时部分相同。"""

    def __init__(self, items, feats, day, prev_clicks, gen_ckpt, dot_ckpt, a):
        self.day = day
        pool_np = items.pool(day)
        self.pool = torch.from_numpy(pool_np.astype(np.int64)).to(DEV)
        self.trie = SidTrie(items.sid, pool_np, items.n, device=DEV)
        self.leaf_of = self.trie.path[:, -1].contiguous()
        self.nL = self.trie.n_nodes[-1]
        self.rep = torch.full((self.nL,), -1, dtype=torch.long, device=DEV)
        self.rep[self.leaf_of[self.pool]] = self.pool
        lpath = self.trie.path[self.rep]
        pl = self.leaf_of[torch.from_numpy(prev_clicks.astype(np.int64)).to(DEV)]
        leaf_cnt = torch.bincount(pl[pl >= 0], minlength=self.nL).float()
        self.prior_tail = node_prior(self.trie, lpath, leaf_cnt, start=a.tail_from - 1)
        young = (day - torch.from_numpy(items.day.astype(np.int64)).to(DEV)[self.rep]) <= a.young_age
        assert a.db2_prior == "yzero"
        self.prior_db2 = node_prior(self.trie, lpath, leaf_cnt.masked_fill(young, 0.0), start=0)
        self.E = LeafEmb(feats.emb, self.rep)
        k_ = a.exp_level - 1
        self.exp_lo, self.exp_hi = leaf_range(lpath, k_, self.trie.n_nodes[k_], self.nL)
        self.lpath_k = lpath[:, k_].int()
        self.node_next = lpath[:, k_ + 1].contiguous()
        self.code_next = torch.from_numpy(items.sid[:, k_ + 1].astype(np.int64)).to(DEV)[self.rep]
        del lpath, pl, leaf_cnt, young
        self.pos = torch.full((items.n,), -1, dtype=torch.long, device=DEV)
        self.pos[self.pool] = torch.arange(len(self.pool), device=DEV)
        self.gen, self.dot = load(gen_ckpt, "gen", a), load(dot_ckpt, "dot", a)
        self.pool_vec = pool_vectors(self.dot, feats, self.pool)
        fresh_np = pool_np[items.day[pool_np] == day]
        self.fresh = torch.from_numpy(fresh_np.astype(np.int64)).to(DEV)
        self.fresh_pos = self.pos[self.fresh]
        self.fresh_leaf = self.leaf_of[self.fresh]


@torch.no_grad()
def degraded_side(st: Static, feats, ev: D.EvalSet, a):
    """演练 C2：生成式模型不可用（档位 1）时，生成式的 4 路召回为空、依赖它的特征在打分时用训练均值填补；
    档位 2 双塔也不可用：双塔召回为空，新视频只按实时热度排。画像（物料向量的加权平均）不依赖模型服务，照常算。"""
    n = len(ev.users)
    brow, bitem = banned_of(ev, 0, n)

    def neg(k):
        return torch.full((n, k), -1, dtype=torch.long, device=DEV)
    nan = torch.full((n, R.K_MAIN), float("nan"), device=DEV)
    out = {"G": neg(R.K_MAIN), "GS": nan, "P2": neg(R.K_MAIN).int(), "TC": neg(R.K_TAIL), "GD2": neg(R.K_MAIN),
           "GD2S": nan.clone(), "EX2": neg(R.K_EXP), "H": None, "L0": None}
    hist = torch.from_numpy(ev.hist.astype(np.int64)).to(DEV)
    hl = torch.from_numpy(ev.hist_len.astype(np.int64)).to(DEV)
    out["PROF"] = user_profile(feats.emb, hist, hl, a.prof_s).half()
    if a.degrade >= 2:
        out["U"] = torch.zeros((n, st.pool_vec.shape[1]), dtype=torch.half, device=DEV)
        out["DL"] = neg(R.K_MAIN)
        return out
    u = st.dot.user_vec(user_states(st.dot, feats, ev, 0, n))
    out["U"] = u.half()
    di, _ = topk_chunked(lambda l2, h2: u @ st.pool_vec[l2:h2].float().T, st.pool, R.K_MAIN, brow, bitem, n)
    out["DL"] = st.leaf_of[di.clamp(min=0)].masked_fill(di < 0, -1)
    return out


IMPUTE = {0: (), 1: ("gen_lp", "gdb2_lp", "l1_lp", "p2_rank", "g_l2", "g_l3"),
          2: ("gen_lp", "gdb2_lp", "l1_lp", "p2_rank", "g_l2", "g_l3", "dot_s")}   # 降级时用训练均值填补的特征


@torch.no_grad()
def model_side(st: Static, feats, ev: D.EvalSet, a):
    """只依赖用户历史和屏蔽集合的几路召回（按批）。与 rerank.collect 第一段相同，存储精度也相同（U、L0、PROF 存 fp16）。"""
    if a.degrade:
        return degraded_side(st, feats, ev, a)
    n = len(ev.users)
    kx = a.exp_level - 1
    brow, bitem = banned_of(ev, 0, n)
    h = user_states(st.gen, feats, ev, 0, n)
    banned = st.trie.banned_index(brow, bitem)
    c, s, tr = beam_search(st.gen, h, R.K_MAIN, st.trie, banned, trace=True, full_at=kx + 1)
    fin = torch.isfinite(s)
    out = {"H": h, "G": st.trie.lookup(c.reshape(-1, 8)).view(c.shape[:2]).masked_fill(~fin, -1),
           "GS": s.masked_fill(~fin, float("nan")),
           "P2": tr["nodes"][kx].masked_fill(~torch.isfinite(tr["keys"][kx]), -1).int()}
    c3, s3 = beam_search(st.gen, h, R.K_TAIL, st.trie, banned, prior=st.prior_tail, alpha=a.tail_alpha)
    out["TC"] = st.trie.lookup(c3.reshape(-1, 8)).view(c3.shape[:2]).masked_fill(~torch.isfinite(s3), -1)
    c4, s4 = beam_search(st.gen, h, R.K_MAIN, st.trie, banned, prior=st.prior_db2, alpha=a.db2_alpha)
    f4 = torch.isfinite(s4)
    out["GD2"] = st.trie.lookup(c4.reshape(-1, 8)).view(c4.shape[:2]).masked_fill(~f4, -1)
    out["GD2S"] = s4.masked_fill(~f4, float("nan"))
    hist = torch.from_numpy(ev.hist.astype(np.int64)).to(DEV)
    hl = torch.from_numpy(ev.hist_len.astype(np.int64)).to(DEV)
    prof = user_profile(feats.emb, hist, hl, a.prof_s)
    out["PROF"] = prof.half()
    bl0 = st.leaf_of[bitem]
    ban_key = (brow * st.nL + bl0.clamp(min=0))[bl0 >= 0]
    u = st.dot.user_vec(user_states(st.dot, feats, ev, 0, n))
    w = a.exp2_w
    assert w[1] == 0 and w[2] == 0, "在线服务只实现了第六轮默认的 exp2 权重（余弦 + 双塔分）"

    def sfn(c0, rows, leaf, j, cos, nb):
        g = c0 + rows
        sc = w[0] * seg_z(rows, cos, nb)
        dt = torch.cat([(u[g[i:i + 65536]] * st.pool_vec[st.pos[st.rep[leaf[i:i + 65536]]]].float()).sum(1)
                        for i in range(0, len(g), 65536)])
        return sc + w[3] * seg_z(rows, dt, nb)
    ex2, _, _ = expand_topk(tr["nodes"][kx], tr["keys"][kx], a.exp_p, st.exp_lo, st.exp_hi, st.E, prof,
                            ban_key, st.nL, R.K_EXP, chunk=8, score_fn=sfn)
    out["EX2"] = ex2
    del tr
    out["L0"] = F.log_softmax(st.gen.level_logits(h, torch.zeros_like(h), 0), -1).half()
    out["U"] = u.half()
    di, _ = topk_chunked(lambda l2, h2: u @ st.pool_vec[l2:h2].float().T, st.pool, R.K_MAIN, brow, bitem, n)
    out["DL"] = st.leaf_of[di.clamp(min=0)].masked_fill(di < 0, -1)
    return out


class RT:
    """一种实时特征延迟下的流式状态：计数窗口、首次曝光、衰减热度（i2i 索引和会话各种延迟共用，查询时按时间过滤）。"""

    def __init__(self, delay, ev_today, ev_x, prev_imp, nL, tt_i, tt_x, vis=None, watch=None):
        self.delay = delay
        self.watch, self.watch_log = watch, []   # 演练 C6：被刷的视频（叶子号），记录每次刷新时它们在热门榜里占几个位置
        self.vis = vis or (lambda t: t)       # 演练：管道中断时数据可见到的时刻（默认没有中断）
        lf_i, t_i, lf_c, t_c, lf_l, t_l = ev_today
        lf_x, t_x = ev_x
        H = 3_600_000
        self.w = {"imp": Window(lf_i, t_i, nL), "clk": Window(lf_c, t_c, nL), "lv": Window(lf_l, t_l, nL),
                  "imp30": Window(lf_i, t_i, nL, 30 * MIN), "clk30": Window(lf_c, t_c, nL, 30 * MIN),
                  "clk5": Window(lf_c, t_c, nL, 5 * MIN), "clk6h": Window(lf_x, t_x, nL, 6 * H),
                  "clk24h": Window(lf_x, t_x, nL, 24 * H)}
        self.first = torch.full((nL,), 2 ** 62, dtype=torch.long, device=DEV)
        pl, pt = prev_imp
        self.first.scatter_reduce_(0, pl, pt, "amin")
        self.fi_leaf, self.fi_t, self.fi_tt, self.fp = lf_i, t_i, tt_i, 0
        self.hot = HotScore(lf_x, t_x, nL, R.STEP, R.TAU, tt=tt_x)
        self.hot_b, self.hot_top = None, None

    def advance(self, qt):
        """请求到达时刻 qt：数据只看到 qt - delay 之前；热度用 (qt - 额外延迟) 所在的 5 分钟整点。"""
        tv = self.vis(qt - self.delay)
        tq = max(tv, 0)
        for w in self.w.values():
            w.advance(tq)
        k = int(np.searchsorted(self.fi_t, tq, side="left"))
        if k > self.fp:
            self.first.scatter_reduce_(0, self.fi_leaf[self.fp:k], self.fi_tt[self.fp:k], "amin")
            self.fp = k
        b = ((tv + R.DELAY) // R.STEP) * R.STEP                          # 没有中断时即 (qt - (delay - DELAY)) 的 5 分钟整点
        self.hot.advance(b)
        if b != self.hot_b:
            self.hot_b = b
            self.hot_top = self.hot.S.topk(R.K_MAIN + R.EXTRA)[1]
            if self.watch is not None:
                top = self.hot_top[:R.K_MAIN]
                self.watch_log.append((int(b), int(torch.isin(top, self.watch).sum()), int(torch.isin(top[:50], self.watch).sum())))
        return tq


RT_NAMES = ("hot_in", "hot_rank", "fresh_in", "fresh_rank", "i2i_in", "i2i_rank", "i2i_s", "clk_cum", "clk_30m", "clk_5m",
            "imp_cum", "imp_30m", "ctr", "lv_rate", "clk_6h", "clk_24h", "first_seen", "tod")   # 随实时数据（延迟）变化的 18 个特征
ST_NAMES = tuple(n for n in NAMES if n not in RT_NAMES)                                          # 其余 25 个只依赖用户和候选
STATIC_CH = ("gen", "dot", "gdb2", "tail", "exp2")                                               # 模型侧（按批）的 5 路
FRESH_CHUNK = 200_000                                                                            # 与 topk_chunked 的默认分块相同


def fresh_base(st, ub, sub=50_000):
    """一块用户对新视频池的双塔分（与离线 collect 的公式相同），按 FRESH_CHUNK 分块返回。
    向量每次只取 sub 行转 fp32，临时显存约 0.15 GB（一次取 20 万行要 0.6 GB，全天回放时显存会顶到上限）。"""
    out = []
    for l2 in range(0, len(st.fresh), FRESH_CHUNK):
        h2 = min(l2 + FRESH_CHUNK, len(st.fresh))
        out.append(torch.cat([ub @ st.pool_vec[st.fresh_pos[s0: min(s0 + sub, h2)]].float().T
                              for s0 in range(l2, h2, sub)], 1) / 0.05)
    return out


@torch.no_grad()
def realtime_part(st, rts, tvis, i2i: StreamI2I, ms, i, qt, ev, a, fbase):
    """第 i 个请求在到达时刻要做的事（各种延迟一起）：实时召回（热门、新视频、i2i）、候选并集、读实时状态得到 18 个实时特征。
    只依赖用户和候选的 25 个特征留给 score_block 按批算。fbase：这个用户对新视频池的双塔分（按 FRESH_CHUNK 分块，
    只依赖用户，由调用方按块预先算好）。返回 dict（都在 GPU 上）。"""
    D = len(rts)
    brow, bitem = banned_of(ev, i, i + 1)
    bl = st.leaf_of[bitem]
    blk = bl[bl >= 0]
    # 实时热门：与离线 collect 相同的写法（热度前 K+EXTRA 里去掉看过的，按热度顺序取前 K）
    hos = []
    for rt in rts:
        top = rt.hot_top
        keep = ~torch.isin(top, blk)
        first = (keep.float() * (len(top) - torch.arange(len(top), device=DEV))).topk(R.K_MAIN).indices.sort().values
        hos.append(torch.where(keep[first], top[first], torch.full_like(first, -1)))
    # 新视频：双塔分 + 各种延迟各自的实时热度项，各种延迟合成一次 top-K（每种延迟一行，屏蔽相同）
    fi, _ = topk_chunked(lambda l2, h2: fbase[l2 // FRESH_CHUNK] + a.fresh_w * torch.stack(
                             [torch.log1p(rt.hot.S[st.fresh_leaf[l2:h2]]) for rt in rts]),
                         st.fresh, R.K_FRESH, torch.arange(D, device=DEV).repeat_interleave(len(bitem)), bitem.repeat(D), D,
                         chunk=FRESH_CHUNK)
    frs = list(st.leaf_of[fi.clamp(min=0)].masked_fill(fi < 0, -1))
    # i2i：各种延迟合成一次查询（每种延迟一行，同样的种子，查询时刻不同）
    hist = torch.from_numpy(ev.hist[i: i + 1].astype(np.int64)).to(DEV)
    hl = torch.from_numpy(ev.hist_len[i: i + 1].astype(np.int64)).to(DEV)
    sw = a.i2i_decay ** torch.arange(a.i2i_s, device=DEV).float()
    seeds = seeds_of(hist, hl, a.i2i_s).expand(D, -1)
    i2, uk, us = i2i.query(seeds, sw, torch.tensor(tvis, device=DEV), torch.arange(D, device=DEV).repeat_interleave(len(blk)),
                           blk.repeat(D), st.nL, R.K_I2I, a.i2i_m, a.i2i_tau * R.HOUR)
    # 候选并集（各种延迟的并集；每种延迟自己的候选用 mem 标出）
    stat = [ms[k][i] for k in ("G", "DL", "GD2", "TC", "EX2")]
    allc = torch.cat(stat + hos + frs + list(i2)).unsqueeze(0)
    cand = allc[R.first_keep(allc)]
    in_stat = torch.isin(cand, torch.cat(stat))
    mem = torch.stack([in_stat | torch.isin(cand, hos[d]) | torch.isin(cand, frs[d]) | torch.isin(cand, i2[d]) for d in range(D)])
    # 18 个实时特征 [D,C,18]
    c1 = cand.unsqueeze(0)
    tq_now = max(qt - R.DELAY, 0)                                        # 当前时刻（与离线相同减 1 分钟），只用于算时间差
    isc = R.score_of(uk, us, torch.arange(D, device=DEV).unsqueeze(1).expand(D, len(cand)), cand.expand(D, -1), st.nL)
    rtf = []
    for d, rt in enumerate(rts):
        hin, hr_ = R.mem_rank(c1, hos[d].unsqueeze(0))
        fin_, fr_ = R.mem_rank(c1, frs[d].unsqueeze(0))
        iin, ir = R.mem_rank(c1, i2[d].unsqueeze(0))
        w = rt.w
        clk, imp, lvc = w["clk"].c[cand], w["imp"].c[cand], w["lv"].c[cand]
        fs = rt.first[cand]
        first_seen = torch.where(fs < tvis[d], (tq_now - fs).float() / R.HOUR, torch.full_like(fs, 48).float()).clamp(max=48)
        f = {"hot_in": hin[0].float(), "hot_rank": torch.log1p(hr_[0].float()),
             "fresh_in": fin_[0].float(), "fresh_rank": torch.log1p(fr_[0].float()),
             "i2i_in": iin[0].float(), "i2i_rank": torch.log1p(ir[0].float()), "i2i_s": torch.log1p(isc[d]),
             "clk_cum": torch.log1p(clk), "clk_30m": torch.log1p(w["clk30"].c[cand]), "clk_5m": torch.log1p(w["clk5"].c[cand]),
             "imp_cum": torch.log1p(imp), "imp_30m": torch.log1p(w["imp30"].c[cand]),
             "ctr": torch.log((clk + 1) / (imp + 10)), "lv_rate": (lvc + 1) / (clk + 2),
             "clk_6h": torch.log1p(w["clk6h"].c[cand]), "clk_24h": torch.log1p(w["clk24h"].c[cand]),
             "first_seen": first_seen, "tod": torch.full_like(first_seen, tq_now / R.HOUR)}
        rtf.append(torch.stack([f[n] for n in RT_NAMES], -1))
    return {"i": i, "cand": cand, "mem": mem, "rtf": torch.stack(rtf), "hot0": hos[0], "fresh0": frs[0], "i2i0": i2[0]}


@torch.no_grad()
def score_block(st, ms, recs, tgt, ev, a, items_sid, items_day, ranker):
    """一小批请求：25 个与延迟无关的特征按批算一次，拼上各种延迟的实时特征，粗排打分。
    特征逐个候选独立计算，与 rerank.collect 的公式相同；按 fp16 取值（粗排就是在 fp16 特征上训练的）。
    返回每种延迟的目标名次（不在该延迟的候选里为 -1）、延迟 0 的目标特征、各路名次、推出的前 50。"""
    m, mu, sd = ranker
    b, D = len(recs), recs[0]["mem"].shape[0]
    C = max(len(r["cand"]) for r in recs)
    cand = torch.full((b, C), -1, dtype=torch.long, device=DEV)
    mem = torch.zeros((D, b, C), dtype=torch.bool, device=DEV)
    rtf = torch.zeros((D, b, C, len(RT_NAMES)), device=DEV)
    for k, r in enumerate(recs):
        n = len(r["cand"])
        cand[k, :n], mem[:, k, :n], rtf[:, k, :n] = r["cand"], r["mem"], r["rtf"]
    rows = torch.tensor([r["i"] for r in recs], device=DEV)
    rn = rows.cpu().numpy()
    cl = cand.clamp(min=0)
    lists = {"gen": ms["G"][rows], "dot": ms["DL"][rows], "gdb2": ms["GD2"][rows], "tail": ms["TC"][rows],
             "exp2": ms["EX2"][rows]}
    f = {}

    def lp_of(inn, rk, sc):
        mn = torch.nan_to_num(sc, nan=float("inf")).min(1, keepdim=True).values
        v = torch.where(inn, sc.gather(1, rk.clamp(max=R.K_MAIN - 1)), mn - 2.0)
        return torch.nan_to_num(v, nan=-60.0, posinf=-60.0, neginf=-60.0)
    for name in STATIC_CH:
        inn, rk = R.mem_rank(cand, lists[name])
        f[f"{name}_in"], f[f"{name}_rank"] = inn.float(), torch.log1p(rk.float())
        if name == "gen":
            f["gen_lp"] = lp_of(inn, rk, ms["GS"][rows])
        if name == "gdb2":
            f["gdb2_lp"] = lp_of(inn, rk, ms["GD2S"][rows])
    rep = st.rep[cl]
    rp = st.pos[rep.clamp(min=0)].clamp(min=0)
    u = ms["U"][rows].float()
    f["dot_s"] = (u.unsqueeze(1) * st.pool_vec[rp].float()).sum(-1)
    hist = torch.from_numpy(ev.hist[rn].astype(np.int64)).to(DEV)
    hv = hist >= 0
    hl = torch.from_numpy(ev.hist_len[rn].astype(np.int64)).to(DEV)
    c1, c2 = items_sid[rep.clamp(min=0), 0], items_sid[rep.clamp(min=0), 1]
    f["l1_lp"] = ms["L0"][rows].float().gather(1, c1) if ms["L0"] is not None else None
    h1, h2 = items_sid[hist.clamp(min=0), 0], items_sid[hist.clamp(min=0), 1]
    m1 = (c1.unsqueeze(2) == h1.unsqueeze(1)) & hv.unsqueeze(1)
    m12 = m1 & (c2.unsqueeze(2) == h2.unsqueeze(1))
    pos_ = torch.arange(hist.shape[1], device=DEV)
    last_m = (pos_.unsqueeze(0) == (hl - 1).unsqueeze(1)).unsqueeze(1)
    last5 = ((pos_.unsqueeze(0) >= (hl - 5).unsqueeze(1)) & hv).unsqueeze(1)
    hlf = hl.float().unsqueeze(1)
    f["hist_l1"], f["hist_l12"] = m1.sum(2) / hlf, m12.sum(2) / hlf
    f["last_l1"], f["last5_l1"] = (m1 & last_m).any(2).float(), (m1 & last5).sum(2) / 5.0
    f["yday_clk"] = torch.log1p(st.yday[cl])
    age = (st.day - items_day[rep.clamp(min=0)]).float()
    f["age"], f["is_fresh"] = age, (age == 0).float()
    f["cos_s"] = (st.E[cl].float() * ms["PROF"][rows].float().unsqueeze(1)).sum(-1)
    _, p2r = R.mem_rank(st.lpath_k[cl].long().masked_fill(cand < 0, -2), ms["P2"][rows].long())
    f["p2_rank"] = torch.log1p(p2r.float())
    if ms["H"] is not None:
        gl = prefix_logp(st.gen, ms["H"][rows], items_sid[rep.clamp(min=0), :3], 3, lp0=ms["L0"][rows])
        gl = gl.masked_fill((cand < 0).unsqueeze(-1), -60.0).clamp(min=-60.0)
        f["g_l2"], f["g_l3"] = gl[..., 1], gl[..., 2]
    for nm in IMPUTE[a.degrade]:                                         # 演练 C2：缺失特征用训练均值（标准化后为 0）
        f[nm] = torch.full((b, C), float(mu.reshape(-1)[NAMES.index(nm)]), device=DEV)
    # 目标位置
    tg = torch.tensor(tgt, device=DEV)
    eq = (cand == tg.unsqueeze(1)) & (tg >= 0).unsqueeze(1)
    has = eq.any(1)
    ti = eq.float().argmax(1)
    ar = torch.arange(b, device=DEV)
    out = {"rank": np.full((D, b), -1, np.int64)}
    for d in range(D):
        X = torch.stack([f[n] if n in f else rtf[d, ..., RT_NAMES.index(n)] for n in NAMES], -1).half()
        s = m((X.float() - mu) / sd).masked_fill(~mem[d], float("-inf"))
        ok = has & mem[d][ar, ti]
        r = ((s > s[ar, ti].unsqueeze(1)) & mem[d]).sum(1)
        out["rank"][d] = torch.where(ok, r, torch.full_like(r, -1)).cpu().numpy()
        if d == 0:
            out["x_target"] = torch.where(ok.unsqueeze(1), X[ar, ti].float(), torch.full_like(X[ar, ti].float(), float("nan"))).cpu().numpy()
            k = min(50, C)
            ts, tk = s.topk(k, dim=1)
            valid = torch.isfinite(ts)
            top = torch.where(valid, cand.gather(1, tk), torch.full_like(tk, -1))
            out["top50"] = top.int().cpu().numpy()
            fr = X[..., NAMES.index("is_fresh")].float().gather(1, tk)
            out["new50"] = ((fr * valid).sum(1) / valid.sum(1).clamp(min=1)).cpu().numpy()
    # 各路名次（延迟 0）
    rtl = {"hot": torch.stack([r["hot0"] for r in recs]), "fresh": torch.stack([r["fresh0"] for r in recs]),
           "i2i": torch.stack([r["i2i0"] for r in recs])}
    out["src"] = {}
    for c in CHANNELS:
        L_ = lists[c] if c in lists else rtl[c]
        e = (L_ == tg.unsqueeze(1)) & (tg >= 0).unsqueeze(1)
        out["src"][c] = torch.where(e.any(1), e.float().argmax(1), torch.full_like(tg, -1)).cpu().numpy()
    return out


def guard_flags(user, t, clk, k):
    """按用户限频（流式可实现）：某用户在同一个自然分钟里第 k+1 次点击的时刻起被标记。返回每个用户被标记的时刻（没被标记是 int64 最大值）。"""
    flag = np.full(int(user.max()) + 1, np.iinfo(np.int64).max, dtype=np.int64)
    cu, ct = user[clk], t[clk]
    if len(cu) == 0:
        return flag
    key = cu.astype(np.int64) * (1 << 32) + ct // MIN
    o = np.lexsort((ct, key))
    ks, ts = key[o], ct[o]
    start = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
    rank = np.arange(len(ks)) - np.repeat(start, np.diff(np.r_[start, len(ks)]))
    over = rank >= k                                                     # 这一分钟里第 k+1 次及以后
    np.minimum.at(flag, cu[o][over], ts[over])
    return flag


def cmd_online(a, proc, ck, items, feats):
    day = a.eval_day
    t_load = time.time()
    hist = D.History()
    prev_clicks = []
    last = None
    for d in range(a.first_day, day):
        last = D.load_day(proc, d, items)
        hist.add_day(last, items.day)
        prev_clicks.append(last.item[last.click == 1])
    st = Static(items, feats, day, np.concatenate(prev_clicks), ck / a.eval_gen, ck / a.eval_dot, a)
    del prev_clicks
    lg = D.load_day(proc, day, items)
    tm = np.load(proc / f"seq_day{day}.npz")["time"].astype(np.int64)
    t0 = int(tm.min())
    ptime = np.load(proc / f"seq_day{day - 1}.npz")["time"].astype(np.int64) - t0
    lof = st.leaf_of.cpu().numpy()
    # 事件流：按时间排序，同一时刻按日志行序（与离线“首点之前的行”一致）
    order = np.argsort(tm, kind="stable")
    rel = tm[order] - t0
    e_item, e_clk, e_lv = lg.item[order].astype(np.int64), lg.click[order] == 1, lg.long_view[order] == 1
    e_user = np.repeat(np.arange(len(lg.users)), np.diff(lg.ptr))[order]
    e_leaf = lof[e_item]
    porder = np.argsort(ptime, kind="stable")
    p_rel, p_item = ptime[porder], last.item[porder].astype(np.int64)
    p_clk = last.click[porder] == 1
    p_user = np.repeat(np.arange(len(last.users)), np.diff(last.ptr))[porder]
    p_leaf = lof[p_item]

    def g(x):
        return torch.from_numpy(x.astype(np.int64)).to(DEV)
    # 演练 C1：实时管道看到的当天事件流（丢失、重复投递）。请求、目标、客户端会话仍按真实日志
    sidx = np.arange(len(rel))
    frng = np.random.default_rng(a.seed + 20261217)
    if a.drop:
        sidx = sidx[frng.random(len(sidx)) >= a.drop]
    if a.dup:
        sidx = np.sort(np.concatenate([sidx, sidx[frng.random(len(sidx)) < a.dup]]), kind="stable")
    s_leaf, s_rel, s_clk, s_lv = e_leaf[sidx], rel[sidx], e_clk[sidx], e_lv[sidx]
    s_user, s_bot = e_user[sidx], np.zeros(len(sidx), dtype=bool)
    watch = None
    if a.bots:                                                           # 演练 C6：刷量账号集中点击少数冷门视频（只进实时计数和热度）
        nb, nv, per_min = (int(x) for x in a.bots.split(","))
        A, B = (int(float(x) * MIN) for x in a.bot_window.split(","))
        brng = np.random.default_rng(a.seed + 6)
        cnt = np.bincount(e_item[e_clk], minlength=items.n)
        clicked = np.nonzero((cnt > 0) & (lof >= 0))[0]
        lo, hi = np.percentile(cnt[clicked], [10, 50])
        bot_items = brng.choice(clicked[(cnt[clicked] >= lo) & (cnt[clicked] <= hi)], nv, replace=False)
        n_ev = nb * per_min * ((B - A) // MIN)
        b_rel = np.sort(brng.integers(A, B, n_ev))
        b_user = len(lg.users) + brng.integers(0, nb, n_ev)
        o = np.argsort(np.concatenate([s_rel, b_rel]), kind="stable")   # 同一时刻真实事件在前
        s_leaf = np.concatenate([s_leaf, lof[bot_items[brng.integers(0, nv, n_ev)]]])[o]
        s_rel = np.concatenate([s_rel, b_rel])[o]
        s_clk = np.concatenate([s_clk, np.ones(n_ev, dtype=bool)])[o]
        s_lv = np.concatenate([s_lv, np.zeros(n_ev, dtype=bool)])[o]
        s_user = np.concatenate([s_user, b_user])[o]
        s_bot = np.concatenate([s_bot, np.ones(n_ev, dtype=bool)])[o]
        watch = g(np.unique(lof[bot_items]))
    real_keep = np.ones(len(sidx), dtype=bool)                           # 真实事件里没被防护挡掉的（i2i 只吃真实点击）
    if a.guard:                                                          # 防护：用户一分钟内点击超过 guard 次，从这一刻起不再计入
        flag_t = guard_flags(s_user, s_rel, s_clk, a.guard)
        keep = s_rel < flag_t[s_user]
        real_keep = keep[~s_bot]
        guard_stat = {"flagged_users_real": int(np.sum(flag_t[:len(lg.users)] < np.iinfo(np.int64).max)),
                      "flagged_users_bot": int(np.sum(flag_t[len(lg.users):] < np.iinfo(np.int64).max)),
                      "dropped_real_events": int((~real_keep).sum()), "dropped_bot_events": int((~keep[s_bot]).sum())}
        s_leaf, s_rel, s_clk, s_lv = s_leaf[keep], s_rel[keep], s_clk[keep], s_lv[keep]
    else:
        guard_stat = None
    ok = s_leaf >= 0
    ev_today = (g(s_leaf[ok]), s_rel[ok], g(s_leaf[ok & s_clk]), s_rel[ok & s_clk],
                g(s_leaf[ok & s_clk & s_lv]), s_rel[ok & s_clk & s_lv])
    xl = np.concatenate([p_leaf[(p_leaf >= 0) & p_clk], s_leaf[ok & s_clk]])
    xt = np.concatenate([p_rel[(p_leaf >= 0) & p_clk], s_rel[ok & s_clk]])
    o2 = np.argsort(xt, kind="stable")
    ev_x = (g(xl[o2]), xt[o2])
    prev_imp = (g(p_leaf[p_leaf >= 0]), g(p_rel[p_leaf >= 0]))
    yl = p_leaf[(p_leaf >= 0) & p_clk]
    st.yday = torch.bincount(g(yl), minlength=st.nL).float()
    delays = [int(x) * MIN for x in a.lags.split(",")]
    assert delays[0] == R.DELAY
    tt_i, tt_x = torch.from_numpy(ev_today[1]).to(DEV), torch.from_numpy(ev_x[1]).to(DEV)   # 各种延迟共用
    vis = None
    if a.outage:                                                         # 演练 C1：管道在 [T0, T1) 中断，之后按 catchup 倍速消费积压
        T0, T1 = (int(float(x) * MIN) for x in a.outage.split(","))

        def vis(t):
            return t if t < T0 else (T0 if t < T1 else int(min(t, T0 + a.catchup * (t - T1))))
    rts = [RT(dl, ev_today, ev_x, prev_imp, st.nL, tt_i, tt_x, vis, watch) for dl in delays]
    vis_ = vis or (lambda t: t)
    del prev_imp                                                         # 只用来初始化首次曝光；全天回放时显存很紧（i2i 索引会涨到约 5,900 万条）
    torch.cuda.empty_cache()
    # 实时 i2i：前一天的共现在服务启动时灌入主索引，当天的随点击流到达
    # 每次点击在当天“按用户排列的点击序列”里的序号（给同一时刻的共现定先后，见 stream.PairGen）
    p_crank = (np.cumsum(last.click == 1) - 1)[porder]
    e_crank = (np.cumsum(lg.click == 1) - 1)[order]
    i2i = StreamI2I(DEV)
    pg_prev = PairGen(len(last.users), a.i2i_w, day_tag=0)
    pc = np.nonzero(p_clk)[0]
    # 前一天的日志和当天在时间上重叠约 1.2 小时：零点（当天第一条日志）之前的点击在服务启动时灌入，之后的随事件流到达
    n_early = int(np.searchsorted(p_rel[pc], 0, side="left"))
    bounds = np.searchsorted(p_rel[pc[:n_early]], np.arange(p_rel.min(), 0, 30 * MIN), side="left").tolist() + [n_early]
    for c0, c1 in zip(bounds[:-1], bounds[1:]):                          # 按时间切块（每 30 分钟），同一时刻不拆开
        sel = pc[c0:c1]
        i2i.append(*pg_prev.push(p_user[sel], p_item[sel], p_rel[sel], lof, p_crank[sel]))
    i2i.merge()
    pc_late, pp = pc[n_early:], 0
    rel_late = p_rel[pc_late]
    pg = PairGen(len(lg.users), a.i2i_w, day_tag=1)
    clk_pos = np.nonzero(e_clk)[0]                                       # 当天点击在事件流里的位置（按时间）
    s_clk_pos = sidx[e_clk[sidx] & real_keep]                           # 实时管道看到的真实点击（演练时含丢失、重复，防护挡掉的除外）
    rel_clk = rel[s_clk_pos]
    cp = 0
    # 请求：次日协议的查询（用户当天第一次点击）。与 rerank.build_queries 同一规则，但从事件流里找
    first_pos = np.full(len(lg.users), -1, dtype=np.int64)
    cu_all = e_user[clk_pos]
    fu, fi_ = np.unique(cu_all, return_index=True)
    first_pos[fu] = clk_pos[fi_]
    reqs = []
    for ui, u in enumerate(lg.users.tolist()):
        nh = len(hist.clicks[u][-50:]) if u in hist.clicks else 0
        if first_pos[ui] < 0 or (nh < 20 if a.users == "warm" else not 1 <= nh < 20):
            continue
        reqs.append((int(first_pos[ui]), ui))
    reqs.sort()
    if a.sample > 1 or a.dense:                                          # 演练：抽样请求（各场景同一批），窗口内全取
        A, B = (float(x) * MIN for x in a.dense.split(",")) if a.dense else (0.0, -1.0)
        reqs = [r for k, r in enumerate(reqs) if k % a.sample == 0 or A <= rel[r[0]] < B]
    if a.limit:
        reqs = reqs[: a.limit]
    log(f"online day{day}：物料 {items.n:,}，事件 {len(rel):,}，请求 {len(reqs):,}，启动加载 {time.time() - t_load:.0f}s，"
        f"i2i 前一天共现 {i2i.n:,}，GPU 已用 {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB")
    ranker = load_ranker(a.ranker)
    items_sid = torch.from_numpy(items.sid[:, :3].astype(np.int64)).to(DEV)   # 特征只用到前 3 层的码
    items_day = torch.from_numpy(items.day.astype(np.int64)).to(DEV)
    pending = np.zeros(len(lg.users), dtype=bool)
    pending[[ui for _, ui in reqs]] = True
    sess = {}
    sp = 0
    n = len(reqs)
    out = {"users": np.zeros(n, np.int32), "target": np.zeros(n, np.int32), "qt": np.zeros(n, np.int64),
           "x_target": np.full((n, len(NAMES)), np.nan, np.float32), "hist_len": np.zeros(n, np.int16)}
    for k in range(len(delays)):
        out[f"rank_d{k}"] = np.full(n, -1, np.int64)
    for c in CHANNELS:
        out[f"src_{c}"] = np.full(n, -1, np.int64)
    out["top50"] = np.full((n, 50), -1, np.int32)
    out["new50"] = np.full(n, np.nan, np.float32)                       # 推出去的前 50 里当天发布的视频占比
    tim = {"session": 0.0, "model": 0.0, "realtime": 0.0, "ingest": 0.0, "score": 0.0}
    batch_secs, batch_sizes = [], []
    t_run = time.time()
    for b0 in range(0, n, a.mb):
        tb = time.time()
        batch = reqs[b0: b0 + a.mb]
        # 会话：把事件流推进到这批最后一个请求，记下还没发请求的用户当天的曝光（不延迟，客户端知道自己看过什么）
        t1 = time.time()
        p_end = batch[-1][0]
        if p_end > sp:
            us_, it_, ps_ = e_user[sp:p_end], e_item[sp:p_end], np.arange(sp, p_end)
            mk = pending[us_]
            if mk.any():
                us_, it_, ps_ = us_[mk], it_[mk], ps_[mk]
                o = np.argsort(us_, kind="stable")
                uu, st_, cn = np.unique(us_[o], return_index=True, return_counts=True)
                for uu_, s_, c_ in zip(uu.tolist(), st_.tolist(), cn.tolist()):
                    sess.setdefault(uu_, []).append((ps_[o][s_:s_ + c_], it_[o][s_:s_ + c_]))
            sp = p_end
        rows = []
        for p, ui in batch:
            u = int(lg.users[ui])
            parts = sess.pop(ui, [])
            today = np.concatenate([it for _, it in parts])[np.concatenate([ps for ps, _ in parts]) < p] \
                if parts else np.empty(0, np.int64)
            pending[ui] = False
            h, lv = hist.clicks[u][-50:], hist.lv[u][-50:]
            rows.append((u, h, lv, int(e_item[p]), np.union1d(hist.seen[u], today)))
        ev = D.pack_eval(rows, 50)
        tim["session"] += time.time() - t1
        t1 = time.time()
        ms = model_side(st, feats, ev, a)
        torch.cuda.synchronize()
        tim["model"] += time.time() - t1
        recs, tgts = [], []
        for j, (p, ui) in enumerate(batch):
            q = b0 + j
            qt = int(rel[p])
            if j % a.score_bs == 0:                                      # 新视频的双塔分只依赖用户：每块请求一起算
                t1 = time.time()
                fblk = fresh_base(st, ms["U"][j: j + a.score_bs].float())
                tim["model"] += time.time() - t1
            fbase = [x[j % a.score_bs: j % a.score_bs + 1] for x in fblk]
            t1 = time.time()
            # 当天点击流推进到 qt - 1 分钟：生成 i2i 共现（各种延迟共用一个索引，查询时按时间过滤）
            tv = vis_(qt - R.DELAY)
            pe = int(np.searchsorted(rel_late, tv, side="left"))
            ce = int(np.searchsorted(rel_clk, tv, side="left"))
            if pe > pp or ce > cp:                                       # 同一批写入：前一天晚到的 + 当天的
                sp_, sc_ = pc_late[pp:pe], s_clk_pos[cp:ce]
                k1, l1, w1, o1 = pg_prev.push(p_user[sp_], p_item[sp_], p_rel[sp_], lof, p_crank[sp_])
                k2, l2, w2, o2 = pg.push(e_user[sc_], e_item[sc_], rel[sc_], lof, e_crank[sc_])
                i2i.append(np.concatenate([k1, k2]), np.concatenate([l1, l2]), np.concatenate([w1, w2]),
                           np.concatenate([o1, o2]))
                pp, cp = pe, ce
            tim["ingest"] += time.time() - t1
            # 请求到达：推进各种延迟的实时状态，做实时召回、读实时特征（GPU 上排队执行，不等结果）
            t1 = time.time()
            tvis = [rt.advance(qt) for rt in rts]
            recs.append(realtime_part(st, rts, tvis, i2i, ms, j, qt, ev, a, fbase))
            tgts.append(int(lof[e_item[p]]))
            tim["realtime"] += time.time() - t1
            out["users"][q], out["target"][q], out["qt"][q] = lg.users[ui], e_item[p], qt
            out["hist_len"][q] = len(hist.clicks[int(lg.users[ui])][-50:])
        t1 = time.time()
        torch.cuda.synchronize()                                         # 等排队的实时部分算完，计入实时阶段
        tim["realtime"] += time.time() - t1
        # 与延迟无关的候选特征按块一起算，再按各种延迟打分
        t1 = time.time()
        for c0 in range(0, len(recs), a.score_bs):
            blk = recs[c0: c0 + a.score_bs]
            o = score_block(st, ms, blk, tgts[c0: c0 + a.score_bs], ev, a, items_sid, items_day, ranker)
            q0, q1 = b0 + c0, b0 + c0 + len(blk)
            for k in range(len(delays)):
                out[f"rank_d{k}"][q0:q1] = o["rank"][k]
            out["x_target"][q0:q1] = o["x_target"]
            out["top50"][q0:q1, : o["top50"].shape[1]] = o["top50"]
            out["new50"][q0:q1] = o["new50"]
            for c in CHANNELS:
                out[f"src_{c}"][q0:q1] = o["src"][c]
        tim["score"] += time.time() - t1
        del recs
        batch_secs.append(time.time() - tb)
        batch_sizes.append(len(batch))
        if (b0 // a.mb) % 50 == 0:
            done = b0 + len(batch)
            log(f"  {done:,}/{n:,} 请求，事件时间 {rel[p_end] / 3.6e6:.1f} h，已用 {time.time() - t_run:.0f}s，"
                f"HR@50 {np.mean((out['rank_d0'][:done] >= 0) & (out['rank_d0'][:done] < 50)):.4f}，"
                f"i2i {i2i.n:,} 条（合并 {i2i.merges} 次），GPU 峰值 {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")
    meta = {"delays_min": [d // MIN for d in delays], "n": n, "mb": a.mb, "stage_secs": tim,
            "drill": {k: getattr(a, k) for k in ("sample", "dense", "outage", "catchup", "dup", "drop", "degrade", "users",
                                                 "bots", "bot_window", "guard")},
            "guard": guard_stat, "hot_watch": rts[0].watch_log if a.bots else None,
            "wall_secs": time.time() - t_run, "i2i_pairs": i2i.n, "i2i_merges": i2i.merges,
            "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
    np.savez_compressed(a.res, batch_secs=np.array(batch_secs), batch_sizes=np.array(batch_sizes),
                        meta=json.dumps(meta), bot_leaf=watch.cpu().numpy() if watch is not None else np.zeros(0, np.int64), **out)
    log(f"online 完成：{json.dumps(meta, ensure_ascii=False)}")


# ------------------------------------------------------------------ compare：报告
def cmd_compare(a):
    from online_eval import paired_boot
    off_p, on_p = a.res.split(",")[:2]
    off, on = np.load(off_p), np.load(on_p, allow_pickle=False)
    meta = json.loads(str(on["meta"]))
    io = {int(u): i for i, u in enumerate(off["users"])}
    idx = np.array([io[int(u)] for u in on["users"]])
    assert (off["target"][idx] == on["target"]).all(), "两边的目标不一致"
    ro, rn = off["rank"][idx], on["rank_d0"]
    hit = R.hits
    L = ["# 推广搜模拟上线：真实日志流式回放", "",
         f"第 {a.eval_day} 天全部 {len(rn):,} 个请求（次日协议的查询：用户当天第一次点击）。方案见 [PROTOCOL.md](PROTOCOL.md)。", "",
         "## 1. 离在线一致性（同一个粗排模型，离线批量 vs 在线流式）", "",
         "| 指标 | 离线批量 | 在线流式 | 差（在线 − 离线），95% CI |", "|---|---|---|---|"]
    for k in (10, 50, 200):
        bt = paired_boot(hit(ro, k), hit(rn, k))
        L.append(f"| HR@{k} | {hit(ro, k).mean():.5f} | {hit(rn, k).mean():.5f} | {bt['rel']:+.2%} {bt['rel_ci']} |")
    same = float((ro == rn).mean())
    L += ["", f"- 推出去的前 50 里当天发布的视频占比（在线）：{np.nanmean(on['new50']):.2%}"]
    L += ["", f"- 目标名次完全相同的请求：{same:.2%}；目标是否进入前 50 一致：{float((hit(ro, 50) == hit(rn, 50)).mean()):.2%}", "",
          "| 召回通道 | 目标名次相同的请求 | 离线命中（在列表里） | 在线命中 |", "|---|---|---|---|"]
    for c in CHANNELS:
        so, sn = off[f"src_{c}"][idx], on[f"src_{c}"]
        L.append(f"| {c} | {float((so == sn).mean()):.2%} | {float((so >= 0).mean()):.4f} | {float((sn >= 0).mean()):.4f} |")
    # 目标候选的特征逐个比较（两边目标都在并集里的请求）
    xo = np.full((len(off["users"]), len(NAMES)), np.nan, np.float32)
    xo[off["x_qidx"]] = off["x_target"]
    xo = xo[idx]
    xn = on["x_target"]
    both = ~np.isnan(xo).any(1) & ~np.isnan(xn).any(1)
    L += ["", f"目标候选的 {len(NAMES)} 个特征（两边都召回到目标的 {int(both.sum()):,} 个请求；离线特征按 fp16 保存）：", "",
          "| 特征 | 差 > 1e-2 的请求占比 | 最大绝对差 |", "|---|---|---|"]
    d = np.abs(xo[both] - xn[both])
    tol = 1e-2 + 1e-3 * np.abs(xo[both])
    for j, nm in enumerate(NAMES):
        frac = float((d[:, j] > tol[:, j]).mean()) if both.any() else float("nan")
        L.append(f"| {nm} | {frac:.2%} | {float(d[:, j].max()) if both.any() else float('nan'):.4g} |")
    # 时效性
    L += ["", "## 2. 实时特征时效性（同一次回放，只改实时数据的延迟）", "",
          "| 实时数据延迟 | HR@10 | HR@50 | HR@200 | HR@50 相对 1 分钟，95% CI |", "|---|---|---|---|---|"]
    for k_, dm in enumerate(meta["delays_min"]):
        r = on[f"rank_d{k_}"]
        bt = paired_boot(hit(rn, 50), hit(r, 50))
        L.append(f"| {dm} 分钟 | {hit(r, 10).mean():.5f} | {hit(r, 50).mean():.5f} | {hit(r, 200).mean():.5f} | "
                 + ("—" if k_ == 0 else f"{bt['rel']:+.2%} {bt['rel_ci']}") + " |")
    # 延迟与吞吐
    bs, bsz = on["batch_secs"], on["batch_sizes"]
    per = bs / bsz
    qt = on["qt"]
    per_min = np.bincount((qt // MIN).astype(np.int64))
    sec = meta["stage_secs"]
    L += ["", "## 3. 延迟与吞吐（单张 TITAN Xp + CPU，回放时实时特征同时算了 "
          f"{len(meta['delays_min'])} 种延迟）", "",
          f"- 微批最多 {meta['mb']} 个请求：共 {len(bs)} 批，每批耗时中位数 {np.median(bs):.2f}s、p99 {np.percentile(bs, 99):.2f}s；"
          f"折合每个请求 {np.median(per) * 1000:.0f} ms（中位数）",
          f"- 各阶段合计：模型侧召回 {sec['model']:.0f}s，实时召回 + 实时特征 {sec['realtime']:.0f}s、候选特征 + 粗排 {sec.get('score', 0):.0f}s"
          f"（{len(meta['delays_min'])} 种延迟），i2i 流式写入 {sec['ingest']:.0f}s，会话 {sec['session']:.0f}s；总计 {meta['wall_secs']:.0f}s",
          f"- 日志里的请求到达率：平均 {len(qt) / ((qt.max() - qt.min()) / 1000):.2f} 个/秒，最忙的一分钟 {per_min.max()} 个"
          f"（{per_min.max() / 60:.2f} 个/秒）",
          f"- 回放处理速度：{len(qt) / meta['wall_secs']:.1f} 个/秒，是最忙一分钟到达率的 "
          f"{len(qt) / meta['wall_secs'] / (per_min.max() / 60):.1f} 倍",
          f"- i2i 当天流式写入共现 {meta['i2i_pairs']:,} 条（含前一天），增量区并入主索引 {meta['i2i_merges']} 次；GPU 峰值 {meta['gpu_peak_gib']:.1f} GiB"]
    if len(a.res.split(",")) > 2:                                         # 单请求延迟（微批 = 1）
        one = np.load(a.res.split(",")[2])
        m1 = json.loads(str(one["meta"]))
        b1 = one["batch_secs"]
        L.append(f"- 单个请求不合批（{m1['n']:,} 个请求，实时特征只算 1 种延迟）：p50 {np.median(b1) * 1000:.0f} ms，"
                 f"p99 {np.percentile(b1, 99) * 1000:.0f} ms")
    text = "\n".join(L) + "\n"
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(text, encoding="utf-8")
    print(text)


def main():
    a = args_of(sys.argv[1:])
    torch.set_num_threads(6)
    if a.cmd == "compare":
        return cmd_compare(a)
    proc, ck = Path(a.proc), Path(a.ckpt_dir)
    items = D.load_items(proc)
    feats = Feats(items)
    {"train": cmd_train, "offline": cmd_offline, "online": cmd_online}[a.cmd](a, proc, ck, items, feats)


if __name__ == "__main__":
    main()
