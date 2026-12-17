"""多路召回融合 + 轻量粗排（由 bad case 分析驱动的优化）。

bad case 分析（badcase.py，results/badcase/）的结论：
  1) 生成式未命中里 98%～99% 是“模型打分排不进前 50”，beam 剪枝造成的不到 0.3%：加宽 beam 没用；
  2) 命中几乎都集中在实时点击多的物料上，模型本身没有实时信号；
  3) 生成式和双塔互补：两路各取 200 的并集覆盖目标的比例（官方协议 0.129）是生成式 HR@50 的 3 倍，
     但其中一半排在 50 名以后。
所以在召回后面加一层粗排：生成式（约束 beam 200）、双塔 top 200、实时热门 top 200、新视频 top 100 取并集，
用一个小 MLP 结合模型分、用户兴趣簇匹配和物料实时统计重排。所有统计只用查询时刻之前的数据（实时统计晚 1 分钟）。

第四轮（同样由 bad case 驱动，见 README 6.6）：
  4) 当天点击 ≤100 的长尾占查询的一半以上，四路并集只覆盖 0.8%：加第五路实时 i2i 召回（i2i.py）；
  5) 发布 1 天的视频粗排后反而不如双塔单路：热度特征都从零点算起，看不到“昨晚到现在”的热度和物料真正上线了多久。
     加跨天的 6 / 24 小时点击窗口、首次曝光距今的小时数和查询时刻；实时热门的流式计数也不再在零点清零。
  每次运行同时训练几组粗排（GROUPS），在同一批查询上做消融：v3 = 第三轮的特征和四路候选，v4 = 全部改动。

第五轮（README 6.7；取值在官方协议第 8 天的验证集上选，见 tail_probe.py）：
  6) 生成式在长尾上几乎是 0：长尾目标的前缀在 beam 的第 2 层还有 20%，到第 3 层（在小簇里挑具体视频）只剩 3%。
     主召回改成去热度偏置的约束解码（每层按 log p − α·log π(节点) 剪枝，π 是查询日之前的点击频率）；
     再加两路长尾召回：从第 3 层开始强去偏的生成式长尾通道；第 2 层前缀展开（beam 前 200 个前缀下的全部视频，
     按与用户最近点击的多模态向量相似度取前 200）。粗排加这三路的名次、内容相似度、候选的第 2 层前缀在 beam 里的名次。
  v5 = 第五轮全部改动（去偏主召回替换原生成式）；v5_db 只换去偏主召回；v5_tail 只加两路长尾召回。

第六轮（README 6.8；取值在官方协议第 8 天的验证集上选，见 r6_probe.py）：
  7) 第五轮去偏的副作用：先验只用查询日之前的点击，昨天刚发布、刚火起来的视频被当成热门压分（发布 1 天的目标
     单路 −44%）。新视频（发布 ≤ young-age 天）的点击不计入先验：它们的热度还在增长期，不该被当成头部压分：gdb2 通道；
     验证集上比过“新视频记成老视频的平均点击数（中性）”和第五轮的先验：按和原生成式合并后的 HR@200 选 α=0.5，
     整体覆盖比第五轮的先验低 0.2 个点，发布 1 天的目标高 2.2 个点；
  8) 前缀展开通道在簇里的排序从只看内容余弦，改成余弦 + 双塔分（各自按查询标准化）：exp2 通道。验证集上还比过
     生成式第 3 层累计 log p 和第 3 层节点热度惩罚，前者偏向热门、对长尾没有帮助；
  9) 粗排给并集里的每个候选算生成式前 2、3 层的累计 log p（之前只有生成式 beam 里的 200 个有模型分）；
 10) 原生成式不再被去偏主召回替换，两路都留在并集里。
  v6 = 第六轮全部改动；v6_oldch 用第五轮的两路通道；v6_nogen 不保留原生成式；v6_nogall 不加所有候选的生成式分；
  v5_gall = v5 只加所有候选的生成式分。

协议：
  official：第 t 天每个用户最后一次点击做测试（与官方 TIGER 同一测试集）；粗排用官方验证集（倒数第二次点击）训练。
  nextday：在 train-day 的次日首点查询上训练粗排（召回模型只用 train-day 之前的数据训练），
           在 eval-day 上评测（召回模型换成增量训练到 eval-day 前一天的版本），粗排训练和评测隔了一天。

用法（官方协议，第 8 天）：
  python rerank.py --protocol official --train-day 8 --train-gen off_gen_d512.pt --train-dot off_dot_d512.pt \
      --eval-day 8 --eval-gen off_gen_d512.pt --eval-dot off_dot_d512.pt --out ../../results/rerank/off_d8
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data as D
from decode import beam_search, prefix_logp
from fresh_eval import topk_chunked
from i2i import I2I, OFF, score_of, seeds_of
from multichannel_eval import load, merge_hit
from online_eval import GRID_A, GRID_B, ban_of_sel, paired_boot
from train import DEV, Feats, banned_of, log, pool_vectors, user_states
from tail import LeafEmb, expand_topk, leaf_range, node_prior, seg_z, user_profile
from trie import SidTrie

K_MAIN, K_FRESH, K_I2I, K_TAIL, K_EXP, EXTRA = 200, 100, 200, 200, 200, 3000
STEP, TAU, DELAY = 5 * 60_000, 30 * 60_000, 60_000
HOUR = 3_600_000
SHIFT = 2 ** 32
# 第三轮的 25 个特征
FEATS3 = ["gen_in", "gen_rank", "gen_lp", "dot_in", "dot_rank", "dot_s", "hot_in", "hot_rank", "fresh_in", "fresh_rank",
          "l1_lp", "hist_l1", "hist_l12", "last_l1", "last5_l1",
          "clk_cum", "clk_30m", "clk_5m", "imp_cum", "imp_30m", "ctr", "lv_rate", "yday_clk", "age", "is_fresh"]
# 第四轮新增：i2i 通道的名次和分数；跨天时间特征
I2I_FEATS = ["i2i_in", "i2i_rank", "i2i_s"]
TIME_FEATS = ["clk_6h", "clk_24h", "first_seen", "tod"]
FEATS4 = FEATS3 + I2I_FEATS + TIME_FEATS
# 第五轮新增：去偏主召回的名次和分数；两路长尾召回的名次、与用户最近点击的内容相似度、候选的第 2 层前缀在 beam 里的名次
GDB_FEATS = ["gdb_in", "gdb_rank", "gdb_lp"]
TAIL_FEATS = ["tail_in", "tail_rank", "exp_in", "exp_rank", "cos_s", "p2_rank"]
# 第六轮新增：所有候选的生成式前 2、3 层累计 log p；新视频中性先验的去偏主召回；新排序的前缀展开
GALL_FEATS = ["g_l2", "g_l3"]
GDB2_FEATS = ["gdb2_in", "gdb2_rank", "gdb2_lp"]
EXP2_FEATS = ["exp2_in", "exp2_rank"]
FEATS = FEATS4 + GDB_FEATS + TAIL_FEATS + GALL_FEATS + GDB2_FEATS + EXP2_FEATS
# 曝光次数部分反映了线上系统自己的投放选择（曝光偏差），单独看去掉它们的效果
EXPO = ("imp_cum", "imp_30m", "ctr")


def _db(fs, to="gdb"):
    """生成式主召回的三个特征换成去偏解码的。"""
    return [{"gen_in": f"{to}_in", "gen_rank": f"{to}_rank", "gen_lp": f"{to}_lp"}.get(f, f) for f in fs]


def _ex2(fs):
    """前缀展开通道的特征换成新排序的。"""
    return [{"exp_in": "exp2_in", "exp_rank": "exp2_rank"}.get(f, f) for f in fs]


# 每个候选来自哪几路（位掩码）；每个并集由哪几路组成
BIT = {"gen": 1, "dot": 2, "hot": 4, "fresh": 8, "i2i": 16, "gdb": 32, "tail": 64, "exp": 128, "gdb2": 256, "exp2": 512}
UNIONS = {"u4": ("gen", "dot", "hot", "fresh"),                                   # 第三轮
          "u5": ("gen", "dot", "hot", "fresh", "i2i"),                            # 第四轮
          "u5db": ("gdb", "dot", "hot", "fresh", "i2i"),                          # 生成式换成去偏解码
          "u5t": ("gen", "dot", "hot", "fresh", "i2i", "tail", "exp"),            # 加两路长尾召回
          "u7": ("gdb", "dot", "hot", "fresh", "i2i", "tail", "exp"),             # 第五轮全部
          "u8": ("gen", "gdb", "dot", "hot", "fresh", "i2i", "tail", "exp"),      # 第五轮 + 保留原生成式
          "u7n": ("gdb2", "dot", "hot", "fresh", "i2i", "tail", "exp2"),          # 第六轮的两路新通道、不保留原生成式
          "u8n": ("gen", "gdb2", "dot", "hot", "fresh", "i2i", "tail", "exp2")}   # 第六轮全部


def ubits(u):
    return sum(BIT[c] for c in UNIONS[u])


V5 = _db(FEATS4) + TAIL_FEATS
V6 = FEATS4 + GDB2_FEATS + _ex2(TAIL_FEATS) + GALL_FEATS
# 每组：(特征, 候选集合)。第三～五轮的消融已经在各自的结果里，这一轮只留 v4、v5 作锚点
GROUPS = {
    "v4": (FEATS4, "u5"),
    "v5": (V5, "u7"),
    "v5_gall": (V5 + GALL_FEATS, "u7"),
    "v6_oldch": (FEATS4 + GDB_FEATS + TAIL_FEATS + GALL_FEATS, "u8"),
    "v6_nogen": (_db(FEATS4, "gdb2") + _ex2(TAIL_FEATS) + GALL_FEATS, "u7n"),
    "v6_nogall": (FEATS4 + GDB2_FEATS + _ex2(TAIL_FEATS), "u8n"),
    "v6": (V6, "u8n"),
    "v6_noexpo": ([f for f in V6 if f not in EXPO], "u8n"),
    "v6_big": (V6, "u8n"),
}
RRF_W = [0.0, 0.5, 1.0, 2.0]


def build_queries(hist: D.History, lg: D.DayLog, protocol: str, split: str, H=50, min_len=20):
    """返回 EvalSet 与每个查询的目标事件在当天日志里的下标（用来取查询时刻）。
    official/test 与 data.official_round 的测试集逐条一致；nextday 与 data.nextday_eval 一致。"""
    rows, qpos = [], []
    empty_i, empty_l = np.empty(0, np.int32), np.empty(0, np.int8)
    for ui, u in enumerate(lg.users.tolist()):
        s = lg.user_slice(ui)
        cp = np.nonzero(lg.click[s] == 1)[0]
        if len(cp) == 0:
            continue
        if protocol == "nextday":
            if u not in hist.clicks:
                continue
            h, lv = hist.clicks[u][-H:], hist.lv[u][-H:]
            if len(h) < min_len:
                continue
            k = cp[0]
            rows.append((u, h, lv, int(lg.item[s][k]), np.union1d(hist.seen[u], lg.item[s][:k])))
            qpos.append(s.start + k)
        else:
            kk = len(cp) - 1 if split == "test" else len(cp) - 2
            if kk < 0:
                continue
            prev = hist.clicks.get(u, empty_i)[-H:]
            prev_lv = hist.lv.get(u, empty_l)[-H:]
            full = np.concatenate([prev, lg.item[s][cp]])
            full_lv = np.concatenate([prev_lv, lg.long_view[s][cp]])
            tau = len(prev) + kk
            h0 = max(0, tau - H)
            if tau - h0 < min_len:
                continue
            ban = np.union1d(hist.seen.get(u, empty_i), lg.item[s][: cp[kk]])
            rows.append((u, full[h0:tau], full_lv[h0:tau], int(full[tau]), ban))
            qpos.append(s.start + cp[kk])
    return D.pack_eval(rows, H), np.array(qpos, dtype=np.int64)


def subset(ev: D.EvalSet, qpos: np.ndarray, n: int, seed: int):
    if n <= 0 or n >= len(ev.users):
        return ev, qpos
    sel = np.sort(np.random.default_rng(seed).choice(len(ev.users), n, replace=False))
    return ev.subset(n, seed), qpos[sel]


class DayCtx:
    """某一天的召回模型、前缀树、物料池向量和实时统计索引。"""

    def __init__(self, proc, items, feats, day, hist_days, gen_ckpt, dot_ckpt, a):
        self.day = day
        self.hist = D.History()
        last = None
        prev_clk = []
        for d in hist_days:
            last = D.load_day(proc, d, items)
            self.hist.add_day(last, items.day)
            prev_clk.append(last.item[last.click == 1])
        self.lg = D.load_day(proc, day, items)
        self.time = np.load(proc / f"seq_day{day}.npz")["time"].astype(np.int64)
        self.t0 = int(self.time.min())
        pool_np = items.pool(day)
        self.pool = torch.from_numpy(pool_np.astype(np.int64)).to(DEV)
        self.trie = SidTrie(items.sid, pool_np, items.n, device=DEV)
        self.leaf_of = self.trie.path[:, -1].contiguous()            # dense idx -> 叶子（同 SID 视为同一个），不在池里 -1
        self.nL = self.trie.n_nodes[-1]
        self.rep = torch.full((self.nL,), -1, dtype=torch.long, device=DEV)
        self.rep[self.leaf_of[self.pool]] = self.pool                  # 叶子 -> 一个代表物料
        # 第五轮：去偏解码的先验（只用查询日之前的点击）、叶子的路径和多模态向量、展开层每个前缀下的叶子区间
        self.lpath = self.trie.path[self.rep]
        pc = np.concatenate(prev_clk) if prev_clk else np.empty(0, np.int64)
        pl = self.leaf_of[torch.from_numpy(pc.astype(np.int64)).to(DEV)]
        leaf_cnt = torch.bincount(pl[pl >= 0], minlength=self.nL).float()
        self.prior_db = node_prior(self.trie, self.lpath, leaf_cnt, start=0)
        self.prior_tail = node_prior(self.trie, self.lpath, leaf_cnt, start=a.tail_from - 1)
        # 第六轮：新视频（发布 ≤ young-age 天，查询日之前没有完整的点击历史）的点击数换成老视频的平均值
        young = (day - torch.from_numpy(items.day.astype(np.int64)).to(DEV)[self.rep]) <= a.young_age
        cnt2 = torch.where(young, leaf_cnt[~young].mean(), leaf_cnt) if a.db2_prior == "yneut" else \
            (leaf_cnt.masked_fill(young, 0.0) if a.db2_prior == "yzero" else leaf_cnt)
        self.prior_db2 = node_prior(self.trie, self.lpath, cnt2, start=0)
        self.E = LeafEmb(feats.emb, self.rep)
        k_ = a.exp_level - 1
        self.exp_lo, self.exp_hi = leaf_range(self.lpath, k_, self.trie.n_nodes[k_], self.nL)
        self.lpath_k = self.lpath[:, k_].int()                         # 只留展开层的前缀（给 p2_rank 特征）
        self.node_next = self.lpath[:, k_ + 1].contiguous()             # 叶子在展开层下一层的节点和码（exp2 打分用）
        self.code_next = torch.from_numpy(items.sid[:, k_ + 1].astype(np.int64)).to(DEV)[self.rep]
        del pc, pl, leaf_cnt, prev_clk, self.lpath, young, cnt2
        self.pos = torch.full((items.n,), -1, dtype=torch.long, device=DEV)
        self.pos[self.pool] = torch.arange(len(self.pool), device=DEV)
        self.gen, self.dot = load(gen_ckpt, "gen", a), load(dot_ckpt, "dot", a)
        self.pool_vec = pool_vectors(self.dot, feats, self.pool)
        fresh_np = pool_np[items.day[pool_np] == day]
        self.fresh = torch.from_numpy(fresh_np.astype(np.int64)).to(DEV)
        self.fresh_pos = self.pos[self.fresh]
        self.fresh_leaf = self.leaf_of[self.fresh]
        # 当天事件索引：键 = 叶子 * 2^32 + 相对时间
        it = torch.from_numpy(self.lg.item.astype(np.int64)).to(DEV)
        lf = self.leaf_of[it]
        t = torch.from_numpy(self.time - self.t0).to(DEV)
        ok = lf >= 0
        clk = torch.from_numpy(self.lg.click).to(DEV) == 1
        lvm = torch.from_numpy(self.lg.long_view).to(DEV) == 1
        key = lf * SHIFT + t
        self.k_imp = key[ok].sort().values
        self.k_clk = key[ok & clk].sort().values
        self.k_lv = key[ok & clk & lvm].sort().values
        m = ok & clk
        if last is not None:
            yl = self.leaf_of[torch.from_numpy(last.item[last.click == 1].astype(np.int64)).to(DEV)]
            self.yday = torch.bincount(yl[yl >= 0], minlength=self.nL).float()
            del yl
            prev_time = np.load(proc / f"seq_day{hist_days[-1]}.npz")["time"].astype(np.int64)
            plf = self.leaf_of[torch.from_numpy(last.item.astype(np.int64)).to(DEV)]
            pt = torch.from_numpy(prev_time - self.t0).to(DEV)                    # 前一天的相对时间为负
            pclk = torch.from_numpy(last.click).to(DEV) == 1
            pok = plf >= 0
        else:
            self.yday = torch.zeros(self.nL, device=DEV)
            plf = pt = torch.empty(0, dtype=torch.long, device=DEV)
            pclk = pok = torch.empty(0, dtype=torch.bool, device=DEV)
        # 实时热门的流式计数：第三轮每天从 0 开始；第四轮把前一天的点击也放进流里，零点不清零
        if a.hot_carry:
            ct, cl = torch.cat([pt[pok & pclk], t[m]]), torch.cat([plf[pok & pclk], lf[m]])
        else:
            ct, cl = t[m], lf[m]
        o = torch.argsort(ct, stable=True)
        self.clk_t, self.clk_leaf = ct[o], cl[o]
        self.clk_t_np = self.clk_t.cpu().numpy()
        # 跨天点击索引（前一天 + 当天）：6 / 24 小时窗口计数；首次曝光时刻：物料实际上线了多久
        self.k_clk_x = (torch.cat([plf[pok & pclk], lf[m]]) * SHIFT + torch.cat([pt[pok & pclk], t[m]]) + OFF).sort().values
        il, itm = torch.cat([plf[pok], lf[ok]]), torch.cat([pt[pok], t[ok]])
        self.first = torch.full((self.nL,), 2 ** 62, dtype=torch.long, device=DEV).scatter_reduce(0, il, itm, "amin")
        # 实时 i2i：前一天 + 当天的点击序列
        days = ([(last, prev_time)] if last is not None else []) + [(self.lg, self.time)]
        del plf, pt, pclk, pok, it, lf, t, clk, lvm, key, ok, m, ct, cl, il, itm, o
        torch.cuda.empty_cache()
        self.i2i = I2I(days, self.leaf_of, self.t0, W=a.i2i_w)
        log(f"  i2i 共现 {self.i2i.n:,} 条，GPU 已用 {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB")
        del last

    def count(self, keys, leaf, lo, hi):
        base = leaf.clamp(min=0) * SHIFT
        c = torch.searchsorted(keys, base + hi) - torch.searchsorted(keys, base + lo)
        return c.masked_fill(leaf < 0, 0).float()


def mem_rank(cand, lst):
    """cand [b,C]、lst [b,K] -> (cand 是否在 lst 里, 在 lst 里的名次，不在为 K)。"""
    eq = (cand.unsqueeze(2) == lst.unsqueeze(1)) & (lst >= 0).unsqueeze(1)
    inn = eq.any(2)
    r = torch.where(inn, eq.float().argmax(2), torch.full_like(cand, lst.shape[1]))
    return inn, r


def first_keep(cand):
    """每行去重（保留第一次出现）。"""
    srt, order = cand.sort(dim=1, stable=True)
    fs = torch.ones_like(srt, dtype=torch.bool)
    fs[:, 1:] = srt[:, 1:] != srt[:, :-1]
    first = torch.zeros_like(fs)
    first.scatter_(1, order, fs)
    return first & (cand >= 0)


@torch.no_grad()
def collect(ctx: DayCtx, ev: D.EvalSet, qpos, feats, items, a, tune_quota=None):
    """召回四路候选，构造粗排特征。返回只含“目标在并集里”的列表的特征，以及所有查询的各路命中名次、配额合并的命中。"""
    Q = len(ev.target)
    t_start = time.time()
    qt = torch.from_numpy(ctx.time[qpos] - ctx.t0).to(DEV)
    tgt = ctx.leaf_of[torch.from_numpy(ev.target.astype(np.int64)).to(DEV)]
    # 各路结果按批写进预先分配的整块张量（先存列表再拼接，拼接时显存要两倍，后几天的大物料池会超出 12 GB）
    buf = {}

    def put(name, lo, x, cpu=False):
        # cpu=True：第五轮新增的几路结果放内存，构造特征时再按批搬上 GPU（第 11、12 天的物料池大，显存不够）；
        # 叶子 id 在内存里存 int32（不到 2^31），搬上 GPU 时再转回 int64
        if name not in buf:
            buf[name] = torch.empty((Q,) + tuple(x.shape[1:]), dtype=x.dtype, device="cpu" if cpu else x.device)
        buf[name][lo: lo + len(x)] = x.cpu() if cpu else x

    kx = a.exp_level - 1
    for lo in range(0, Q, a.bs):
        hi = min(lo + a.bs, Q)
        brow, bitem = banned_of(ev, lo, hi)
        h = user_states(ctx.gen, feats, ev, lo, hi)
        banned = ctx.trie.banned_index(brow, bitem)
        c, s, tr = beam_search(ctx.gen, h, K_MAIN, ctx.trie, banned, trace=True, full_at=kx + 1)
        fin = torch.isfinite(s)
        put("H", lo, h, cpu=True)                                                 # 第六轮：给所有候选算生成式分
        put("G", lo, ctx.trie.lookup(c.reshape(-1, 8)).view(c.shape[:2]).masked_fill(~fin, -1))
        put("GS", lo, s.masked_fill(~fin, float("nan")))
        # 第五轮：去偏主召回、长尾通道、前缀展开（同一个用户状态和屏蔽）
        put("P2", lo, tr["nodes"][kx].masked_fill(~torch.isfinite(tr["keys"][kx]), -1).int(), cpu=True)
        c2, s2 = beam_search(ctx.gen, h, K_MAIN, ctx.trie, banned, prior=ctx.prior_db, alpha=a.db_alpha)
        f2 = torch.isfinite(s2)
        put("GD", lo, ctx.trie.lookup(c2.reshape(-1, 8)).view(c2.shape[:2]).masked_fill(~f2, -1).int(), cpu=True)
        put("GDS", lo, s2.masked_fill(~f2, float("nan")), cpu=True)
        c3, s3 = beam_search(ctx.gen, h, K_TAIL, ctx.trie, banned, prior=ctx.prior_tail, alpha=a.tail_alpha)
        put("TC", lo, ctx.trie.lookup(c3.reshape(-1, 8)).view(c3.shape[:2]).masked_fill(~torch.isfinite(s3), -1).int(), cpu=True)
        c4, s4 = beam_search(ctx.gen, h, K_MAIN, ctx.trie, banned, prior=ctx.prior_db2, alpha=a.db2_alpha)
        f4 = torch.isfinite(s4)
        put("GD2", lo, ctx.trie.lookup(c4.reshape(-1, 8)).view(c4.shape[:2]).masked_fill(~f4, -1).int(), cpu=True)
        put("GD2S", lo, s4.masked_fill(~f4, float("nan")), cpu=True)
        prof = user_profile(feats.emb, torch.from_numpy(ev.hist[lo:hi].astype(np.int64)).to(DEV),
                            torch.from_numpy(ev.hist_len[lo:hi].astype(np.int64)).to(DEV), a.prof_s)
        put("PROF", lo, prof.half(), cpu=True)
        bl0 = ctx.leaf_of[bitem]
        ban_key = (brow * ctx.nL + bl0.clamp(min=0))[bl0 >= 0]
        ex, _, _ = expand_topk(tr["nodes"][kx], tr["keys"][kx], a.exp_p, ctx.exp_lo, ctx.exp_hi, ctx.E, prof,
                               ban_key, ctx.nL, K_EXP, chunk=8)
        put("EX", lo, ex.int(), cpu=True)
        put("L0", lo, F.log_softmax(ctx.gen.level_logits(h, torch.zeros_like(h), 0), -1).half())
        u = ctx.dot.user_vec(user_states(ctx.dot, feats, ev, lo, hi))
        # 第六轮：前缀展开的新排序（各项按查询标准化后加权：余弦、第 3 层累计 log p、第 3 层节点热度（减）、双塔分）
        full = tr["full"]

        def sfn(c0, rows, leaf, j, cos, nb):
            g, w = c0 + rows, a.exp2_w
            sc = w[0] * seg_z(rows, cos, nb)
            if w[1]:
                sc = sc + w[1] * seg_z(rows, full[g, j, ctx.code_next[leaf]], nb)
            if w[2]:
                sc = sc - w[2] * seg_z(rows, ctx.prior_db[kx + 1][ctx.node_next[leaf]], nb)
            if w[3]:
                dt = torch.cat([(u[g[i:i + 65536]] * ctx.pool_vec[ctx.pos[ctx.rep[leaf[i:i + 65536]]]].float()).sum(1)
                                for i in range(0, len(g), 65536)])
                sc = sc + w[3] * seg_z(rows, dt, nb)
            return sc
        ex2, _, _ = expand_topk(tr["nodes"][kx], tr["keys"][kx], a.exp_p, ctx.exp_lo, ctx.exp_hi, ctx.E, prof,
                                ban_key, ctx.nL, K_EXP, chunk=8, score_fn=sfn)
        put("EX2", lo, ex2.int(), cpu=True)
        del full, tr
        put("U", lo, u.half())
        di, _ = topk_chunked(lambda l2, h2: u @ ctx.pool_vec[l2:h2].float().T, ctx.pool, K_MAIN, brow, bitem, hi - lo)
        put("DL", lo, ctx.leaf_of[di.clamp(min=0)].masked_fill(di < 0, -1))
    G, GS, DL, U, L0 = buf["G"], buf["GS"], buf["DL"], buf["U"], buf["L0"]
    GD, GDS, TC, EX, P2, PROF = buf["GD"], buf["GDS"], buf["TC"], buf["EX"], buf["P2"], buf["PROF"]
    H, GD2, GD2S, EX2 = buf["H"], buf["GD2"], buf["GD2S"], buf["EX2"]
    del buf
    log(f"  主召回（生成式 + 双塔 + 两种去偏生成式 + 长尾通道 + 两种前缀展开）{Q:,} 条（{time.time() - t_start:.0f}s）")

    # 实时热门 + 新视频通道：按查询时刻排序，流式维护 5 分钟粒度、30 分钟衰减的热度
    t1 = time.time()
    bound = (qt.cpu().numpy() // STEP) * STEP
    order = np.argsort(bound, kind="stable")
    HOT = torch.full((Q, K_MAIN), -1, dtype=torch.long, device=DEV)
    FR = torch.full((Q, K_FRESH), -1, dtype=torch.long, device=DEV)
    S = torch.zeros(ctx.nL, device=DEV)
    j, prev = 0, None
    ub, starts = np.unique(bound[order], return_index=True)
    ends = np.append(starts[1:], Q)
    for b, s0, e0 in zip(ub.tolist(), starts.tolist(), ends.tolist()):
        k = int(np.searchsorted(ctx.clk_t_np, b, side="left"))
        if prev is not None:
            S.mul_(math.exp(-(b - prev) / TAU))
        if k > j:
            S.index_add_(0, ctx.clk_leaf[j:k], torch.exp(-(b - ctx.clk_t[j:k]).float() / TAU))
        j, prev = k, b
        top_s, top_l = S.topk(K_MAIN + EXTRA)
        srt, sidx = top_l.sort()
        for c0 in range(s0, e0, a.bs):
            sel = order[c0: min(c0 + a.bs, e0)]
            N = len(sel)
            st = torch.from_numpy(sel).to(DEV)
            brow, bitem = ban_of_sel(ev, sel)
            bl = ctx.leaf_of[bitem]
            okb = bl >= 0
            p = torch.searchsorted(srt, bl[okb]).clamp(max=len(srt) - 1)
            hit = srt[p] == bl[okb]
            isb = torch.zeros(N, len(top_l), dtype=torch.bool, device=DEV)
            isb[brow[okb][hit], sidx[p[hit]]] = True
            keep = ~isb
            first = (keep.float() * (len(top_l) - torch.arange(len(top_l), device=DEV))).topk(K_MAIN, dim=1).indices
            first = first.sort(dim=1).values
            HOT[st] = torch.where(keep.gather(1, first), top_l[first], torch.full_like(first, -1))
            u = U[st].float()
            fi, _ = topk_chunked(lambda l2, h2: (u @ ctx.pool_vec[ctx.fresh_pos[l2:h2]].float().T) / 0.05
                                 + a.fresh_w * torch.log1p(S[ctx.fresh_leaf[l2:h2]]).unsqueeze(0),
                                 ctx.fresh, K_FRESH, brow, bitem, N)
            FR[st] = ctx.leaf_of[fi.clamp(min=0)].masked_fill(fi < 0, -1)
    log(f"  实时热门 + 新视频通道（{time.time() - t1:.0f}s）")

    # 各路命中名次（所有查询）
    def rank_in(lst):
        out = []
        for i in range(0, Q, 16384):                                              # lst 可能在内存里：分块搬上 GPU
            l_, t_ = lst[i: i + 16384].to(DEV).long(), tgt[i: i + 16384]
            eq = (l_ == t_.unsqueeze(1)) & (t_ >= 0).unsqueeze(1)
            out.append(torch.where(eq.any(1), eq.float().argmax(1), torch.full_like(t_, -1)).cpu().numpy())
        return np.concatenate(out)
    src_rank = {"gen": rank_in(G), "dot": rank_in(DL), "hot": rank_in(HOT), "fresh": rank_in(FR),
                "gdb": rank_in(GD), "tail": rank_in(TC), "exp": rank_in(EX), "gdb2": rank_in(GD2), "exp2": rank_in(EX2)}

    # 配额合并（之前的方案）：优先级 新视频 → 热门 → 主召回，网格上的所有组合
    quota_hits = {}
    for main, ML in (("gen", G), ("dot", DL)):
        for K in (50, 200):
            for af in GRID_A:
                for bf in GRID_B:
                    na, nb = int(round(K * af)), int(round(K * bf))
                    if tune_quota is not None and f"{main}|K{K}|hot{af}|fresh{bf}" not in tune_quota:
                        continue
                    hts = []
                    for lo in range(0, Q, 4096):
                        h_, _ = merge_hit([FR[lo:lo + 4096], HOT[lo:lo + 4096], ML[lo:lo + 4096]], [nb, na, K], K,
                                          tgt[lo:lo + 4096])
                        hts.append(h_)
                    quota_hits[f"{main}|K{K}|hot{af}|fresh{bf}"] = torch.cat(hts).cpu().numpy()

    # 并集与特征（第五路 i2i 在这里召回：它的打分表要给并集里每个候选查分）
    t2 = time.time()
    sid = torch.from_numpy(items.sid.astype(np.int64)).to(DEV)
    iday = torch.from_numpy(items.day.astype(np.int64)).to(DEV)
    I2 = torch.full((Q, K_I2I), -1, dtype=torch.long, device=DEV)
    sw = a.i2i_decay ** torch.arange(a.i2i_s, device=DEV).float()
    # 有目标的列表直接写进按“所有查询”预先分配的整块张量：只有写到的部分才占物理内存（Linux 按页分配），
    # 不用先存列表再拼接（拼接时释放的小块内存不一定还给系统，峰值接近两倍，第六轮在 15 GB 的容器上会顶到上限）
    XB, MB, BB, labs, qidx = None, None, None, np.full(Q, -1, dtype=np.int64), []
    keep_n, nh = 0, 0
    # 特征逐个查询独立计算，批大小不影响结果；第五轮每个查询约 1,500 个候选，批小一些省显存
    for lo in range(0, Q, a.feat_bs):
        hi = min(lo + a.feat_bs, Q)
        b = hi - lo
        hist = torch.from_numpy(ev.hist[lo:hi].astype(np.int64)).to(DEV)
        hv = hist >= 0
        hl = torch.from_numpy(ev.hist_len[lo:hi].astype(np.int64)).to(DEV)
        tq = (qt[lo:hi] - DELAY).clamp(min=0).unsqueeze(1)
        brow, bitem = banned_of(ev, lo, hi)
        bl = ctx.leaf_of[bitem]
        okb = bl >= 0
        i2, uk, us = ctx.i2i.query(seeds_of(hist, hl, a.i2i_s), sw, tq.squeeze(1), brow[okb], bl[okb], ctx.nL, K_I2I,
                                   a.i2i_m, a.i2i_tau * HOUR)
        I2[lo:hi] = i2
        g, dl, ho, fr = G[lo:hi], DL[lo:hi], HOT[lo:hi], FR[lo:hi]
        gd, tc, ex = GD[lo:hi].to(DEV).long(), TC[lo:hi].to(DEV).long(), EX[lo:hi].to(DEV).long()
        gd2, ex2 = GD2[lo:hi].to(DEV).long(), EX2[lo:hi].to(DEV).long()
        cand = torch.cat([g, dl, ho, fr, i2, gd, tc, ex, gd2, ex2], 1)            # [b,C]，新的几路依次放在后面
        keep = first_keep(cand)
        cl = cand.clamp(min=0)
        gin, gr = mem_rank(cand, g)
        din, dr = mem_rank(cand, dl)
        hin, hr_ = mem_rank(cand, ho)
        fin_, fr_ = mem_rank(cand, fr)
        iin, ir = mem_rank(cand, i2)
        gdin, gdr = mem_rank(cand, gd)
        tin, tr_ = mem_rank(cand, tc)
        ein, er = mem_rank(cand, ex)
        gd2in, gd2r = mem_rank(cand, gd2)
        e2in, e2r = mem_rank(cand, ex2)
        isc = score_of(uk, us, torch.arange(b, device=DEV).unsqueeze(1).expand_as(cand), cand, ctx.nL)
        bits = (gin * BIT["gen"] + din * BIT["dot"] + hin * BIT["hot"] + fin_ * BIT["fresh"] + iin * BIT["i2i"]
                + gdin * BIT["gdb"] + tin * BIT["tail"] + ein * BIT["exp"]
                + gd2in.long() * BIT["gdb2"] + e2in.long() * BIT["exp2"]).to(torch.int16)
        gs = GS[lo:hi]
        gmin = torch.nan_to_num(gs, nan=float("inf")).min(1, keepdim=True).values
        glp = torch.where(gin, gs.gather(1, gr.clamp(max=K_MAIN - 1)), gmin - 2.0)
        glp = torch.nan_to_num(glp, nan=-60.0, posinf=-60.0, neginf=-60.0)
        gds = GDS[lo:hi].to(DEV)
        gdmin = torch.nan_to_num(gds, nan=float("inf")).min(1, keepdim=True).values
        gdlp = torch.where(gdin, gds.gather(1, gdr.clamp(max=K_MAIN - 1)), gdmin - 2.0)
        gdlp = torch.nan_to_num(gdlp, nan=-60.0, posinf=-60.0, neginf=-60.0)
        gd2s = GD2S[lo:hi].to(DEV)
        gd2min = torch.nan_to_num(gd2s, nan=float("inf")).min(1, keepdim=True).values
        gd2lp = torch.where(gd2in, gd2s.gather(1, gd2r.clamp(max=K_MAIN - 1)), gd2min - 2.0)
        gd2lp = torch.nan_to_num(gd2lp, nan=-60.0, posinf=-60.0, neginf=-60.0)
        cos = (ctx.E[cl].float() * PROF[lo:hi].to(DEV).float().unsqueeze(1)).sum(-1)
        _, p2r = mem_rank(ctx.lpath_k[cl].long().masked_fill(cand < 0, -2), P2[lo:hi].to(DEV).long())
        rep = ctx.rep[cl]
        rp = ctx.pos[rep.clamp(min=0)].clamp(min=0)
        u = U[lo:hi].float()
        ds = (u.unsqueeze(1) * ctx.pool_vec[rp].float()).sum(-1)
        c1, c2 = sid[rep.clamp(min=0), 0], sid[rep.clamp(min=0), 1]
        l1lp = L0[lo:hi].float().gather(1, c1)
        # 第六轮：所有候选的生成式前 2、3 层累计 log p（第 1 层复用 L0）
        gl = prefix_logp(ctx.gen, H[lo:hi].to(DEV), sid[rep.clamp(min=0), :3], 3, lp0=L0[lo:hi])
        gl = gl.masked_fill((cand < 0).unsqueeze(-1), -60.0).clamp(min=-60.0)
        h1, h2 = sid[hist.clamp(min=0), 0], sid[hist.clamp(min=0), 1]
        m1 = (c1.unsqueeze(2) == h1.unsqueeze(1)) & hv.unsqueeze(1)
        m12 = m1 & (c2.unsqueeze(2) == h2.unsqueeze(1))
        pos_ = torch.arange(hist.shape[1], device=DEV)
        last_m = (pos_.unsqueeze(0) == (hl - 1).unsqueeze(1)).unsqueeze(1)
        last5 = ((pos_.unsqueeze(0) >= (hl - 5).unsqueeze(1)) & hv).unsqueeze(1)
        hlf = hl.float().unsqueeze(1)
        zero = torch.zeros_like(tq)
        w30, w5 = (tq - 30 * 60_000).clamp(min=0), (tq - 5 * 60_000).clamp(min=0)
        clk = ctx.count(ctx.k_clk, cand, zero, tq)
        imp = ctx.count(ctx.k_imp, cand, zero, tq)
        lvc = ctx.count(ctx.k_lv, cand, zero, tq)
        age = (ctx.day - iday[rep.clamp(min=0)]).float()
        # 跨天时间特征
        tx = tq + OFF
        c6 = ctx.count(ctx.k_clk_x, cand, tx - 6 * HOUR, tx)
        c24 = ctx.count(ctx.k_clk_x, cand, tx - 24 * HOUR, tx)
        fs = ctx.first[cl]
        first_seen = torch.where(fs < tq, (tq - fs).float() / HOUR, torch.full_like(fs, 48).float()).clamp(max=48)
        first_seen = first_seen.masked_fill(cand < 0, 48)
        tod = (tq.float() / HOUR).expand_as(first_seen)
        X = torch.stack([
            gin.float(), torch.log1p(gr.float()), glp,
            din.float(), torch.log1p(dr.float()), ds,
            hin.float(), torch.log1p(hr_.float()), fin_.float(), torch.log1p(fr_.float()),
            l1lp, m1.sum(2) / hlf, m12.sum(2) / hlf, (m1 & last_m).any(2).float(), (m1 & last5).sum(2) / 5.0,
            torch.log1p(clk), torch.log1p(ctx.count(ctx.k_clk, cand, w30, tq)), torch.log1p(ctx.count(ctx.k_clk, cand, w5, tq)),
            torch.log1p(imp), torch.log1p(ctx.count(ctx.k_imp, cand, w30, tq)), torch.log((clk + 1) / (imp + 10)),
            (lvc + 1) / (clk + 2), torch.log1p(ctx.yday[cl]), age, (age == 0).float(),
            iin.float(), torch.log1p(ir.float()), torch.log1p(isc),
            torch.log1p(c6), torch.log1p(c24), first_seen, tod,
            gdin.float(), torch.log1p(gdr.float()), gdlp,
            tin.float(), torch.log1p(tr_.float()), ein.float(), torch.log1p(er.float()), cos, torch.log1p(p2r.float()),
            gl[..., 1], gl[..., 2],
            gd2in.float(), torch.log1p(gd2r.float()), gd2lp, e2in.float(), torch.log1p(e2r.float()),
        ], -1)                                                                    # [b,C,F]
        keep_n += int(keep.sum())
        lab = ((cand == tgt[lo:hi].unsqueeze(1)) & keep)
        has = lab.any(1)
        li = torch.where(has, lab.float().argmax(1), torch.full_like(tgt[lo:hi], -1))
        labs[lo:hi] = li.cpu().numpy()
        if has.any():
            if XB is None:
                XB = torch.empty((Q,) + tuple(X.shape[1:]), dtype=torch.float16)
                MB = torch.empty((Q, X.shape[1]), dtype=torch.bool)
                BB = torch.empty((Q, X.shape[1]), dtype=torch.int16)
            k = int(has.sum())
            XB[nh: nh + k] = X[has].half().cpu()
            MB[nh: nh + k] = keep[has].cpu()
            BB[nh: nh + k] = bits[has].cpu()
            nh += k
            qidx.append(np.nonzero(has.cpu().numpy())[0] + lo)
    src_rank["i2i"] = rank_in(I2)
    # 按目标分桶用的属性（只用于分析）：全天点击数（长尾 / 中部 / 头部）、发布天数、查询前的实时点击数
    day_clk = torch.bincount(ctx.clk_leaf[ctx.clk_t >= 0], minlength=ctx.nL)
    attr = {"day_clk": day_clk[tgt.clamp(min=0)].masked_fill(tgt < 0, 0).cpu().numpy(),
            "age": (ctx.day - items.day[ev.target]).astype(np.int64),
            "rt": ctx.count(ctx.k_clk, tgt.unsqueeze(1), torch.zeros_like(qt).unsqueeze(1),
                            (qt - DELAY).clamp(min=0).unsqueeze(1)).squeeze(1).cpu().numpy()}
    B_all, q_all = BB[:nh], np.concatenate(qidx)
    bt = B_all[torch.arange(len(q_all)), torch.from_numpy(labs[q_all])]
    cov = {u: float(((bt & ubits(u)) != 0).sum()) / Q for u in UNIONS}
    log(f"  并集与特征（{time.time() - t2:.0f}s），目标在各并集里的比例 " + "，".join(f"{u} {v:.4f}" for u, v in cov.items())
        + f"，全部十路 {np.mean(labs >= 0):.4f}；每个查询平均 {float(keep_n) / Q:.0f} 个不重复候选")
    return {"X": XB[:nh], "M": MB[:nh], "B": B_all, "lab": labs, "qidx": q_all,
            "src_rank": src_rank, "quota": quota_hits, "n": Q, "attr": attr}


# 各组粗排 MLP 的隐层宽度（默认 128-64，约 1.4 万参数）；v6_big 加宽到 512-256（约 15 万参数），检验粗排容量是不是瓶颈
ARCH = {"v6_big": (512, 256)}


class Scorer(nn.Module):
    def __init__(self, nf, hidden=(128, 64)):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(nn.Linear(nf, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def label_ranks(score, M, lab):
    """score/M [P,C]，lab [P] -> 目标在保留候选里的名次（0 起）。"""
    s = score.masked_fill(~M, float("-inf"))
    ts = s.gather(1, lab.unsqueeze(1))
    return ((s > ts) & M).sum(1)


def union_mask(c, union):
    """候选掩码：只留属于这个并集（UNIONS）里任一路的候选。另返回目标是否在这个并集里。"""
    M = c["M"] & ((c["B"] & ubits(union)) != 0)
    lab = torch.from_numpy(c["lab"][c["qidx"]])
    return M, lab, M[torch.arange(len(lab)), lab]


def norm_stats(X, M, idx, cols, chunk=512):
    """有效候选上每个特征的均值和标准差（分块累加，不复制整份特征）。"""
    s = torch.zeros(len(cols), dtype=torch.float64)
    ss = torch.zeros_like(s)
    n = 0
    for i in range(0, len(idx), chunk):
        j = idx[i: i + chunk]
        x = X[j][:, :, cols][M[j]].double()
        s += x.sum(0)
        ss += (x * x).sum(0)
        n += x.shape[0]
    mean = s / n
    var = (ss - n * mean * mean) / max(n - 1, 1)
    return mean.float(), var.clamp(min=0).sqrt().float().clamp(min=1e-3)


def train_scorer(tr, cols, a, seed=0, union="u5", hidden=(128, 64)):
    """列表级 softmax 训练。特征按批取行和列，不复制整份特征（第五轮每个列表约 1,500 个候选、41 个特征，
    整份复制会超过服务器 15 GB 的内存上限）；划分和训练顺序与按行复制时一致。"""
    torch.manual_seed(seed)
    M, lab, ok = union_mask(tr, union)
    sel = torch.nonzero(ok).squeeze(1)
    X = tr["X"]
    P = len(sel)
    perm = torch.randperm(P, generator=torch.Generator().manual_seed(seed))
    nv = max(P // 10, 1)
    va, trn = sel[perm[:nv]], sel[perm[nv:]]
    mean, std = norm_stats(X, M, trn, cols)
    model = Scorer(len(cols), hidden).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    mean, std = mean.to(DEV), std.to(DEV)

    def feats(j):
        return (X[j][:, :, cols].to(DEV).float() - mean) / std

    def scores(idx):
        out = []
        for i in range(0, len(idx), 256):
            out.append(model(feats(idx[i: i + 256])))
        return torch.cat(out)

    best, best_state, hist = -1.0, None, []
    for ep in range(a.epochs):
        model.train()
        sh = trn[torch.randperm(len(trn), generator=torch.Generator().manual_seed(seed + ep + 1))]
        for i in range(0, len(sh), a.list_bs):
            j = sh[i: i + a.list_bs]
            s = model(feats(j)).masked_fill(~M[j].to(DEV), float("-inf"))
            loss = F.cross_entropy(s, lab[j].to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            r = label_ranks(scores(va), M[va].to(DEV), lab[va].to(DEV))
            v = float((r < 50).float().mean())
        hist.append(round(v, 4))
        if v > best:
            best, best_state = v, {k: x.clone() for k, x in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, mean, std, hist


@torch.no_grad()
def eval_ranks(model, mean, std, ev_c, cols, union="u5"):
    """所有查询的名次：目标不在并集里记 -1。"""
    X = ev_c["X"]
    M, lab, ok = union_mask(ev_c, union)
    lab = lab.to(DEV)
    out = []
    for i in range(0, len(lab), 256):
        s = model((X[i: i + 256][:, :, cols].to(DEV).float() - mean) / std)
        out.append(label_ranks(s, M[i: i + 256].to(DEV), lab[i: i + 256]))
    r = np.full(ev_c["n"], -1, dtype=np.int64)
    r[ev_c["qidx"]] = np.where(ok.numpy(), torch.cat(out).cpu().numpy(), -1)
    return r


@torch.no_grad()
def eval_ranks_ens(lst, ev_c):
    """同一组几个种子的模型打分取平均（集成），再算名次。lst：[(模型, 均值, 标准差, 列, 并集)]。"""
    X = ev_c["X"]
    union = lst[0][4]
    M, lab, ok = union_mask(ev_c, union)
    lab = lab.to(DEV)
    out = []
    for i in range(0, len(lab), 256):
        xb = X[i: i + 256].to(DEV).float()
        s = sum(m((xb[:, :, cols] - mu) / sdv) for m, mu, sdv, cols, _ in lst) / len(lst)
        out.append(label_ranks(s, M[i: i + 256].to(DEV), lab[i: i + 256]))
    r = np.full(ev_c["n"], -1, dtype=np.int64)
    r[ev_c["qidx"]] = np.where(ok.numpy(), torch.cat(out).cpu().numpy(), -1)
    return r


@torch.no_grad()
def rrf_ranks(c, w):
    """加权倒数名次融合：sum_s w_s / (60 + rank_s)，只对候选所在的通道求和（第三轮的四路）。"""
    fi = {n: FEATS.index(n) for n in FEATS}
    X = c["X"]
    M, lab, ok = union_mask(c, "u4")
    lab = lab.to(DEV)
    out = []
    for i in range(0, len(lab), 512):
        x = X[i: i + 512].to(DEV).float()
        s = torch.zeros(x.shape[:2], device=DEV)
        for (inn, rk), ww in zip((("gen_in", "gen_rank"), ("dot_in", "dot_rank"), ("hot_in", "hot_rank"),
                                  ("fresh_in", "fresh_rank")), w):
            s = s + ww * x[..., fi[inn]] / (60 + torch.expm1(x[..., fi[rk]]))
        out.append(label_ranks(s, M[i: i + 512].to(DEV), lab[i: i + 512]))
    r = np.full(c["n"], -1, dtype=np.int64)
    r[c["qidx"]] = np.where(ok.numpy(), torch.cat(out).cpu().numpy(), -1)
    return r


def hits(r, k):
    return ((r >= 0) & (r < k)).astype(np.float64)


def summary(r, ks=(10, 50, 200)):
    out = {f"HR@{k}": round(float(hits(r, k).mean()), 5) for k in ks}
    ok = (r >= 0) & (r < 10)
    out["NDCG@10"] = round(float(np.sum(1 / np.log2(r[ok] + 2)) / len(r)), 5)
    return out


def parser():
    """命令行参数（在线回放 replay.py 也用它，保证和离线评测同一套默认值）。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--ckpt-dir", default="/root/autodl-tmp/jobprep/recsys/ckpt")
    ap.add_argument("--protocol", choices=["official", "nextday"], required=True)
    ap.add_argument("--first-day", type=int, default=7)
    ap.add_argument("--train-day", type=int, required=True)
    ap.add_argument("--train-gen", required=True)
    ap.add_argument("--train-dot", required=True)
    ap.add_argument("--train-n", type=int, default=0, help="粗排训练查询数，0 为全部")
    ap.add_argument("--eval-day", type=int, required=True)
    ap.add_argument("--eval-gen", required=True)
    ap.add_argument("--eval-dot", required=True)
    ap.add_argument("--eval-n", type=int, default=30000)
    ap.add_argument("--fresh-w", type=float, default=2.0, help="新视频通道里实时热度的权重（沿用 online_eval 选出的值）")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--feat-bs", type=int, default=64, help="构造粗排特征时每批的查询数")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--list-bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--groups", default="", help="只训练这些组（逗号分隔，默认除 v6_big 以外的全部）")
    ap.add_argument("--ens", type=int, default=0, help="1：每组再评测一次几个种子打分取平均的集成（rerank_<组>_ens）")
    # 第四轮：i2i 通道（取值在官方协议第 8 天的验证集上选，见 README 6.6）和零点不清零的实时热门
    ap.add_argument("--i2i-w", type=int, default=3, help="每次点击往后看几次点击")
    ap.add_argument("--i2i-s", type=int, default=20, help="种子数：用户最近几次点击")
    ap.add_argument("--i2i-decay", type=float, default=0.9, help="种子权重按新近程度衰减")
    ap.add_argument("--i2i-m", type=int, default=1000, help="每个种子取最近多少条共现")
    ap.add_argument("--i2i-tau", type=float, default=24.0, help="共现的时间衰减（小时）")
    ap.add_argument("--hot-carry", type=int, default=1, help="实时热门的流式计数跨过零点（1）还是每天清零（0，第三轮）")
    # 第五轮：去偏主召回、长尾通道、前缀展开（取值在官方协议第 8 天的验证集上选，见 README 6.7 和 tail_probe.py）
    ap.add_argument("--db-alpha", type=float, default=0.2, help="主召回去热度偏置的强度（全部层）")
    ap.add_argument("--tail-alpha", type=float, default=1.2, help="长尾通道去偏强度")
    ap.add_argument("--tail-from", type=int, default=3, help="长尾通道从第几层（从 1 数）开始去偏")
    ap.add_argument("--exp-level", type=int, default=2, help="前缀展开在第几层（从 1 数）")
    ap.add_argument("--exp-p", type=int, default=200, help="展开 beam 在这一层的前几个前缀")
    ap.add_argument("--prof-s", type=int, default=20, help="内容画像用最近几次点击")
    # 第六轮（取值在官方协议第 8 天的验证集上选，见 README 6.8 和 r6_probe.py）
    ap.add_argument("--young-age", type=int, default=1, help="发布天数 ≤ 这个值的视频算新视频")
    ap.add_argument("--db2-prior", choices=["raw", "yzero", "yneut"], default="yzero", help="gdb2 通道的先验")
    ap.add_argument("--db2-alpha", type=float, default=0.5)
    ap.add_argument("--exp2-w", default="1,0,0,1", help="exp2 排序权重：余弦,第 3 层累计 log p,第 3 层节点热度（减）,双塔分")
    ap.add_argument("--out", required=True)
    return ap


def main():
    a = parser().parse_args()
    a.exp2_w = [float(x) for x in a.exp2_w.split(",")]
    torch.set_num_threads(6)
    t_all = time.time()
    proc, ck = Path(a.proc), Path(a.ckpt_dir)
    items = D.load_items(proc)
    feats = Feats(items)
    res = {"config": vars(a), "features": FEATS}

    def day_queries(day, gen, dot, split, n, seed):
        ctx = DayCtx(proc, items, feats, day, range(a.first_day, day), ck / gen, ck / dot, a)
        ev, qpos = build_queries(ctx.hist, ctx.lg, a.protocol, split)
        n_all = len(ev.target)
        ev, qpos = subset(ev, qpos, n, seed)
        log(f"day{day} {split}：查询 {n_all:,}，用 {len(ev.target):,}")
        return ctx, ev, qpos

    # ---- 训练集（官方协议用验证集；次日协议用 train-day 的次日首点）----
    split = "val" if a.protocol == "official" else "test"
    ctx, ev, qpos = day_queries(a.train_day, a.train_gen, a.train_dot, split, a.train_n, 1)
    tr = collect(ctx, ev, qpos, feats, items, a)
    del ctx
    torch.cuda.empty_cache()
    # 配额合并在训练集上选最优组合
    best_quota = {}
    for main in ("gen", "dot"):
        for K in (50, 200):
            ks = [k for k in tr["quota"] if k.startswith(f"{main}|K{K}|")]
            kb = max(ks, key=lambda k: tr["quota"][k].mean())
            best_quota[f"{main}|K{K}"] = kb
    res["best_quota"] = best_quota
    # 加权 RRF 在训练集上选权重（按 HR@50）
    grid = [(w1, w2, w3, w4) for w1 in RRF_W for w2 in RRF_W for w3 in RRF_W for w4 in RRF_W if w1 + w2 + w3 + w4 > 0]
    rr = {w: hits(rrf_ranks(tr, w), 50).mean() for w in grid}
    w_rrf = max(rr, key=rr.get)
    res["rrf_w"] = list(w_rrf)
    log(f"配额（训练集选出）{best_quota}；RRF 权重 {w_rrf}")

    # ---- 粗排 ----
    models = {}
    seeds = [int(x) for x in a.seeds.split(",")]
    run_groups = [g for g in (a.groups.split(",") if a.groups else [g for g in GROUPS if g != "v6_big"])]
    for gname in run_groups:
        names, union = GROUPS[gname]
        cols = [FEATS.index(n) for n in names]
        models[gname] = []
        for sd in seeds:
            m, mu, sdv, h = train_scorer(tr, cols, a, sd, union, ARCH.get(gname, (128, 64)))
            models[gname].append((m, mu, sdv, cols, union))
            log(f"  粗排[{gname}] seed {sd}：验证 HR@50 逐轮 {h}")
    del tr
    torch.cuda.empty_cache()

    # ---- 评测集 ----
    ctx, ev, qpos = day_queries(a.eval_day, a.eval_gen, a.eval_dot, "test", a.eval_n, 0)
    te = collect(ctx, ev, qpos, feats, items, a, tune_quota=set(best_quota.values()))
    tgt_np = ev.target
    del ctx
    torch.cuda.empty_cache()
    R = {}
    for s_, r in te["src_rank"].items():
        R[f"{s_}_only"] = r
    R["union_oracle"] = np.where(te["lab"] >= 0, 0, -1)                       # 十路全部
    for u, key in (("u5", "union5_oracle"), ("u7", "union7_oracle"), ("u8", "union8_oracle"), ("u8n", "union8n_oracle")):
        _, _, ok_ = union_mask(te, u)
        R[key] = np.full(te["n"], -1, dtype=np.int64)
        R[key][te["qidx"][ok_.numpy()]] = 0
    R["rrf_tuned"] = rrf_ranks(te, w_rrf)
    R["rrf_equal_gen_dot"] = rrf_ranks(te, (1.0, 1.0, 0.0, 0.0))
    for gname, lst in models.items():
        for i, (m, mu, sdv, cols, union) in enumerate(lst):
            R[f"rerank_{gname}_s{i}"] = eval_ranks(m, mu, sdv, te, cols, union)
        if a.ens and len(lst) > 1:
            R[f"rerank_{gname}_ens"] = eval_ranks_ens(lst, te)
    out = {k: summary(v) for k, v in R.items()}
    for key, kb in best_quota.items():
        h = te["quota"][kb]
        out[f"quota_{key}"] = {f"HR@{key.split('|K')[1]}": round(float(h.mean()), 5), "config": kb}
    # 三个种子的均值
    for gname in models:
        ms = [out[f"rerank_{gname}_s{i}"] for i in range(len(seeds))]
        out[f"rerank_{gname}_mean"] = {k: round(float(np.mean([x[k] for x in ms])), 5) for k in ms[0]}
        out[f"rerank_{gname}_mean"]["seed_range_HR@50"] = [min(x["HR@50"] for x in ms), max(x["HR@50"] for x in ms)]
    res["eval"] = out
    # 配对 bootstrap（种子 0）：新方法 vs 基线
    cmp = {}
    pairs = [("v6", "v5"), ("v6", "v4"), ("v5", "v4"), ("v5_gall", "v5"), ("v6", "v6_oldch"), ("v6", "v6_nogen"),
             ("v6", "v6_nogall"), ("v6", "v6_noexpo")]
    pairs += [("v6_big", "v6")] + [(f"{g}_ens", f"{g}_s0") for g in models]
    for k in (10, 50, 200):
        for new, base in pairs:
            kb = f"rerank_{base}" if base.endswith(("_s0", "_ens")) else f"rerank_{base}_s0"
            kn = f"rerank_{new}" if new.endswith(("_s0", "_ens")) else f"rerank_{new}_s0"
            if kb in R and kn in R:                                       # 只训练了部分组时跳过缺的
                cmp[f"{new}_vs_{base}@{k}"] = paired_boot(hits(R[kb], k), hits(R[kn], k))
        if "rerank_v6_s0" not in R:
            continue
        for base in ("gen_only", "dot_only", "rrf_tuned"):
            cmp[f"v6_vs_{base}@{k}"] = paired_boot(hits(R[base], k), hits(R["rerank_v6_s0"], k))
        cmp[f"gdb_vs_gen_only@{k}"] = paired_boot(hits(R["gen_only"], k), hits(R["gdb_only"], k))
        cmp[f"gdb2_vs_gdb_only@{k}"] = paired_boot(hits(R["gdb_only"], k), hits(R["gdb2_only"], k))
        cmp[f"exp2_vs_exp_only@{k}"] = paired_boot(hits(R["exp_only"], k), hits(R["exp2_only"], k))
    for K in (50, 200):
        q = te["quota"][best_quota[f"gen|K{K}"]].astype(np.float64)
        for g_ in ("v6", "v6_noexpo", "v5", "v4"):
            if f"rerank_{g_}_s0" in R:
                cmp[f"{g_}_vs_quota_gen@{K}"] = paired_boot(q, hits(R[f"rerank_{g_}_s0"], K))
    res["bootstrap"] = cmp
    # 分桶：长尾 / 中部 / 头部（目标当天的全天点击数）与发布天数
    at = te["attr"]
    buckets = {"longtail(<=100)": at["day_clk"] <= 100, "mid(101-1000)": (at["day_clk"] > 100) & (at["day_clk"] <= 1000),
               "head(>1000)": at["day_clk"] > 1000, "age0": at["age"] == 0, "age1": at["age"] == 1,
               "age2": at["age"] == 2, "age>=3": at["age"] >= 3}
    bk = {}
    for bn, m in buckets.items():
        row = {"share": round(float(m.mean()), 4)}
        for key in ("gen_only", "gdb_only", "gdb2_only", "tail_only", "exp_only", "exp2_only", "dot_only", "i2i_only",
                    "union5_oracle", "union7_oracle", "union8n_oracle", "rerank_v4_s0", "rerank_v5_s0", "rerank_v5_gall_s0",
                    "rerank_v6_oldch_s0", "rerank_v6_nogen_s0", "rerank_v6_nogall_s0", "rerank_v6_s0", "rerank_v6_big_s0",
                    "rerank_v6_ens", "rerank_v6_big_ens"):
            if key in R:
                row[key] = round(float(hits(R[key], 200 if "oracle" in key else 50)[m].mean()), 5)
        row["quota_gen_K50"] = round(float(te["quota"][best_quota["gen|K50"]][m].mean()), 5)
        if m.sum() >= 200:
            for new, base in (("v5", "v4"), ("v6", "v5")):
                if f"rerank_{new}_s0" in R and f"rerank_{base}_s0" in R:
                    row[f"{new}_vs_{base}@50"] = paired_boot(hits(R[f"rerank_{base}_s0"], 50)[m], hits(R[f"rerank_{new}_s0"], 50)[m])
        bk[bn] = row
    res["buckets"] = bk
    res["n_eval"] = int(te["n"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(a.out + ".npz", target=tgt_np, users=ev.users, **{k: v for k, v in R.items()},
                        **{f"attr_{k}": v for k, v in te["attr"].items()},
                        **{f"quota_{k.replace('|', '_')}": te["quota"][v] for k, v in best_quota.items()})
    for k, v in out.items():
        log(f"{k:28s} {v}")
    for k, v in cmp.items():
        log(f"{k:28s} rel {v['rel']:+.3f} CI {v['rel_ci']}")
    for k, v in bk.items():
        log(f"{k:18s} " + " ".join(f"{kk}={vv}" for kk, vv in v.items() if not isinstance(vv, dict)))
    log(f"完成，用时 {(time.time() - t_all) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
