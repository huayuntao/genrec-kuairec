"""多路召回融合 + 轻量粗排（由 bad case 分析驱动的优化）。

bad case 分析（badcase.py，results/badcase/）的结论：
  1) 生成式未命中里 98%～99% 是“模型打分排不进前 50”，beam 剪枝造成的不到 0.3%：加宽 beam 没用；
  2) 命中几乎都集中在实时点击多的物料上，模型本身没有实时信号；
  3) 生成式和双塔互补：两路各取 200 的并集覆盖目标的比例（官方协议 0.129）是生成式 HR@50 的 3 倍，
     但其中一半排在 50 名以后。
所以在召回后面加一层粗排：生成式（约束 beam 200）、双塔 top 200、实时热门 top 200、新视频 top 100 取并集，
用一个小 MLP 结合模型分、用户兴趣簇匹配和物料实时统计重排。所有统计只用查询时刻之前的数据（实时统计晚 1 分钟）。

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
from decode import beam_search
from fresh_eval import topk_chunked
from multichannel_eval import load, merge_hit
from online_eval import GRID_A, GRID_B, ban_of_sel, paired_boot
from train import DEV, Feats, banned_of, log, pool_vectors, user_states
from trie import SidTrie

K_MAIN, K_FRESH, EXTRA = 200, 100, 3000
STEP, TAU, DELAY = 5 * 60_000, 30 * 60_000, 60_000
SHIFT = 2 ** 32
FEATS = ["gen_in", "gen_rank", "gen_lp", "dot_in", "dot_rank", "dot_s", "hot_in", "hot_rank", "fresh_in", "fresh_rank",
         "l1_lp", "hist_l1", "hist_l12", "last_l1", "last5_l1",
         "clk_cum", "clk_30m", "clk_5m", "imp_cum", "imp_30m", "ctr", "lv_rate", "yday_clk", "age", "is_fresh"]
GROUPS = {
    "personal": ["gen_in", "gen_rank", "gen_lp", "dot_in", "dot_rank", "dot_s", "l1_lp", "hist_l1", "hist_l12",
                 "last_l1", "last5_l1"],
    "popular": ["hot_in", "hot_rank", "fresh_in", "fresh_rank", "clk_cum", "clk_30m", "clk_5m", "imp_cum", "imp_30m",
                "ctr", "lv_rate", "yday_clk", "age", "is_fresh"],
}
GROUPS["full"] = FEATS
# 去掉曝光次数相关的特征：曝光量部分反映了线上系统自己的投放选择（曝光偏差），单独看它们贡献多少
GROUPS["noexpo"] = [f for f in FEATS if f not in ("imp_cum", "imp_30m", "ctr")]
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
        for d in hist_days:
            last = D.load_day(proc, d, items)
            self.hist.add_day(last, items.day)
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
        o = torch.argsort(t[m], stable=True)
        self.clk_t, self.clk_leaf = t[m][o], lf[m][o]
        self.clk_t_np = self.clk_t.cpu().numpy()
        if last is not None:
            yl = self.leaf_of[torch.from_numpy(last.item[last.click == 1].astype(np.int64)).to(DEV)]
            self.yday = torch.bincount(yl[yl >= 0], minlength=self.nL).float()
        else:
            self.yday = torch.zeros(self.nL, device=DEV)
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
    G, GS, DL, DS, U, L0 = [], [], [], [], [], []
    for lo in range(0, Q, a.bs):
        hi = min(lo + a.bs, Q)
        brow, bitem = banned_of(ev, lo, hi)
        h = user_states(ctx.gen, feats, ev, lo, hi)
        c, s = beam_search(ctx.gen, h, K_MAIN, ctx.trie, ctx.trie.banned_index(brow, bitem))
        fin = torch.isfinite(s)
        G.append(ctx.trie.lookup(c.reshape(-1, 8)).view(c.shape[:2]).masked_fill(~fin, -1))
        GS.append(s.masked_fill(~fin, float("nan")))
        L0.append(F.log_softmax(ctx.gen.level_logits(h, torch.zeros_like(h), 0), -1).half())
        u = ctx.dot.user_vec(user_states(ctx.dot, feats, ev, lo, hi))
        U.append(u.half())
        di, _ = topk_chunked(lambda l2, h2: u @ ctx.pool_vec[l2:h2].float().T, ctx.pool, K_MAIN, brow, bitem, hi - lo)
        DL.append(ctx.leaf_of[di.clamp(min=0)].masked_fill(di < 0, -1))
    G, GS, DL, U, L0 = torch.cat(G), torch.cat(GS), torch.cat(DL), torch.cat(U), torch.cat(L0)
    log(f"  主召回（生成式 + 双塔）{Q:,} 条（{time.time() - t_start:.0f}s）")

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
        eq = (lst == tgt.unsqueeze(1)) & (tgt >= 0).unsqueeze(1)
        return torch.where(eq.any(1), eq.float().argmax(1), torch.full_like(tgt, -1)).cpu().numpy()
    src_rank = {"gen": rank_in(G), "dot": rank_in(DL), "hot": rank_in(HOT), "fresh": rank_in(FR)}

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

    # 并集与特征
    t2 = time.time()
    sid = torch.from_numpy(items.sid.astype(np.int64)).to(DEV)
    iday = torch.from_numpy(items.day.astype(np.int64)).to(DEV)
    Xs, Ms, labs, qidx = [], [], np.full(Q, -1, dtype=np.int64), []
    for lo in range(0, Q, a.bs):
        hi = min(lo + a.bs, Q)
        b = hi - lo
        g, dl, ho, fr = G[lo:hi], DL[lo:hi], HOT[lo:hi], FR[lo:hi]
        cand = torch.cat([g, dl, ho, fr], 1)                                      # [b,C]
        keep = first_keep(cand)
        cl = cand.clamp(min=0)
        gin, gr = mem_rank(cand, g)
        din, dr = mem_rank(cand, dl)
        hin, hr_ = mem_rank(cand, ho)
        fin_, fr_ = mem_rank(cand, fr)
        gs = GS[lo:hi]
        gmin = torch.nan_to_num(gs, nan=float("inf")).min(1, keepdim=True).values
        glp = torch.where(gin, gs.gather(1, gr.clamp(max=K_MAIN - 1)), gmin - 2.0)
        glp = torch.nan_to_num(glp, nan=-60.0, posinf=-60.0, neginf=-60.0)
        rep = ctx.rep[cl]
        rp = ctx.pos[rep.clamp(min=0)].clamp(min=0)
        u = U[lo:hi].float()
        ds = (u.unsqueeze(1) * ctx.pool_vec[rp].float()).sum(-1)
        c1, c2 = sid[rep.clamp(min=0), 0], sid[rep.clamp(min=0), 1]
        l1lp = L0[lo:hi].float().gather(1, c1)
        hist = torch.from_numpy(ev.hist[lo:hi].astype(np.int64)).to(DEV)
        hv = hist >= 0
        hl = torch.from_numpy(ev.hist_len[lo:hi].astype(np.int64)).to(DEV)
        h1, h2 = sid[hist.clamp(min=0), 0], sid[hist.clamp(min=0), 1]
        m1 = (c1.unsqueeze(2) == h1.unsqueeze(1)) & hv.unsqueeze(1)
        m12 = m1 & (c2.unsqueeze(2) == h2.unsqueeze(1))
        pos_ = torch.arange(hist.shape[1], device=DEV)
        last_m = (pos_.unsqueeze(0) == (hl - 1).unsqueeze(1)).unsqueeze(1)
        last5 = ((pos_.unsqueeze(0) >= (hl - 5).unsqueeze(1)) & hv).unsqueeze(1)
        hlf = hl.float().unsqueeze(1)
        tq = (qt[lo:hi] - DELAY).clamp(min=0).unsqueeze(1)
        zero = torch.zeros_like(tq)
        w30, w5 = (tq - 30 * 60_000).clamp(min=0), (tq - 5 * 60_000).clamp(min=0)
        clk = ctx.count(ctx.k_clk, cand, zero, tq)
        imp = ctx.count(ctx.k_imp, cand, zero, tq)
        lvc = ctx.count(ctx.k_lv, cand, zero, tq)
        age = (ctx.day - iday[rep.clamp(min=0)]).float()
        X = torch.stack([
            gin.float(), torch.log1p(gr.float()), glp,
            din.float(), torch.log1p(dr.float()), ds,
            hin.float(), torch.log1p(hr_.float()), fin_.float(), torch.log1p(fr_.float()),
            l1lp, m1.sum(2) / hlf, m12.sum(2) / hlf, (m1 & last_m).any(2).float(), (m1 & last5).sum(2) / 5.0,
            torch.log1p(clk), torch.log1p(ctx.count(ctx.k_clk, cand, w30, tq)), torch.log1p(ctx.count(ctx.k_clk, cand, w5, tq)),
            torch.log1p(imp), torch.log1p(ctx.count(ctx.k_imp, cand, w30, tq)), torch.log((clk + 1) / (imp + 10)),
            (lvc + 1) / (clk + 2), torch.log1p(ctx.yday[cl]), age, (age == 0).float(),
        ], -1)                                                                    # [b,C,F]
        lab = ((cand == tgt[lo:hi].unsqueeze(1)) & keep)
        has = lab.any(1)
        li = torch.where(has, lab.float().argmax(1), torch.full_like(tgt[lo:hi], -1))
        labs[lo:hi] = li.cpu().numpy()
        if has.any():
            Xs.append(X[has].half().cpu())
            Ms.append(keep[has].cpu())
            qidx.append(np.nonzero(has.cpu().numpy())[0] + lo)
    log(f"  并集与特征（{time.time() - t2:.0f}s），目标在并集里 {np.mean(labs >= 0):.4f}")
    return {"X": torch.cat(Xs), "M": torch.cat(Ms), "lab": labs, "qidx": np.concatenate(qidx),
            "src_rank": src_rank, "quota": quota_hits, "n": Q}


class Scorer(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nf, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def label_ranks(score, M, lab):
    """score/M [P,C]，lab [P] -> 目标在保留候选里的名次（0 起）。"""
    s = score.masked_fill(~M, float("-inf"))
    ts = s.gather(1, lab.unsqueeze(1))
    return ((s > ts) & M).sum(1)


def train_scorer(tr, cols, a, seed=0):
    torch.manual_seed(seed)
    X, M = tr["X"][:, :, cols], tr["M"]
    lab = torch.from_numpy(tr["lab"][tr["qidx"]])
    P = len(lab)
    perm = torch.randperm(P, generator=torch.Generator().manual_seed(seed))
    nv = max(P // 10, 1)
    va, trn = perm[:nv], perm[nv:]
    flat = X[trn][M[trn]].float()
    mean, std = flat.mean(0), flat.std(0).clamp(min=1e-3)
    model = Scorer(len(cols)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    mean, std = mean.to(DEV), std.to(DEV)

    def scores(idx):
        out = []
        for i in range(0, len(idx), 256):
            j = idx[i: i + 256]
            out.append(model(((X[j].to(DEV).float() - mean) / std)))
        return torch.cat(out)

    best, best_state, hist = -1.0, None, []
    for ep in range(a.epochs):
        model.train()
        sh = trn[torch.randperm(len(trn), generator=torch.Generator().manual_seed(seed + ep + 1))]
        for i in range(0, len(sh), a.list_bs):
            j = sh[i: i + a.list_bs]
            s = model((X[j].to(DEV).float() - mean) / std).masked_fill(~M[j].to(DEV), float("-inf"))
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
def eval_ranks(model, mean, std, ev_c, cols):
    """所有查询的名次：目标不在并集里记 -1。"""
    X, M = ev_c["X"][:, :, cols], ev_c["M"]
    lab = torch.from_numpy(ev_c["lab"][ev_c["qidx"]]).to(DEV)
    out = []
    for i in range(0, len(lab), 256):
        s = model((X[i: i + 256].to(DEV).float() - mean) / std)
        out.append(label_ranks(s, M[i: i + 256].to(DEV), lab[i: i + 256]))
    r = np.full(ev_c["n"], -1, dtype=np.int64)
    r[ev_c["qidx"]] = torch.cat(out).cpu().numpy()
    return r


@torch.no_grad()
def rrf_ranks(c, w):
    """加权倒数名次融合：sum_s w_s / (60 + rank_s)，只对候选所在的通道求和。"""
    fi = {n: FEATS.index(n) for n in FEATS}
    X, M = c["X"], c["M"]
    lab = torch.from_numpy(c["lab"][c["qidx"]]).to(DEV)
    out = []
    for i in range(0, len(lab), 512):
        x = X[i: i + 512].to(DEV).float()
        s = torch.zeros(x.shape[:2], device=DEV)
        for (inn, rk), ww in zip((("gen_in", "gen_rank"), ("dot_in", "dot_rank"), ("hot_in", "hot_rank"),
                                  ("fresh_in", "fresh_rank")), w):
            s = s + ww * x[..., fi[inn]] / (60 + torch.expm1(x[..., fi[rk]]))
        out.append(label_ranks(s, M[i: i + 512].to(DEV), lab[i: i + 512]))
    r = np.full(c["n"], -1, dtype=np.int64)
    r[c["qidx"]] = torch.cat(out).cpu().numpy()
    return r


def hits(r, k):
    return ((r >= 0) & (r < k)).astype(np.float64)


def summary(r, ks=(10, 50, 200)):
    out = {f"HR@{k}": round(float(hits(r, k).mean()), 5) for k in ks}
    ok = (r >= 0) & (r < 10)
    out["NDCG@10"] = round(float(np.sum(1 / np.log2(r[ok] + 2)) / len(r)), 5)
    return out


def main():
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
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--list-bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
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
    for gname, names in GROUPS.items():
        cols = [FEATS.index(n) for n in names]
        models[gname] = []
        for sd in seeds:
            m, mu, sdv, h = train_scorer(tr, cols, a, sd)
            models[gname].append((m, mu, sdv, cols))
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
    R["union_oracle"] = np.where(te["lab"] >= 0, 0, -1)
    R["rrf_tuned"] = rrf_ranks(te, w_rrf)
    R["rrf_equal_gen_dot"] = rrf_ranks(te, (1.0, 1.0, 0.0, 0.0))
    for gname, lst in models.items():
        for i, (m, mu, sdv, cols) in enumerate(lst):
            R[f"rerank_{gname}_s{i}"] = eval_ranks(m, mu, sdv, te, cols)
    out = {k: summary(v) for k, v in R.items()}
    for key, kb in best_quota.items():
        h = te["quota"][kb]
        out[f"quota_{key}"] = {f"HR@{key.split('|K')[1]}": round(float(h.mean()), 5), "config": kb}
    # 三个种子的均值
    for gname in GROUPS:
        ms = [out[f"rerank_{gname}_s{i}"] for i in range(len(seeds))]
        out[f"rerank_{gname}_mean"] = {k: round(float(np.mean([x[k] for x in ms])), 5) for k in ms[0]}
        out[f"rerank_{gname}_mean"]["seed_range_HR@50"] = [min(x["HR@50"] for x in ms), max(x["HR@50"] for x in ms)]
    res["eval"] = out
    # 配对 bootstrap（种子 0）
    full = R["rerank_full_s0"]
    cmp = {}
    for k in (10, 50, 200):
        cmp[f"full_vs_gen@{k}"] = paired_boot(hits(R["gen_only"], k), hits(full, k))
        cmp[f"full_vs_dot@{k}"] = paired_boot(hits(R["dot_only"], k), hits(full, k))
        cmp[f"full_vs_rrf@{k}"] = paired_boot(hits(R["rrf_tuned"], k), hits(full, k))
        cmp[f"full_vs_personal@{k}"] = paired_boot(hits(R["rerank_personal_s0"], k), hits(full, k))
        cmp[f"full_vs_popular@{k}"] = paired_boot(hits(R["rerank_popular_s0"], k), hits(full, k))
        cmp[f"noexpo_vs_gen@{k}"] = paired_boot(hits(R["gen_only"], k), hits(R["rerank_noexpo_s0"], k))
        cmp[f"full_vs_noexpo@{k}"] = paired_boot(hits(R["rerank_noexpo_s0"], k), hits(full, k))
    for K in (50, 200):
        cmp[f"full_vs_quota_gen@{K}"] = paired_boot(te["quota"][best_quota[f"gen|K{K}"]].astype(np.float64), hits(full, K))
    res["bootstrap"] = cmp
    res["n_eval"] = int(te["n"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(a.out + ".npz", target=tgt_np, users=ev.users, **{k: v for k, v in R.items()},
                        **{f"quota_{k.replace('|', '_')}": te["quota"][v] for k, v in best_quota.items()})
    for k, v in out.items():
        log(f"{k:28s} {v}")
    for k, v in cmp.items():
        log(f"{k:28s} rel {v['rel']:+.3f} CI {v['rel_ci']}")
    log(f"完成，用时 {(time.time() - t_all) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
