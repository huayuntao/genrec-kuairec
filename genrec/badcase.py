"""Bad case 分析（官方协议：第 t 天每个用户最后一次点击做测试，历史 = 之前累积的点击 + 当天目标之前的点击）。

对每个测试查询记录：
  生成式（约束解码，beam 200）的命中名次、目标的精确 log P（逐层 teacher forcing），
  用来区分“搜索错误”（目标分数比第 50 名还高，却被 beam 提前剪掉）和“模型错误”（目标分数本来就低）；
  双塔在全池里的精确名次；
  目标和用户的属性：是否当天新视频、当天总点击数、查询前的实时点击数、是否重复点击、
  SID 第 1 层是否在历史里出现过、与上一次点击是否同簇、当天已点几次、历史长度、是否长播、小时。
输出分桶的 HR 和“未命中占比”，以及逐查询明细（npz），供后续定位。

用法：python badcase.py --gen-ckpt ../../ckpt/off_gen_d512.pt --dot-ckpt ../../ckpt/off_dot_d512.pt --out ../../results/badcase/off_d8
      python badcase.py --protocol nextday --gen-ckpt ../../ckpt/nex_gen_d512.pt --dot-ckpt ../../ckpt/nex_dot_d512.pt \
                        --out ../../results/badcase/nex_d8
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data as D
from decode import beam_search, hit_rank
from multichannel_eval import load
from train import DEV, Feats, banned_of, log, pool_vectors, user_states
from trie import CODES, LEVELS, SidTrie


def official_test_rows(hist: D.History, lg: D.DayLog, H=50, min_len=20, sameday=False):
    """复现 data.official_round 的测试样本（顺序一致），并多记几个属性。
    sameday=True：MiniOneRec 官方流式评测的口径——历史只用当天的点击，至少 2 次点击即可。"""
    rows, info = [], []
    for ui, u in enumerate(lg.users.tolist()):
        it, lv = hist.day_clicks(lg, ui)
        n_new = len(it)
        if n_new == 0:
            continue
        s = lg.user_slice(ui)
        click_pos = np.nonzero(lg.click[s] == 1)[0]
        if sameday:
            prev, prev_lv = np.empty(0, np.int32), np.empty(0, np.int8)
            if n_new < 2:
                continue
        else:
            prev = hist.clicks.get(u, np.empty(0, np.int32))[-H:]
            prev_lv = hist.lv.get(u, np.empty(0, np.int8))[-H:]
        full = np.concatenate([prev, it]); full_lv = np.concatenate([prev_lv, lv])
        k = n_new - 1
        tau = len(prev) + k
        h0 = max(0, tau - H)
        if tau - h0 < (1 if sameday else min_len):
            continue
        before = lg.item[s][: click_pos[k]]
        ban = np.union1d(hist.seen.get(u, np.empty(0, np.int32)), before)
        rows.append((u, full[h0:tau], full_lv[h0:tau], int(full[tau]), ban))
        allprev = hist.clicks.get(u, np.empty(0, np.int32))
        info.append({"ui": ui, "abs_pos": int(s.start + click_pos[k]), "n_today_before": k,
                     "n_prev_total": len(allprev), "tgt_lv": int(lv[k]),
                     "repeat": bool(np.isin(full[tau], np.concatenate([allprev, it[:k]])))})
    return D.pack_eval(rows, H), info


def nextday_test_rows(hist: D.History, lg: D.DayLog, H=50, min_len=20):
    """与 data.nextday_eval 相同（顺序一致）：历史截至前一天，目标是当天第一次点击。"""
    rows, info = [], []
    for ui, u in enumerate(lg.users.tolist()):
        if u not in hist.clicks:
            continue
        s = lg.user_slice(ui)
        pos = np.nonzero(lg.click[s] == 1)[0]
        if len(pos) == 0:
            continue
        h, lv = hist.clicks[u][-H:], hist.lv[u][-H:]
        if len(h) < min_len:
            continue
        first = pos[0]
        t = int(lg.item[s][first])
        ban = np.union1d(hist.seen[u], lg.item[s][:first])
        rows.append((u, h, lv, t, ban))
        info.append({"ui": ui, "abs_pos": int(s.start + first), "n_today_before": 0,
                     "n_prev_total": hist.n_click.get(u, len(hist.clicks[u])),
                     "tgt_lv": int(lg.long_view[s][first]), "repeat": bool(np.isin(t, hist.clicks[u]))})
    return D.pack_eval(rows, H), info


@torch.no_grad()
def target_logp(model, h, tc):
    """h [N,d]，tc [N,8] -> 目标 SID 的 log P（8 层之和）[N]。"""
    ps = torch.zeros_like(h)
    lp = torch.zeros(h.shape[0], device=h.device)
    for lv in range(LEVELS):
        logit = model.level_logits(h, ps, lv)
        lp += F.log_softmax(logit, -1).gather(1, tc[:, lv: lv + 1]).squeeze(1)
        ps = ps + model.prefix(tc[:, lv] + model.offset[lv])
    return lp


def bucket_table(name, edges_or_labels, values, hit_g, hit_d, n_all):
    rows = []
    for lab, m in edges_or_labels(values):
        if m.sum() == 0:
            continue
        rows.append({"bucket": lab, "share": round(float(m.mean()), 4),
                     "gen_HR@50": round(float(hit_g[m].mean()), 4), "dot_HR@50": round(float(hit_d[m].mean()), 4),
                     "gen_miss_share": round(float((~hit_g & m).sum() / max((~hit_g).sum(), 1)), 4)})
    return {"name": name, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--gen-ckpt", required=True)
    ap.add_argument("--dot-ckpt", required=True)
    ap.add_argument("--first-day", type=int, default=7)
    ap.add_argument("--day", type=int, default=8)
    ap.add_argument("--protocol", choices=["official", "nextday"], default="official")
    ap.add_argument("--sameday", action="store_true", help="MiniOneRec 流式评测口径：只用当天历史")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(6)
    t0 = time.time()
    proc = Path(a.proc)
    items = D.load_items(proc)
    feats = Feats(items)
    gen, dot = load(a.gen_ckpt, "gen", a), load(a.dot_ckpt, "dot", a)
    hist = D.History()
    for d in range(a.first_day, a.day):
        hist.add_day(D.load_day(proc, d, items), items.day)
    lg = D.load_day(proc, a.day, items)
    z = dict(np.load(proc / f"seq_day{a.day}.npz"))
    if a.protocol == "official":
        ev_full, info_full = official_test_rows(hist, lg, sameday=a.sameday)
    else:
        ev_full, info_full = nextday_test_rows(hist, lg)
    # 与 train.py 相同的抽样（EvalSet.subset，seed 0）
    n_all = len(ev_full.users)
    sel = np.sort(np.random.default_rng(0).choice(n_all, a.n, replace=False)) if 0 < a.n < n_all else np.arange(n_all)
    ev = ev_full.subset(a.n)
    info = [info_full[i] for i in sel]
    Q = len(ev.target)
    log(f"测试查询 {n_all:,}，抽 {Q:,}（{time.time() - t0:.0f}s）")

    pool_np = items.pool(a.day)
    pool = torch.from_numpy(pool_np.astype(np.int64)).to(DEV)
    trie = SidTrie(items.sid, pool_np, items.n, device=DEV)
    pool_vec = pool_vectors(dot, feats, pool)
    pos = torch.full((items.n,), -1, dtype=torch.long, device=DEV)
    pos[pool] = torch.arange(len(pool), device=DEV)

    tgt = torch.from_numpy(ev.target.astype(np.int64)).to(DEV)
    tc_all = feats.sid[tgt].long()
    BIG = 10 ** 9
    r_free, r_free50, r_con, lp_t, thr50_con, banned_t, d_rank, l1_rank = [], [], [], [], [], [], [], []
    for lo in range(0, Q, a.bs):
        hi = min(lo + a.bs, Q)
        tc = tc_all[lo:hi]
        tb = tgt[lo:hi]
        brow, bitem = banned_of(ev, lo, hi)
        h = user_states(gen, feats, ev, lo, hi)
        cf, sf = beam_search(gen, h, 200)
        cf5, sf5 = beam_search(gen, h, 50)
        cc, sc = beam_search(gen, h, 200, trie, trie.banned_index(brow, bitem))
        r_free.append(hit_rank(cf, sf, tc)); r_free50.append(hit_rank(cf5, sf5, tc)); r_con.append(hit_rank(cc, sc, tc))
        lp_t.append(target_logp(gen, h, tc))
        thr50_con.append(sc[:, 49])
        # 第 1 层：目标的码在 512 个码里排第几（不加约束）
        l0 = gen.level_logits(h, torch.zeros_like(h), 0)
        l1_rank.append((l0 > l0.gather(1, tc[:, :1])).sum(1))
        # 目标是否在屏蔽集合里
        bt = torch.zeros(hi - lo, dtype=torch.bool, device=DEV)
        bt[brow[bitem == tb[brow]]] = True
        banned_t.append(bt)
        # 双塔：目标在当天池里、去掉屏蔽物料后的精确名次（目标不在池里或被屏蔽记为未命中）
        u = dot.user_vec(user_states(dot, feats, ev, lo, hi))
        tp = pos[tb]
        ts = (u * pool_vec[tp.clamp(min=0)].float()).sum(1)
        cnt = torch.zeros(hi - lo, dtype=torch.long, device=DEV)
        for c0 in range(0, len(pool), 400_000):
            cnt += ((u @ pool_vec[c0: c0 + 400_000].float().T) > ts.unsqueeze(1)).sum(1)
        bp = pos[bitem]
        okb = bp >= 0
        sb = (u[brow[okb]] * pool_vec[bp[okb]].float()).sum(1)
        higher = sb > ts[brow[okb]]
        cnt -= torch.bincount(brow[okb][higher], minlength=hi - lo)
        cnt[(tp < 0) | bt] = BIG
        d_rank.append(cnt)
    cat = lambda xs: torch.cat(xs).cpu().numpy()
    r_free, r_free50, r_con, lp_t = cat(r_free), cat(r_free50), cat(r_con), cat(lp_t)
    thr50_con, banned_t, d_rank, l1_rank = cat(thr50_con), cat(banned_t), cat(d_rank), cat(l1_rank)
    log(f"打分完（{time.time() - t0:.0f}s）")

    # ---------- 属性 ----------
    tgt_np = ev.target
    age = a.day - items.day[tgt_np].astype(np.int64)
    in_pool = (pos[tgt] >= 0).cpu().numpy()
    day_items = lg.item[lg.click == 1]
    day_clicks = np.bincount(day_items, minlength=items.n)[tgt_np]
    # 查询前的实时点击数（截至目标点击前 1 分钟）
    tm = z["time"].astype(np.int64)
    m = lg.click == 1
    key = lg.item[m].astype(np.int64) << 32 | (tm[m] - tm.min())
    ks = np.sort(key)
    qt = np.array([tm[x["abs_pos"]] for x in info]) - tm.min()
    rt = np.searchsorted(ks, tgt_np.astype(np.int64) << 32 | np.maximum(qt - 60_000, 0)) - \
        np.searchsorted(ks, tgt_np.astype(np.int64) << 32)
    hour = ((tm[[x["abs_pos"] for x in info]] - (tm.min() // 3_600_000) * 3_600_000) // 3_600_000)
    sid = items.sid
    h_items = [ev.hist[q, : ev.hist_len[q]] for q in range(Q)]
    l1_in_hist = np.array([sid[tgt_np[q], 0] in set(sid[h_items[q], 0].tolist()) for q in range(Q)])
    l2_in_hist = np.array([(sid[tgt_np[q], 0], sid[tgt_np[q], 1]) in set(map(tuple, sid[h_items[q], :2].tolist()))
                           for q in range(Q)])
    same_l1_last = np.array([sid[tgt_np[q], 0] == sid[h_items[q][-1], 0] for q in range(Q)])
    repeat = np.array([x["repeat"] for x in info])
    n_today = np.array([x["n_today_before"] for x in info])
    n_prev = np.array([x["n_prev_total"] for x in info])
    tgt_lv = np.array([x["tgt_lv"] for x in info]).astype(bool)

    hit_g = (r_con >= 0) & (r_con < 50)
    hit_g10 = (r_con >= 0) & (r_con < 10)
    hit_f = (r_free >= 0) & (r_free < 50)
    hit_d = d_rank < 50
    res = {"config": vars(a), "n_test_all": n_all, "n": Q,
           "overall": {"gen_con_HR@10": float(hit_g10.mean()), "gen_con_HR@50": float(hit_g.mean()),
                       "gen_free_HR@50": float(hit_f.mean()),
                       "gen_free_beam50_HR@10": float(((r_free50 >= 0) & (r_free50 < 10)).mean()),
                       "gen_free_beam50_HR@50": float((r_free50 >= 0).mean()),
                       "target_in_pool": float(in_pool.mean()), "target_banned": float(banned_t.mean()),
                       "dot_HR@10": float((d_rank < 10).mean()),
                       "dot_HR@50": float(hit_d.mean()), "dot_HR@200": float((d_rank < 200).mean()),
                       "gen_con_HR@200": float(((r_con >= 0) & (r_con < 200)).mean())}}

    # 生成式（约束，HR@50）未命中的原因
    miss = ~hit_g
    cause = np.full(Q, "hit", dtype=object)
    cause[miss & ~in_pool] = "目标不在当天物料池"
    cause[miss & in_pool & banned_t] = "目标被已看屏蔽"
    rest = miss & in_pool & ~banned_t
    cause[rest & (lp_t > thr50_con)] = "搜索错误（目标分数够进前 50，被 beam 剪掉）"
    cause[rest & (lp_t <= thr50_con)] = "模型错误（目标分数排不进前 50）"
    res["gen_miss_cause"] = {c: round(float((cause == c).sum() / max(miss.sum(), 1)), 4)
                             for c in sorted(set(cause.tolist())) if c != "hit"}
    # 模型错误里，目标离第 50 名差多少（log P 差）
    me = cause == "模型错误（目标分数排不进前 50）"
    gap = (thr50_con - lp_t)[me]
    res["model_error_gap_quantiles"] = {f"p{q}": round(float(np.percentile(gap, q)), 3) for q in (10, 25, 50, 75, 90)}
    # 双塔名次分布
    res["dot_rank_quantiles"] = {f"p{q}": int(np.percentile(d_rank, q)) for q in (10, 25, 50, 75, 90)}
    # 第 1 层就排不进前 k 的比例（beam 再宽也难救）
    res["l1_rank_share"] = {f"<{k}": round(float((l1_rank < k).mean()), 4) for k in (1, 5, 20, 50, 200)}
    res["miss_l1_rank_share"] = {f"<{k}": round(float((l1_rank[me] < k).mean()), 4) for k in (1, 5, 20, 50)}

    def cut(edges, labels):
        return lambda v: [(lab, (v >= lo_) & (v < hi_)) for lab, lo_, hi_ in zip(labels, edges[:-1], edges[1:])]

    def boolean(t, f):
        return lambda v: [(t, v), (f, ~v)]

    tables = [
        bucket_table("物料发布了几天", cut([0, 1, 2, 4, 99], ["当天", "1 天", "2-3 天", "4 天以上"]), age, hit_g, hit_d, Q),
        bucket_table("目标当天总点击数", cut([0, 11, 101, 1001, 10001, 10 ** 9], ["1-10", "11-100", "101-1k", "1k-10k", ">10k"]),
                     day_clicks, hit_g, hit_d, Q),
        bucket_table("查询前实时点击数", cut([0, 1, 11, 101, 1001, 10 ** 9], ["0", "1-10", "11-100", "101-1k", ">1k"]),
                     rt, hit_g, hit_d, Q),
        bucket_table("是否重复点击", boolean("重复（之前点过）", "第一次点"), repeat, hit_g, hit_d, Q),
        bucket_table("SID 第 1 层是否在历史里", boolean("在历史兴趣簇内", "兴趣簇外（探索）"), l1_in_hist, hit_g, hit_d, Q),
        bucket_table("SID 前 2 层是否在历史里", boolean("前 2 层在历史里", "不在"), l2_in_hist, hit_g, hit_d, Q),
        bucket_table("与上一次点击同簇（第 1 层）", boolean("同簇", "不同簇"), same_l1_last, hit_g, hit_d, Q),
        bucket_table("当天目标前已点击数", cut([0, 1, 10, 50, 10 ** 9], ["0", "1-9", "10-49", "50+"]), n_today, hit_g, hit_d, Q),
        bucket_table("前几天累计点击数", cut([0, 1, 50, 200, 10 ** 9], ["0", "1-49", "50-199", "200+"]), n_prev, hit_g, hit_d, Q),
        bucket_table("目标是否长播", boolean("长播", "非长播"), tgt_lv, hit_g, hit_d, Q),
        bucket_table("小时", cut([0, 6, 12, 18, 24], ["0-5", "6-11", "12-17", "18-23"]), hour, hit_g, hit_d, Q),
    ]
    res["buckets"] = tables
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(a.out + ".npz", r_free=r_free, r_free50=r_free50, l1_rank=l1_rank, r_con=r_con, lp_t=lp_t, thr50_con=thr50_con, d_rank=d_rank,
                        banned_t=banned_t, in_pool=in_pool, age=age, day_clicks=day_clicks, rt=rt, repeat=repeat,
                        l1_in_hist=l1_in_hist, l2_in_hist=l2_in_hist, same_l1_last=same_l1_last, n_today=n_today,
                        n_prev=n_prev, tgt_lv=tgt_lv, hour=hour, users=ev.users, target=tgt_np)
    log("总体", json.dumps(res["overall"], ensure_ascii=False))
    log("生成式未命中原因", json.dumps(res["gen_miss_cause"], ensure_ascii=False))
    log("模型错误的 log P 差", res["model_error_gap_quantiles"], "双塔名次", res["dot_rank_quantiles"])
    for t in tables:
        log(f"== {t['name']}")
        for r in t["rows"]:
            log(f"   {r['bucket']:24s} 占比 {r['share']:.3f}  生成式 HR@50 {r['gen_HR@50']:.4f}  双塔 {r['dot_HR@50']:.4f}"
                f"  占未命中 {r['gen_miss_share']:.3f}")
    log("完成", f"{(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
