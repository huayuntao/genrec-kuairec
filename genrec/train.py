"""训练与评测入口。

协议：
  official：官方流式协议，逐天训练，当天每个用户最后一次点击做测试（同日留一）
  nextday ：次日上线协议，第 t 天训练，第 t+1 天评测（目标是用户当天第一次点击）

例：
  python train.py --protocol official --days 7,8 --head gen --out ../results/off_gen.json
  python train.py --protocol nextday  --days 7,8 --head gen --out ../results/nd_gen.json
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data as D
from decode import beam_search, dot_retrieve, hit_rank, metrics, quota_merge
from model import SeqRec
from trie import SidTrie

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Feats:
    """物料特征常驻 GPU。"""

    def __init__(self, items: D.Items):
        self.sid = torch.from_numpy(items.sid).to(DEV)            # int16 [N,8]
        self.emb = torch.from_numpy(items.emb).to(DEV)            # float16 [N,64]
        self.n = items.n

    def get(self, idx):
        i = idx.clamp(min=0).long()
        return self.sid[i], self.emb[i]


@torch.no_grad()
def pool_vectors(model, feats, pool, chunk: int = 50_000):
    """物料池的双塔向量（fp16）。先整块分配再逐段写入：用 torch.cat 拼接时峰值显存是两倍，
    第 12 天的池有 535 万个物料，512 维 fp16 一份就要 5.1 GB。"""
    out = None
    for i in range(0, len(pool), chunk):
        v = model.item_vec(*feats.get(pool[i: i + chunk]), pool[i: i + chunk]).half()
        if out is None:
            out = torch.empty((len(pool), v.shape[1]), dtype=torch.float16, device=v.device)
        out[i: i + len(v)] = v
    return out


def batch_hidden(model, feats, items_bl, lv_bl):
    mask = items_bl >= 0
    sid, emb = feats.get(items_bl)
    return model.encode(sid, emb, lv_bl, items_bl.long(), mask), mask


def train_windows(model, opt, feats, win: D.Windows, a, item_freq=None, pool=None, step0=0):
    W = len(win.items)
    order = np.random.permutation(W)
    model.train()
    steps = math.ceil(W / a.bs)
    t0, tot, n = time.time(), 0.0, 0
    for k in range(steps):
        sel = order[k * a.bs: (k + 1) * a.bs]
        it = torch.from_numpy(win.items[sel]).to(DEV)
        lv = torch.from_numpy(win.lv[sel]).to(DEV)
        tm = torch.from_numpy(win.tgt_mask[sel]).to(DEV)
        h, _ = batch_hidden(model, feats, it, lv)
        nxt = torch.cat([it[:, 1:], torch.full_like(it[:, :1], -1)], 1)
        tm = tm & (nxt >= 0)
        if a.head == "gen":
            tsid, _ = feats.get(nxt)
            per_level = model.gen_loss(h, tsid, tm)
            loss = per_level.mean()
        else:
            loss = dot_loss(model, feats, h, nxt, tm, item_freq, pool, a)
        lr = a.lr * min(1.0, (step0 + k + 1) / a.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item(); n += 1
        if (k + 1) % a.log_every == 0 or k == steps - 1:
            extra = ""
            if a.head == "gen":
                extra = " 各层 " + " ".join(f"{x:.2f}" for x in per_level.tolist())
            log(f"  step {k + 1}/{steps} loss {tot / n:.4f}{extra} ({(time.time() - t0) / (k + 1):.3f}s/step)")
            tot, n = 0.0, 0
    return step0 + steps


def dot_loss(model, feats, h, nxt, tm, item_freq, pool, a):
    """采样 softmax：批内目标 + 池内均匀负样本，logQ 纠偏。"""
    u = model.user_vec(h[tm])
    tgt = nxt[tm].long()
    if len(u) > a.dot_pos:
        sel = torch.randperm(len(u), device=DEV)[: a.dot_pos]
        u, tgt = u[sel], tgt[sel]
    neg = pool[torch.randint(len(pool), (a.dot_neg,), device=DEV)]
    cand = torch.cat([tgt, neg])
    sid, emb = feats.get(cand)
    v = model.item_vec(sid, emb, cand)
    logits = u @ v.T / a.temp
    q = item_freq[cand] * len(tgt) + a.dot_neg / len(pool)
    logits = logits - torch.log(q + 1e-12)
    # 同一物料出现多次时，只把对角线当正例，其余相同物料的位置屏蔽
    same = cand.unsqueeze(0) == tgt.unsqueeze(1)
    same[torch.arange(len(tgt)), torch.arange(len(tgt))] = False
    logits = logits.masked_fill(same, float("-inf"))
    return F.cross_entropy(logits, torch.arange(len(tgt), device=DEV))


@torch.no_grad()
def user_states(model, feats, ev: D.EvalSet, lo, hi, full=False):
    it = torch.from_numpy(ev.hist[lo:hi]).to(DEV)
    lv = torch.from_numpy(ev.hist_lv[lo:hi]).to(DEV)
    h, mask = batch_hidden(model, feats, it, lv)
    last = torch.from_numpy(ev.hist_len[lo:hi] - 1).to(DEV).long()
    hl = h[torch.arange(hi - lo, device=DEV), last]
    if full:
        # xattn 头需要整段历史；不用 xattn 时返回 None
        return (hl, h, ~mask) if getattr(model, "xattn", False) else (hl, None, None)
    return hl


def banned_of(ev: D.EvalSet, lo, hi):
    rows = np.repeat(np.arange(hi - lo), np.diff(ev.ban_ptr[lo: hi + 1]))
    items = ev.ban_items[ev.ban_ptr[lo]: ev.ban_ptr[hi]]
    return torch.from_numpy(rows).to(DEV).long(), torch.from_numpy(items.astype(np.int64)).to(DEV)


@torch.no_grad()
def evaluate(model, feats, items: D.Items, ev: D.EvalSet, day: int, a, pop=None, dump: str = "") -> dict:
    model.eval()
    pool_np = items.pool(day)
    fresh_np = pool_np[items.day[pool_np] == day]
    tgt_fresh = items.day[ev.target] == day
    tgt_codes_all = torch.from_numpy(items.sid[ev.target].astype(np.int64)).to(DEV)
    # 目标是否在“已看”屏蔽集合里（屏蔽会直接丢掉这类命中）
    tgt_banned = np.array([ev.target[q] in set(ev.ban_items[ev.ban_ptr[q]: ev.ban_ptr[q + 1]].tolist())
                           for q in range(min(len(ev.target), 5000))])
    res = {"n_query": int(len(ev.target)), "pool": int(len(pool_np)), "fresh_pool": int(len(fresh_np)),
           "target_fresh_rate": float(tgt_fresh.mean()), "target_in_seen_rate_sample": float(tgt_banned.mean())}
    log(f"  评测 day{day}: 查询 {res['n_query']:,}，池 {res['pool']:,}，新物料 {res['fresh_pool']:,}，"
        f"目标为新物料 {res['target_fresh_rate']:.3f}，目标曾曝光 {res['target_in_seen_rate_sample']:.4f}")
    variants = {}
    timing = {}

    def add(name, ranks, extra=None):
        variants.setdefault(name, {"ranks": [], "extra": {}})
        variants[name]["ranks"].append(ranks)
        for k, v in (extra or {}).items():
            variants[name]["extra"].setdefault(k, []).append(v)

    def tick(name, t):
        timing.setdefault(name, []).append(t)

    if pop is not None:
        pool_t = torch.from_numpy(pool_np.astype(np.int64)).to(DEV)
        for lo in range(0, len(ev.target), a.eval_bs):
            hi = min(lo + a.eval_bs, len(ev.target))
            ones = torch.ones(hi - lo, 1, device=DEV)
            idx, sc = dot_retrieve(ones, lambda i: pop[i].unsqueeze(1), pool_t, a.beam, *banned_of(ev, lo, hi))
            fr = (torch.from_numpy(items.day).to(DEV)[idx.clamp(min=0)] == day).float()
            add("pop", hit_rank(feats.sid[idx.clamp(min=0)].long(), sc, tgt_codes_all[lo:hi]).cpu().numpy(),
                {"fresh_share@50": fr[:, :50].mean().item()})
    if a.head == "gen":
        trie = SidTrie(items.sid, pool_np, items.n, device=DEV)
        ftrie = SidTrie(items.sid, fresh_np, items.n, device=DEV)
        Kq = a.beam
        for lo in range(0, len(ev.target), a.eval_bs):
            hi = min(lo + a.eval_bs, len(ev.target))
            h, mem, mm = user_states(model, feats, ev, lo, hi, full=True)
            tc = tgt_codes_all[lo:hi]
            brow, bitem = banned_of(ev, lo, hi)
            banned = trie.banned_index(brow, bitem)
            fbanned = ftrie.banned_index(brow, bitem)

            def run(name, **kw):
                sync(); t = time.time()
                out = beam_search(model, h, mem=mem, mem_mask=mm, **kw)
                sync(); tick(name, (time.time() - t) / (hi - lo))
                return out

            # 1) 无约束（与官方 TIGER 一致），beam=50 和 beam=a.beam
            c50, s50 = run("free_b50", B=50)
            add("free_b50", hit_rank(c50, s50, tc).cpu().numpy())
            c, s = run("free", B=Kq)
            leaf = trie.lookup(c.reshape(-1, 8)).view(c.shape[:2])
            # 预测是否是该用户看过的物料：看叶子节点是否被屏蔽（近似：叶子计数 - 屏蔽计数 <= 0）
            add("free", hit_rank(c, s, tc).cpu().numpy(),
                {"invalid@50": (leaf[:, :50] < 0).float().mean().item(),
                 "invalid@K": (leaf < 0).float().mean().item()})
            # 2) 物料池约束
            c, s = run("pool", B=Kq, trie=trie)
            add("pool", hit_rank(c, s, tc).cpu().numpy())
            # 3) 物料池 + 已看/负反馈屏蔽（beam 50 与官方同宽，beam Kq 给保量合并用）
            c50, s50 = run("pool+seen_b50", B=50, trie=trie, banned=banned)
            add("pool+seen_b50", hit_rank(c50, s50, tc).cpu().numpy())
            c, s = run("pool+seen", B=Kq, trie=trie, banned=banned)
            r = hit_rank(c, s, tc)
            fresh_share = _fresh_share(c, s, trie, items, day, pool_np)
            add("pool+seen", r.cpu().numpy(), {"fresh_share@50": fresh_share[0], "fresh_share@K": fresh_share[1]})
            # 4) 新内容保量：保量 beam 只在当天新物料里搜
            fc, fs = run("fresh_beam", B=a.quota_beam, trie=ftrie, banned=fbanned)
            for K in (50, Kq):
                for frac in a.quota:
                    q = int(round(K * frac))
                    mc, ms = quota_merge(c, s, fc, fs, K, q)
                    add(f"quota{frac:.2f}@{K}", hit_rank(mc, ms, tc).cpu().numpy())
    else:
        pool = torch.from_numpy(pool_np.astype(np.int64)).to(DEV)
        # 物料向量预先算好（fp16 存），检索时按块转回 fp32；对应线上“物料向量离线建索引”
        if DEV == "cuda":
            torch.cuda.empty_cache()
        pool_vec = pool_vectors(model, feats, pool)
        pos_of = torch.full((items.n,), -1, dtype=torch.long, device=DEV)
        pos_of[pool] = torch.arange(len(pool), device=DEV)

        def item_vec_fn(idx):
            return pool_vec[pos_of[idx]].float()

        for lo in range(0, len(ev.target), a.eval_bs):
            hi = min(lo + a.eval_bs, len(ev.target))
            u = model.user_vec(user_states(model, feats, ev, lo, hi))
            tgt = torch.from_numpy(ev.target[lo:hi].astype(np.int64)).to(DEV)
            for name, ban in (("pool", None), ("pool+seen", banned_of(ev, lo, hi))):
                sync(); t = time.time()
                idx, sc = dot_retrieve(u, item_vec_fn, pool, a.beam,
                                       *(ban if ban is not None else (None, None)))
                sync(); tick(name, (time.time() - t) / (hi - lo))
                # 点积头按物料判命中；为与 SID 口径一致，同 SID 也算命中
                pc = feats.sid[idx.clamp(min=0)].long()
                r = hit_rank(pc, sc, tgt_codes_all[lo:hi])
                fr = (torch.from_numpy(items.day).to(DEV)[idx.clamp(min=0)] == day).float()
                add(name, r.cpu().numpy(), {"fresh_share@50": fr[:, :50].mean().item(),
                                            "fresh_share@K": fr.mean().item()})
    if dump:
        Path(dump).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dump, tgt_fresh=tgt_fresh, users=ev.users,
                            **{k.replace("+", "_").replace("@", "_at"): np.concatenate(v["ranks"])
                               for k, v in variants.items()})
    for name, v in variants.items():
        ranks = np.concatenate(v["ranks"])
        m = metrics(ranks)
        m_f = metrics(ranks[tgt_fresh]) if tgt_fresh.any() else {}
        m_o = metrics(ranks[~tgt_fresh]) if (~tgt_fresh).any() else {}
        out = {k: round(float(x), 5) for k, x in m.items()}
        out["fresh_target"] = {k: round(float(x), 5) for k, x in m_f.items() if k in ("HR@50", "HR@200")}
        out["old_target"] = {k: round(float(x), 5) for k, x in m_o.items() if k in ("HR@50", "HR@200")}
        for k, xs in v["extra"].items():
            out[k] = round(float(np.mean(xs)), 5)
        if name in timing:
            out["ms_per_query"] = round(1000 * float(np.mean(timing[name])), 3)
        res[name] = out
        log(f"   {name:16s} HR@10 {out['HR@10']:.4f} HR@50 {out['HR@50']:.4f} HR@200 {out['HR@200']:.4f} "
            f"NDCG@10 {out['NDCG@10']:.4f} 新物料目标 HR@50 {out['fresh_target'].get('HR@50', 0):.4f} "
            + " ".join(f"{k} {v}" for k, v in out.items() if k.startswith(("invalid", "fresh_share", "ms_"))))
    for name in ("fresh_beam",):
        if name in timing:
            res[name + "_ms_per_query"] = round(1000 * float(np.mean(timing[name])), 3)
    return res


def _fresh_share(codes, scores, trie, items, day, pool_np):
    """前 50 / 前 K 里新物料（当天创建）的占比，按 SID 找回物料。"""
    leaf = trie.lookup(codes.reshape(-1, 8))
    if not hasattr(trie, "_leaf_fresh"):
        # 叶子是否含当天新物料
        p = trie.path[torch.from_numpy(pool_np.astype(np.int64)).to(DEV), 7]
        f = torch.from_numpy((items.day[pool_np] == day)).to(DEV)
        lf = torch.zeros(trie.n_nodes[7], dtype=torch.bool, device=DEV)
        lf[p[f]] = True
        trie._leaf_fresh = lf
    fr = torch.where(leaf >= 0, trie._leaf_fresh[leaf.clamp(min=0)], torch.zeros_like(leaf, dtype=torch.bool))
    fr = fr.view(codes.shape[:2]).float()
    valid = torch.isfinite(scores).float()
    return ((fr * valid)[:, :50].sum() / valid[:, :50].sum().clamp(min=1)).item(), \
           ((fr * valid).sum() / valid.sum().clamp(min=1)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--protocol", choices=["official", "nextday"], default="official")
    ap.add_argument("--days", default="7,8")
    ap.add_argument("--head", choices=["gen", "dot"], default="gen")
    ap.add_argument("--feat", default="sid,emb", help="sid、emb、id 的组合")
    ap.add_argument("--no-lv", action="store_true", help="输入不带长播标记")
    ap.add_argument("--xattn", action="store_true", help="生成头对历史序列做交叉注意力")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--S", type=int, default=32)
    ap.add_argument("--H", type=int, default=50)
    ap.add_argument("--min-len", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--beam", type=int, default=200)
    ap.add_argument("--quota", default="0.1,0.2,0.3")
    ap.add_argument("--quota-beam", type=int, default=100)
    ap.add_argument("--eval-bs", type=int, default=256)
    ap.add_argument("--eval-max", type=int, default=0, help="每次评测最多抽多少查询，0 为全部")
    ap.add_argument("--dot-pos", type=int, default=4096)
    ap.add_argument("--dot-neg", type=int, default=4096)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default="")
    ap.add_argument("--load", default="", help="载入已训练的模型")
    ap.add_argument("--eval-only", action="store_true", help="不训练，只评测（配合 --load）")
    ap.add_argument("--cold", action="store_true", help="次日协议下每天从头训练（只用当天数据），对照增量热启动")
    ap.add_argument("--hist-days", default="", help="先放进历史、但不训练的天（配合 --load 接着前面的模型往后训）")
    ap.add_argument("--save-each", default="", help="每天训练完存一次，路径模板里用 {d} 表示训练日")
    ap.add_argument("--dump-ranks", default="", help="逐查询名次存成 npz 的路径前缀，后面接 _day{d}.npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.quota = [float(x) for x in a.quota.split(",") if x]
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(6)

    proc = Path(a.proc)
    days = [int(x) for x in a.days.split(",")]
    items = D.load_items(proc)
    feats = Feats(items)
    feat = set(a.feat.split(","))
    def new_model():
        return SeqRec(a.d, a.layers, a.heads, a.L, a.head, "sid" in feat, "emb" in feat,
                      items.n if "id" in feat else 0, not a.no_lv, xattn=a.xattn).to(DEV)

    model = new_model()
    if a.load:
        model.load_state_dict(torch.load(a.load, map_location=DEV))
    n_params = sum(p.numel() for p in model.parameters())
    log(f"物料 {items.n:,}；模型参数 {n_params / 1e6:.2f}M；配置 {vars(a)}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    hist = D.History()
    for d in [int(x) for x in a.hist_days.split(",") if x]:
        hist.add_day(D.load_day(proc, d, items), items.day)
        log(f"历史预热：day{d}")
    results = {"config": vars(a), "n_params": n_params, "rounds": []}
    step = 0

    def pop_of(win):
        """热门分 = 训练目标里的点击次数（加一个极小的随机扰动打破并列）。"""
        nxt = win.items[:, 1:][win.tgt_mask[:, :-1]]
        c = np.bincount(nxt[nxt >= 0], minlength=items.n).astype(np.float32)
        c += np.random.default_rng(0).random(items.n).astype(np.float32) * 1e-3
        return torch.from_numpy(c).to(DEV)

    def freq_of(win):
        f = np.bincount(win.items[win.items >= 0], minlength=items.n).astype(np.float32)
        return torch.from_numpy(f / f.sum()).to(DEV)

    if a.protocol == "official":
        for d in days:
            lg = D.load_day(proc, d, items)
            t = time.time()
            win, val, test = D.official_round(hist, lg, a.H, a.min_len, a.L, a.S)
            log(f"day{d}: 窗口 {len(win.items):,}，训练目标 {int(win.tgt_mask.sum()):,}，验证 {len(val.target):,}，"
                f"测试 {len(test.target):,}（{time.time() - t:.0f}s）")
            pool = torch.from_numpy(items.pool(d).astype(np.int64)).to(DEV)
            fq = freq_of(win) if a.head == "dot" else None
            for ep in range(0 if a.eval_only else a.epochs):
                log(f" day{d} epoch {ep + 1}/{a.epochs}")
                step = train_windows(model, opt, feats, win, a, fq, pool, step)
            if a.eval_only and d != days[-1]:
                hist.add_day(lg, items.day)
                continue
            r = evaluate(model, feats, items, test.subset(a.eval_max), d, a, pop_of(win),
                         dump=f"{a.dump_ranks}_day{d}.npz" if a.dump_ranks else "")
            r["day"] = d
            results["rounds"].append(r)
            if a.save_each and not a.eval_only:
                torch.save(model.state_dict(), a.save_each.format(d=d))
            hist.add_day(lg, items.day)
            del lg
    else:
        logs = {}
        for i, d in enumerate(days[:-1]):
            lg = logs.pop(d, None) or D.load_day(proc, d, items)
            win = D.train_day(hist, lg, a.H, a.L, a.S)
            log(f"day{d}: 窗口 {len(win.items):,}，训练目标 {int(win.tgt_mask.sum()):,}")
            if a.cold and i > 0:
                torch.manual_seed(a.seed)
                model = new_model()
                opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
                step = 0
            t_train = time.time()
            pool = torch.from_numpy(items.pool(d).astype(np.int64)).to(DEV)
            fq = freq_of(win) if a.head == "dot" else None
            for ep in range(0 if a.eval_only else a.epochs):
                log(f" day{d} epoch {ep + 1}/{a.epochs}")
                step = train_windows(model, opt, feats, win, a, fq, pool, step)
            train_min = (time.time() - t_train) / 60
            if a.save_each and not a.eval_only:
                torch.save(model.state_dict(), a.save_each.format(d=d))
            hist.add_day(lg, items.day)
            nxt = days[i + 1]
            lg2 = D.load_day(proc, nxt, items)
            logs[nxt] = lg2
            ev = D.nextday_eval(hist, lg2, a.H, a.min_len)
            r = evaluate(model, feats, items, ev.subset(a.eval_max), nxt, a, pop_of(win),
                         dump=f"{a.dump_ranks}_day{nxt}.npz" if a.dump_ranks else "")
            r["train_day"], r["day"], r["train_min"] = d, nxt, round(train_min, 2)
            results["rounds"].append(r)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.save and not a.eval_only:
        torch.save(model.state_dict(), a.save)
    log("完成", a.out)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    main()
