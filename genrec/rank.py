"""精排：多目标排序模型（click / long_view / like / hate），第 t 天训练、第 t+1 天评测。

模型（物料侧同样不用 ID，SID 码嵌入 + 多模态向量）：
  输入   目标物料表示、对用户实时行为序列做目标注意力（DIN 式）的结果、序列均值、稠密特征、发布天数、小时
  结构   --arch shared（共享底座）/ mmoe / ple（单层 CGC：共享专家 + 每个任务自己的专家）
  损失   --weighting equal / uw（不确定性加权）/ gradnorm（按各任务在共享表示上的梯度范数和训练速度调权重）
  ESMM  --esmm：p(长播) = p(点击) · p(长播 | 点击)，在全部曝光上监督，避免只在点击样本上训练带来的样本选择偏差
评测：每个任务的 AUC 和 GAUC（按用户算 AUC，按曝光数加权，只算正负样本都有的用户）；
      多目标融合：每个用户把当天的曝光按 Σ α_k·log p_k 排序，看前 10 条的点击率 / 长播率 / 点赞率 / 不感兴趣率。

用法：python rank.py --train-day 8 --eval-day 9 --arch ple --weighting gradnorm --out ../results/rank/ple_gn.json
"""
import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data as D
from model import ItemEncoder
from train import DEV, Feats, log

TASKS = ["click", "lv", "like", "hate"]
RT_COLS = list(range(0, 12))          # 物料实时 / 昨日统计（--no-rt 时置零）


class RankDay:
    def __init__(self, path: Path, H: int):
        z = np.load(path)
        self.n = len(z["item"])
        self.item, self.labels, self.dense = z["item"], z["labels"], z["dense"]
        self.age, self.hour, self.uidx, self.users = z["age"], z["hour"], z["uidx"], z["users"]
        self.hist_start, self.hist_end = z["hist_start"], z["hist_end"]
        self.s_item = torch.from_numpy(z["s_item"]).to(DEV)
        self.s_lv = torch.from_numpy(z["s_lv"]).to(DEV)
        self.H = H

    def batch(self, idx: np.ndarray):
        g = lambda x, dt=None: torch.from_numpy(np.ascontiguousarray(x[idx])).to(DEV)
        st, en = g(self.hist_start), g(self.hist_end)
        pos = en.unsqueeze(1) - self.H + torch.arange(self.H, device=DEV)
        valid = pos >= st.unsqueeze(1)
        p = pos.clamp(min=0)
        hist = torch.where(valid, self.s_item[p].long(), torch.full_like(p, -1))
        hlv = torch.where(valid, self.s_lv[p].long(), torch.zeros_like(p))
        return {"item": g(self.item).long(), "dense": g(self.dense).float(), "age": g(self.age).long(),
                "hour": g(self.hour).long(), "hist": hist, "hlv": hlv, "y": g(self.labels).float()}


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, o), nn.ReLU())


class Ranker(nn.Module):
    def __init__(self, n_dense, d=64, arch="ple", n_exp=4, din=True, esmm=False, mean=None, std=None):
        super().__init__()
        self.arch, self.din, self.esmm = arch, din, esmm
        self.enc = ItemEncoder(d)
        self.lv = nn.Embedding(2, d)
        self.age = nn.Embedding(8, 8)
        self.hour = nn.Embedding(24, 8)
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.att = nn.Sequential(nn.Linear(4 * d, 64), nn.ReLU(), nn.Linear(64, 1))
        self.inp = mlp(3 * d + n_dense + 16, 256)        # 所有任务共享的第一层（GradNorm 在它的输出上量梯度）
        T = len(TASKS)
        if arch == "shared":
            self.bottom = mlp(256, 128)
        elif arch == "mmoe":
            self.experts = nn.ModuleList([mlp(256, 128) for _ in range(n_exp)])
            self.gates = nn.ModuleList([nn.Linear(256, n_exp) for _ in range(T)])
        elif arch == "ple":
            self.shared_exp = nn.ModuleList([mlp(256, 128) for _ in range(2)])
            self.task_exp = nn.ModuleList([mlp(256, 128) for _ in range(T)])
            self.gates = nn.ModuleList([nn.Linear(256, 3) for _ in range(T)])
        self.towers = nn.ModuleList([nn.Sequential(mlp(128, 64), nn.Linear(64, 1)) for _ in range(T)])

    def encode_items(self, feats, idx):
        sid, emb = feats.get(idx)
        return self.enc(sid, emb)

    def shared(self, feats, b):
        tgt = self.encode_items(feats, b["item"])                         # [B,d]
        mask = b["hist"] >= 0
        h = self.encode_items(feats, b["hist"]) + self.lv(b["hlv"])       # [B,H,d]
        m = mask.float().unsqueeze(-1)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        if self.din:
            t = tgt.unsqueeze(1).expand_as(h)
            a = self.att(torch.cat([h, t, h - t, h * t], -1)).squeeze(-1).masked_fill(~mask, -1e4)
            w = torch.softmax(a, 1) * mask.float()
            att = (w.unsqueeze(-1) * h).sum(1)
        else:
            att = torch.zeros_like(mean)
        dense = ((b["dense"] - self.mean) / self.std).clamp(-5, 5)    # 训练日某列近似常数时，防止评测日数值爆掉
        x = torch.cat([tgt, att, mean, dense, self.age(b["age"]), self.hour(b["hour"])], -1)
        return self.inp(x)

    def heads(self, z):
        if self.arch == "shared":
            reps = [self.bottom(z)] * len(TASKS)
        elif self.arch == "mmoe":
            E = torch.stack([e(z) for e in self.experts], 1)              # [B,E,128]
            reps = [(torch.softmax(g(z), -1).unsqueeze(-1) * E).sum(1) for g in self.gates]
        else:
            S = [e(z) for e in self.shared_exp]
            reps = []
            for k, g in enumerate(self.gates):
                E = torch.stack([self.task_exp[k](z)] + S, 1)
                reps.append((torch.softmax(g(z), -1).unsqueeze(-1) * E).sum(1))
        logits = torch.cat([t(r) for t, r in zip(self.towers, reps)], 1)   # [B,T]
        return logits

    def probs_and_losses(self, logits, y):
        """返回 p [B,T] 与每个任务的 BCE 损失 [T]。ESMM 时长播 = 点击 · 条件长播。"""
        if self.esmm:
            pc = torch.sigmoid(logits[:, 0])
            plv = (pc * torch.sigmoid(logits[:, 1])).clamp(1e-7, 1 - 1e-7)
            p = torch.cat([pc.unsqueeze(1), plv.unsqueeze(1), torch.sigmoid(logits[:, 2:])], 1)
            l_lv = F.binary_cross_entropy(plv, y[:, 1])
            others = F.binary_cross_entropy_with_logits(logits[:, [0, 2, 3]], y[:, [0, 2, 3]], reduction="none").mean(0)
            losses = torch.stack([others[0], l_lv, others[1], others[2]])
        else:
            p = torch.sigmoid(logits)
            losses = F.binary_cross_entropy_with_logits(logits, y, reduction="none").mean(0)
        return p, losses


def auc_gauc(user, score, y):
    """全局 AUC 与 GAUC（ties 按顺序名次处理，分数是连续值，影响可忽略）。"""
    def auc(s, t):
        o = np.argsort(s, kind="stable")
        r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
        npos = t.sum(); nneg = len(t) - npos
        return float((r[t == 1].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))
    res = {"AUC": auc(score, y)}
    o = np.lexsort((score, user))
    u, s_, t = user[o], score[o], y[o].astype(np.float64)
    starts = np.r_[0, np.nonzero(np.diff(u))[0] + 1]
    cnt = np.diff(np.r_[starts, len(u)])
    rank = np.arange(len(u)) - np.repeat(starts, cnt) + 1
    npos = np.add.reduceat(t, starts)
    sr = np.add.reduceat(rank * t, starts)
    nneg = cnt - npos
    ok = (npos > 0) & (nneg > 0)
    a = (sr[ok] - npos[ok] * (npos[ok] + 1) / 2) / (npos[ok] * nneg[ok])
    res["GAUC"] = float((a * cnt[ok]).sum() / cnt[ok].sum())
    res["GAUC_users"] = int(ok.sum())
    return res


def topk_rates(user, score, Y, k=10, min_n=20):
    """每个用户按 score 取前 k 条曝光，返回各标签在前 k 里的平均比例（只算曝光数 >= min_n 的用户）。"""
    o = np.lexsort((-score, user))
    u = user[o]
    starts = np.r_[0, np.nonzero(np.diff(u))[0] + 1]
    cnt = np.diff(np.r_[starts, len(u)])
    rank = np.arange(len(u)) - np.repeat(starts, cnt)
    okuser = np.repeat(cnt >= min_n, cnt)
    sel = (rank < k) & okuser
    return Y[o][sel].mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--rank-dir", default="/root/autodl-tmp/jobprep/recsys/data/rank")
    ap.add_argument("--train-day", type=int, default=8)
    ap.add_argument("--eval-day", type=int, default=9)
    ap.add_argument("--arch", choices=["shared", "mmoe", "ple"], default="ple")
    ap.add_argument("--weighting", choices=["equal", "uw", "gradnorm"], default="equal")
    ap.add_argument("--gn-alpha", type=float, default=1.5)
    ap.add_argument("--esmm", action="store_true")
    ap.add_argument("--no-din", action="store_true")
    ap.add_argument("--no-rt", action="store_true", help="去掉物料实时 / 昨日统计特征")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--H", type=int, default=50)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--train-max", type=int, default=0, help="只用前若干条训练样本（调试用）")
    ap.add_argument("--eval-users", type=int, default=30000, help="评测日抽多少用户（前 1/3 做调参集）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-scores", default="", help="把评测集的预测存成 npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(6)
    t0 = time.time()
    items = D.load_items(Path(a.proc))
    feats = Feats(items)
    rd = Path(a.rank_dir)
    tr = RankDay(rd / f"day{a.train_day}.npz", a.H)
    ev = RankDay(rd / f"day{a.eval_day}.npz", a.H)
    nd = tr.dense.shape[1]
    sample = tr.dense[np.random.default_rng(0).choice(tr.n, 500_000, replace=False)].astype(np.float32)
    mean, std = sample.mean(0), sample.std(0) + 1e-3
    if a.no_rt:
        for c in RT_COLS:
            tr.dense[:, c] = mean[c]; ev.dense[:, c] = mean[c]
    model = Ranker(nd, a.d, a.arch, din=not a.no_din, esmm=a.esmm, mean=mean, std=std).to(DEV)
    T = len(TASKS)
    log_s = torch.zeros(T, device=DEV, requires_grad=True)                  # 不确定性加权
    gn_w = torch.ones(T, device=DEV, requires_grad=True)                     # GradNorm 权重
    params = list(model.parameters()) + ([log_s] if a.weighting == "uw" else [])
    opt = torch.optim.Adam(params, lr=a.lr)
    opt_w = torch.optim.Adam([gn_w], lr=0.025)
    n_tr = tr.n if a.train_max <= 0 else min(tr.n, a.train_max)
    log(f"训练 day{a.train_day} {n_tr:,} 条，评测 day{a.eval_day}；参数 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M；"
        f"{vars(a)}")
    L0, ema, hist_w = None, None, []
    step = 0
    for ep in range(a.epochs):
        order = np.random.permutation(n_tr)
        steps = math.ceil(n_tr / a.bs)
        model.train()
        tl, tn = torch.zeros(T, device=DEV), 0
        for k in range(steps):
            b = tr.batch(np.sort(order[k * a.bs: (k + 1) * a.bs]))
            z = model.shared(feats, b)
            if a.weighting == "gradnorm":
                z_d = z.detach().requires_grad_(True)
                _, losses = model.probs_and_losses(model.heads(z_d), b["y"])
                # 每个任务在共享表示上的梯度范数（不建高阶图：G_k = w_k * ||dL_k/dz||）
                g = torch.stack([torch.autograd.grad(losses[i], z_d, retain_graph=True)[0].norm() for i in range(T)])
                # hate 正样本极少，单个 batch 的损失很抖：用滑动平均算训练速度，前 100 步只积累不调权重
                ld = losses.detach()
                ema = ld.clone() if ema is None else 0.98 * ema + 0.02 * ld
                if step == 100:
                    L0 = ema.clone()
                if L0 is not None:
                    r = (ema / L0) / (ema / L0).mean()
                    Gw = gn_w * g
                    target = (Gw.mean() * r ** a.gn_alpha).detach()
                    opt_w.zero_grad(); (Gw - target).abs().sum().backward(); opt_w.step()
                    with torch.no_grad():
                        gn_w.clamp_(min=0.05); gn_w.mul_(T / gn_w.sum())
                _, losses = model.probs_and_losses(model.heads(z), b["y"])
                loss = (gn_w.detach() * losses).sum()
            else:
                _, losses = model.probs_and_losses(model.heads(z), b["y"])
                if a.weighting == "uw":
                    loss = (torch.exp(-log_s) * losses + log_s).sum()
                else:
                    loss = losses.sum()
            lr = a.lr * min(1.0, (step + 1) / 300)
            for gp in opt.param_groups:
                gp["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            tl += losses.detach(); tn += 1
            if (k + 1) % 500 == 0 or k == steps - 1:
                w = gn_w.tolist() if a.weighting == "gradnorm" else (torch.exp(-log_s).tolist() if a.weighting == "uw" else [1] * T)
                hist_w.append([round(x, 4) for x in w])
                log(f"  ep{ep + 1} step {k + 1}/{steps} 损失 " + " ".join(f"{t} {x:.4f}" for t, x in zip(TASKS, (tl / tn).tolist()))
                    + " 权重 " + " ".join(f"{x:.3f}" for x in w) + f"（{time.time() - t0:.0f}s）")
                tl, tn = torch.zeros(T, device=DEV), 0
    train_min = (time.time() - t0) / 60

    # 评测：抽用户，前 1/3 做融合权重的调参集
    model.eval()
    rng = np.random.default_rng(0)
    us = rng.permutation(len(ev.users))[: a.eval_users]
    is_tune = np.zeros(len(ev.users), bool); is_tune[us[: len(us) // 3]] = True
    in_eval = np.zeros(len(ev.users), bool); in_eval[us] = True
    idx = np.nonzero(in_eval[ev.uidx])[0]
    P = []
    with torch.no_grad():
        for lo in range(0, len(idx), 16384):
            b = ev.batch(idx[lo: lo + 16384])
            p, _ = model.probs_and_losses(model.heads(model.shared(feats, b)), b["y"])
            P.append(p.cpu().numpy())
    P = np.concatenate(P)
    Y = ev.labels[idx].astype(np.float64)
    user = ev.uidx[idx]
    tune = is_tune[user]
    res = {"config": vars(a), "train_min": round(train_min, 2), "n_eval": int(len(idx)), "weights_trace": hist_w,
           "metrics": {}}
    for k, t in enumerate(TASKS):
        m = auc_gauc(user[~tune], P[~tune, k], Y[~tune, k])
        res["metrics"][t] = {kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in m.items()}
        log(f"  {t:6s} AUC {m['AUC']:.4f} GAUC {m['GAUC']:.4f}（{m['GAUC_users']:,} 用户）")
    # 多目标融合：Σ α_k log p_k，α_click = 1
    lp = np.log(np.clip(P, 1e-7, 1))
    grid = list(itertools.product([0, 0.5, 1, 2, 4], [0, 0.5, 1, 2, 4], [0, -0.5, -1, -2]))
    fus = {}
    for split, msk in (("tune", tune), ("test", ~tune)):
        u_, Y_, lp_ = user[msk], Y[msk], lp[msk]
        rows = {"random": Y_.mean(0).round(5).tolist()}
        for al, ak, ah in grid:
            s = lp_[:, 0] + al * lp_[:, 1] + ak * lp_[:, 2] + ah * lp_[:, 3]
            rows[f"lv{al}|like{ak}|hate{ah}"] = topk_rates(u_, s, Y_).round(5).tolist()
        for k, t in enumerate(TASKS):
            rows[f"only_{t}"] = topk_rates(u_, lp_[:, k] * (-1 if t == "hate" else 1), Y_).round(5).tolist()
        fus[split] = rows
    res["fusion@10"] = fus
    # 在调参集上：点击率不低于只按 pCTR 排序的 99%，长播率最高的融合权重
    base = fus["tune"]["lv0|like0|hate0"]
    ok = [k for k in fus["tune"] if "|" in k and fus["tune"][k][0] >= 0.99 * base[0]]
    pick_lv = max(ok, key=lambda k: fus["tune"][k][1])
    pick_like = max(ok, key=lambda k: fus["tune"][k][2])
    res["fusion_pick"] = {"pctr_only": fus["test"]["lv0|like0|hate0"], "max_lv": [pick_lv, fus["test"][pick_lv]],
                          "max_like": [pick_like, fus["test"][pick_like]], "random": fus["test"]["random"]}
    log(f"  融合@10（点击/长播/点赞/不感兴趣）随机 {fus['test']['random']}，只按 pCTR {fus['test']['lv0|like0|hate0']}，"
        f"长播优先 {pick_lv} {fus['test'][pick_lv]}，点赞优先 {pick_like} {fus['test'][pick_like]}")
    if a.save_scores:
        np.savez_compressed(a.save_scores, idx=idx, P=P.astype(np.float32))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    torch.save(model.state_dict(), str(Path(a.out).with_suffix(".pt")))     # 给召回 -> 精排的串联评测用
    log("完成", a.out, f"{(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
