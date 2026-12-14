"""官方 TIGER 基线在我们同一测试集上的复现。

模型和输入格式照抄 KuaiRecV2 官方仓库 other_model/：
  T5 编码器-解码器（small：6+6 层，d_model 512，d_ff 1024，8 头，d_kv 64，ReLU，dropout 0.1）；
  输入 = [BOS] + 每个历史物料的 8 个 SID token + [SEP] ... + [EOS]（最多 50 个物料）；
  输出 = 目标物料的 8 个 SID token；评测用不加约束的 beam search（beam 50），按 SID 完全相等判命中。
协议和我们的 official_round 相同：第 t 天每个用户最后一次点击做测试、倒数第二次做验证，其余做训练；
历史 = 之前累积的点击 + 当天目标之前的点击，最多 50 个，少于 20 个的样本丢掉；按天流式，每天 1 轮。
测试集用 EvalSet.subset(seed 0) 抽同样的 3 万个查询，和我们的模型逐条对齐。

用法：python tiger_baseline.py --days 7,8 --size small --max-train 0 --out ../../results/tiger_small.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import T5Config, T5ForConditionalGeneration

import data as D
from decode import metrics
from train import DEV, log

PAD, BOS, EOS, SEP = 0, 1, 2, 3
OFF = 4
LEVELS, CODES = 8, 512
SIZES = {
    "tiny": dict(num_layers=4, num_decoder_layers=4, d_model=128, d_ff=1024, num_heads=6, d_kv=64),
    "small": dict(num_layers=6, num_decoder_layers=6, d_model=512, d_ff=1024, num_heads=8, d_kv=64),
}


def official_samples(hist: D.History, lg: D.DayLog, H=50, min_len=20):
    """训练样本（每个用户当天除最后两次点击以外的点击），返回 hist [N,H]（右侧 -1 填充）与 target [N]。"""
    seqs, pairs = [], []
    for ui, u in enumerate(lg.users.tolist()):
        it, _ = hist.day_clicks(lg, ui)
        n_new = len(it)
        if n_new < 3:
            continue
        prev = hist.clicks.get(u, np.empty(0, np.int32))[-H:]
        full = np.concatenate([prev, it])
        p = len(prev)
        si = len(seqs)
        seqs.append(full)
        for k in range(n_new - 2):
            tau = p + k
            if tau - max(0, tau - H) >= min_len:
                pairs.append((si, tau))
    return seqs, np.array(pairs, dtype=np.int64).reshape(-1, 2)


def materialize(seqs, pairs, H=50):
    N = len(pairs)
    hs = np.full((N, H), -1, dtype=np.int32)
    tg = np.zeros(N, dtype=np.int32)
    for n, (si, tau) in enumerate(pairs):
        s = seqs[si]
        h = s[max(0, tau - H): tau]
        hs[n, : len(h)] = h
        tg[n] = s[tau]
    return hs, tg


class Tok:
    def __init__(self, sid: np.ndarray):
        self.sid = torch.from_numpy(sid.astype(np.int64)).to(DEV)                 # [N,8]
        self.lvl = torch.arange(LEVELS, device=DEV) * CODES + OFF

    def inputs(self, hist):
        """hist [B,H]（右侧 -1 填充）-> input_ids [B, 2+9H]、attention_mask（右侧填充）。"""
        B, H = hist.shape
        valid = hist >= 0
        n = valid.sum(1)
        tok = self.sid[hist.clamp(min=0)] + self.lvl                                # [B,H,8]
        tok = torch.cat([tok, torch.full((B, H, 1), SEP, device=DEV)], -1)         # [B,H,9]
        tok = tok.masked_fill(~valid.unsqueeze(-1), PAD).view(B, H * 9)
        ids = torch.cat([torch.full((B, 1), BOS, device=DEV), tok, torch.full((B, 1), PAD, device=DEV)], 1)
        ids[torch.arange(B, device=DEV), 1 + 9 * n] = EOS
        L = 2 + 9 * int(n.max())
        ids = ids[:, :L]
        mask = (torch.arange(L, device=DEV).unsqueeze(0) <= (1 + 9 * n).unsqueeze(1)).long()
        return ids, mask

    def labels(self, tgt):
        return self.sid[tgt] + self.lvl

    def to_codes(self, seqs):
        """生成的 token [.., 8] -> 码 [.., 8]，不属于该层的 token 记为 -1。"""
        c = seqs - self.lvl
        return torch.where((c >= 0) & (c < CODES), c, torch.full_like(c, -1))


@torch.no_grad()
def evaluate(model, tok, ev: D.EvalSet, beam=50, bs=8):
    model.eval()
    ranks = []
    for lo in range(0, len(ev.target), bs):
        hi = min(lo + bs, len(ev.target))
        hist = torch.from_numpy(ev.hist[lo:hi]).to(DEV).long()
        ids, mask = tok.inputs(hist)
        out = model.generate(input_ids=ids, attention_mask=mask, num_beams=beam, num_return_sequences=beam,
                             max_length=LEVELS + 1, min_length=LEVELS + 1, do_sample=False, early_stopping=False)
        codes = tok.to_codes(out[:, 1: 1 + LEVELS].reshape(hi - lo, beam, LEVELS))
        tgt = tok.sid[torch.from_numpy(ev.target[lo:hi]).to(DEV).long()]
        eq = (codes == tgt.unsqueeze(1)).all(-1)
        r = torch.where(eq.any(1), eq.float().argmax(1), torch.full((hi - lo,), -1, device=DEV, dtype=torch.long))
        ranks.append(r)
    model.train()
    return torch.cat(ranks).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--days", default="7,8")
    ap.add_argument("--size", choices=list(SIZES), default="small")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--micro", type=int, default=64, help="显存放不下 256 时分成小批累积梯度")
    ap.add_argument("--lr", type=float, default=1e-4, help="官方 run.sh 用 1e-4")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--max-train", type=int, default=0, help="每天最多用多少训练样本（随机抽），0 为全部")
    ap.add_argument("--max-minutes", type=float, default=0, help="每天训练的时间上限（分钟），0 为不限")
    ap.add_argument("--eval-max", type=int, default=30000)
    ap.add_argument("--beam", type=int, default=50)
    ap.add_argument("--bench", type=int, default=0, help=">0：只跑这么多步，报告吞吐量")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default="")
    ap.add_argument("--dump-ranks", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    proc = Path(a.proc)
    items = D.load_items(proc)
    tok = Tok(items.sid)
    cfg = T5Config(vocab_size=OFF + LEVELS * CODES, pad_token_id=PAD, decoder_start_token_id=PAD, eos_token_id=EOS,
                   dropout_rate=0.1, feed_forward_proj="relu", n_positions=512, **SIZES[a.size])
    model = T5ForConditionalGeneration(cfg).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"TIGER-{a.size}：参数 {n_params / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    res = {"config": vars(a), "n_params": n_params, "rounds": []}
    hist = D.History()
    step = 0
    for d in [int(x) for x in a.days.split(",")]:
        lg = D.load_day(proc, d, items)
        seqs, pairs = official_samples(hist, lg)
        _, _, test = D.official_round(hist, lg)
        n_all = len(pairs)
        if 0 < a.max_train < n_all:
            pairs = pairs[np.sort(rng.choice(n_all, a.max_train, replace=False))]
        pairs = pairs[rng.permutation(len(pairs))]
        log(f"day{d}: 训练样本 {n_all:,}，用 {len(pairs):,}；测试 {len(test.target):,}")
        t0 = time.time()
        model.train()
        n_steps = math.ceil(len(pairs) / a.bs)
        done = 0
        CH = 200_000
        stop = False
        for c0 in range(0, len(pairs), CH):
            hs, tg = materialize(seqs, pairs[c0: c0 + CH])
            hs_t, tg_t = torch.from_numpy(hs).to(DEV).long(), torch.from_numpy(tg).to(DEV).long()
            for b0 in range(0, len(tg), a.bs):
                lr = a.lr * min(1.0, (step + 1) / a.warmup)
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.zero_grad(set_to_none=True)
                nb = len(tg_t[b0: b0 + a.bs])
                for m0 in range(b0, b0 + nb, a.micro):
                    m1 = min(m0 + a.micro, b0 + nb)
                    ids, mask = tok.inputs(hs_t[m0:m1])
                    lab = tok.labels(tg_t[m0:m1])
                    loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
                    (loss * (m1 - m0) / nb).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1; done += 1
                if done % 500 == 0 or done == a.bench:
                    el = time.time() - t0
                    log(f"  day{d} step {done}/{n_steps} loss {loss.item():.3f}  {done * a.bs / el:.0f} 样本/秒")
                if a.bench and done >= a.bench:
                    stop = True
                if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
                    log(f"  到时间上限，停在 {done}/{n_steps} 步")
                    stop = True
                if stop:
                    break
            if stop:
                break
        train_min = (time.time() - t0) / 60
        if a.bench:
            t1 = time.time()
            r = evaluate(model, tok, test.subset(512), a.beam)
            log(f"评测 512 条用时 {time.time() - t1:.1f}s")
            return
        t1 = time.time()
        ev = test.subset(a.eval_max)
        r = evaluate(model, tok, ev, a.beam)
        m = metrics(r, ks=(1, 5, 10, 20, 50))
        m.update({"day": d, "n_query": int(len(r)), "train_samples": int(len(pairs)), "train_steps": done,
                  "train_samples_seen": int(min(done * a.bs, len(pairs))), "train_min": round(train_min, 1),
                  "eval_min": round((time.time() - t1) / 60, 1)})
        log(f"day{d}：{json.dumps(m, ensure_ascii=False)}")
        res["rounds"].append(m)
        if a.dump_ranks:
            np.savez_compressed(f"{a.dump_ranks}_day{d}.npz", rank=r, users=ev.users, target=ev.target)
        hist.add_day(lg, items.day)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.save:
        torch.save(model.state_dict(), a.save)
    log("完成")


if __name__ == "__main__":
    main()
