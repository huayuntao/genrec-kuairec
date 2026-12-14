"""召回延迟与前缀树开销（单卡 TITAN Xp，fp32）。

测的是一次请求从“拿到用户历史”到“返回候选”的时间：
  gen 无约束 / gen 池约束+已看屏蔽（beam 50 与 200） / 双塔暴力检索（物料向量预先算好）
批大小 1、8、32、128 各测若干次，报 p50 / p99 毫秒与每秒请求数。
另外报前缀树的构建时间与显存，对应“物料池每天（或每小时）更新一次要多久”。

用法：python latency.py --gen-ckpt ../../ckpt/nex_gen_d512.pt --dot-ckpt ../../ckpt/nex_dot_d512.pt --out ...
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import data as D
from decode import beam_search
from model import SeqRec
from train import DEV, Feats, banned_of, log, sync, user_states
from trie import SidTrie


def timeit(fn, reps, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        sync(); t = time.perf_counter()
        fn()
        sync(); ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return {"p50_ms": round(float(np.percentile(ts, 50)), 2), "p99_ms": round(float(np.percentile(ts, 99)), 2)}


def tensor_bytes(t):
    return t.numel() * t.element_size()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="/root/autodl-tmp/jobprep/recsys/data/proc")
    ap.add_argument("--gen-ckpt", required=True)
    ap.add_argument("--dot-ckpt", default="")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--day", type=int, default=8)
    ap.add_argument("--bss", default="1,8,32,128")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(6)
    proc = Path(a.proc)
    items = D.load_items(proc)
    feats = Feats(items)
    res = {"device": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"}

    # 前缀树：构建时间、显存
    pool_np = items.pool(a.day)
    sync(); t = time.perf_counter()
    trie = SidTrie(items.sid, pool_np, items.n, device=DEV)
    sync(); build = time.perf_counter() - t
    tb = sum(tensor_bytes(x) for x in trie.keys) + sum(tensor_bytes(x) for x in trie.count) + tensor_bytes(trie.path)
    res["trie"] = {"items": int(len(pool_np)), "build_s": round(build, 2), "MB": round(tb / 2**20, 1),
                   "nodes_per_level": [int(len(k)) for k in trie.keys]}
    log(f"前缀树：{res['trie']}")

    hist = D.History()
    hist.add_day(D.load_day(proc, a.day - 1, items))
    ev = D.nextday_eval(hist, D.load_day(proc, a.day, items)).subset(4096, seed=1)

    def load(path, head):
        m = SeqRec(a.d, a.layers, a.heads, 64, head, True, True, 0, True).to(DEV)
        m.load_state_dict(torch.load(path, map_location=DEV))
        return m.eval()

    gen = load(a.gen_ckpt, "gen")
    dot = load(a.dot_ckpt, "dot") if a.dot_ckpt else None
    pool = torch.from_numpy(pool_np.astype(np.int64)).to(DEV)
    pool_vec = None
    if dot is not None:
        with torch.no_grad():
            pool_vec = torch.cat([dot.item_vec(*feats.get(pool[i: i + 50_000]), pool[i: i + 50_000]).half()
                                  for i in range(0, len(pool), 50_000)])

    rows = []
    for bs in [int(x) for x in a.bss.split(",")]:
        reps = max(20, 400 // bs)

        def req(kind, B, lo=0):
            def f():
                with torch.no_grad():
                    if kind == "dot":
                        u = dot.user_vec(user_states(dot, feats, ev, lo, lo + bs))
                        best = None
                        for i in range(0, len(pool_vec), 1_000_000):
                            s = u @ pool_vec[i: i + 1_000_000].float().T
                            v, j = s.topk(B, dim=1)
                            j = j + i
                            if best is not None:
                                v = torch.cat([best[0], v], 1); j = torch.cat([best[1], j], 1)
                                o = v.topk(B, dim=1).indices
                                v, j = v.gather(1, o), j.gather(1, o)
                            best = (v, j)
                        return best
                    h = user_states(gen, feats, ev, lo, lo + bs)
                    if kind == "free":
                        return beam_search(gen, h, B)
                    brow, bitem = banned_of(ev, lo, lo + bs)
                    return beam_search(gen, h, B, trie, trie.banned_index(brow, bitem))
            return f

        kinds = [("gen_free", "free", 50), ("gen_free", "free", 200),
                 ("gen_pool+seen", "pool", 50), ("gen_pool+seen", "pool", 200)]
        if dot is not None:
            kinds += [("dot_bruteforce", "dot", 50), ("dot_bruteforce", "dot", 200)]
        for name, kind, B in kinds:
            r = timeit(req(kind, B), reps)
            r.update({"method": name, "beam_or_k": B, "batch": bs, "qps": round(bs * 1000 / r["p50_ms"], 1)})
            rows.append(r)
            log(f"  bs {bs:3d} {name:15s} K={B:3d}  p50 {r['p50_ms']:7.2f} ms  p99 {r['p99_ms']:7.2f} ms  "
                f"{r['qps']:8.1f} 请求/秒")
    res["latency"] = rows
    res["gpu_peak_MB"] = round(torch.cuda.max_memory_allocated() / 2**20) if DEV == "cuda" else None
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log("完成", a.out)


if __name__ == "__main__":
    main()
