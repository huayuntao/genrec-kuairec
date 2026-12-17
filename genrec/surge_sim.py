"""推广搜上线演练 C5：流量洪峰（离线排队仿真，CPU，方案见 results/replay/DRILL.md 的 C5 补充）。

到达时间：第 12 天全部请求的真实时间戳（online_d12.npz 的 qt），按 1/2/5 倍速压缩。
服务：单卡一个工作进程，空闲时把排队的请求一次取走（最多 128 个）合成一个微批。微批耗时 T(b) = c0 + c1·b，用两个实测点标定：
  单请求不合批 p50 243 ms（report.md 第 3 节）；满批每请求均摊 26.4 ms（演练基线：模型侧 10.8 + 实时 13.6 + 粗排 2.0）。
  降级档位 1（生成式不可用）每请求 15.1 ms（演练 deg1：1.9 + 12.8 + 0.4），c0 不变。
效果损失用 C2 的实测：档位 1 HR@50 −7.3%，只出热门 −38.7%（按请求平均，假设损失和请求无关）。
策略：
  P0 不设截止时间，先来先服务；
  P1 截止时间 1 秒：单批不超过截止时间的一半，积压时最老的请求直接返回实时热门（只出热门）；
  P2 在 P1 基础上，排队超过 128 个时这一批走档位 1（每个请求更便宜，同样时间里能处理更多）。
用法：python surge_sim.py <online_d12.npz> <输出.md>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

C1_FULL = (128 * 0.0264 - 0.243) / 127   # 两点标定：T(1) = 0.243 s，T(128) = 128 × 26.4 ms
C0 = 0.243 - C1_FULL
C1_DEG = 0.0151
LOSS = {"full": 0.0, "deg1": 0.073, "hot": 0.387}
MB = 128


def kmax(c1, deadline):
    """单批服务时间不超过截止时间的一半时，一批最多合多少个请求：这样任何请求“等待 + 服务”都不超过截止时间。"""
    return max(1, int((deadline / 2 - C0) // c1))


def simulate(arr, policy, deadline=1.0):
    """arr：到达时间（秒，升序）。返回每个请求的完成时刻、服务档位。
    P1/P2：单批服务时间不超过截止时间的一半，一批最多 kmax 个；积压超过 kmax 时把最老的分流到热门，只服务最新的 kmax 个，
    这样任何请求等待不超过一个批的时间，“等待 + 服务”不超过截止时间。
    （第一版按先来先服务处理，队首总是快过期，批越合越小，过载时吞吐塌掉，见 DRILL.md 的记录。）
    P2：积压超过全量一批能装下的 kmax 时，这一批走档位 1（每个请求更便宜，一批能装更多）。"""
    n = len(arr)
    done = np.full(n, np.nan)
    kind = np.empty(n, dtype=object)
    i = head = 0
    t = 0.0
    while head < n:
        if head == i:                                   # 队列空：等下一个请求到达
            t = max(t, arr[i])
        while i < n and arr[i] <= t:
            i += 1
        if policy == "P0":
            k, c1, tag = min(i - head, MB), C1_FULL, "full"
        else:
            deg = policy == "P2" and i - head > kmax(C1_FULL, deadline)
            c1, tag = (C1_DEG, "deg1") if deg else (C1_FULL, "full")
            km = kmax(c1, deadline)
            if i - head > km:                            # 积压超过一批：最老的那些反正赶不上，直接分流到热门，只服务最新的 km 个
                shed = i - head - km
                done[head: head + shed], kind[head: head + shed] = t, "hot"
                head += shed
            k = i - head
        t = t + C0 + c1 * k
        done[head: head + k], kind[head: head + k] = t, tag
        head += k
    return done, kind


def main(npz, out):
    qt = np.sort(np.load(npz)["qt"].astype(np.float64) / 1000.0)
    per_min = np.bincount((qt // 60).astype(int))
    L = ["# 推广搜上线演练 C5：流量洪峰（离线排队仿真）", "",
         "方案见 [DRILL.md](DRILL.md) 的 C5 补充。到达时间是第 12 天全部请求的真实时间戳（按倍速压缩），服务时间用实测数据标定，"
         "效果损失用 C2 的实测值；**这是排队仿真，不是在 GPU 上真的按倍速回放**。", "",
         f"- 请求 {len(qt):,} 个；原速下最忙的一分钟 {per_min.max():,} 个（{per_min.max() / 60:.1f} 个/秒）。",
         f"- 微批耗时 T(b) = {C0 * 1000:.0f} ms + {C1_FULL * 1000:.1f} ms × b（全量），降级档位 1 每请求 {C1_DEG * 1000:.1f} ms；"
         f"满批吞吐：全量 {MB / (C0 + C1_FULL * MB):.0f} 个/秒，档位 1 {MB / (C0 + C1_DEG * MB):.0f} 个/秒。", "",
         "| 倍速 | 策略 | 请求耗时 p50 / p99 / 最长（秒） | 超过 1 秒 | 走档位 1 | 只出热门 | 估算 HR@50 相对全量 |",
         "|---|---|---|---|---|---|---|"]
    for speed in (1, 2, 5):
        arr = qt / speed
        for pol, d, name in (("P0", 1.0, "不设截止时间"), ("P1", 1.0, "截止 1 秒，赶不上出热门"), ("P2", 1.0, "截止 1 秒 + 积压时降级"),
                             ("P1", 2.0, "截止 2 秒，赶不上出热门"), ("P2", 2.0, "截止 2 秒 + 积压时降级")):
            done, kind = simulate(arr, pol, d)
            lat = done - arr
            share = {k: float(np.mean(kind == k)) for k in LOSS}
            hr = -sum(share[k] * LOSS[k] for k in LOSS)
            p50, p99, mx = np.percentile(lat, 50), np.percentile(lat, 99), lat.max()
            L.append(f"| {speed}× | {name} | {p50:.2f} / {p99:.2f} / {mx:.1f} | {np.mean(lat > 1.0):.1%} | "
                     f"{share['deg1']:.1%} | {share['hot']:.1%} | {hr:+.1%} |")
    L += ["", f"- 截止时间 1 秒时，全量一批最多 {kmax(C1_FULL, 1.0)} 个（约 {kmax(C1_FULL, 1.0) / (C0 + C1_FULL * kmax(C1_FULL, 1.0)):.0f} 个/秒），"
          f"档位 1 一批最多 {kmax(C1_DEG, 1.0)} 个（约 {kmax(C1_DEG, 1.0) / (C0 + C1_DEG * kmax(C1_DEG, 1.0)):.0f} 个/秒）；"
          f"截止 2 秒时分别是 {kmax(C1_FULL, 2.0)} 个和 {kmax(C1_DEG, 2.0)} 个。延迟要求越紧，能合的批越小，吞吐越低。",
          "- 截止时间策略下，赶不上的请求在取批时就被分流到热门，所以“超过 1 秒”只在截止 2 秒的行里出现。",
          "- HR 估算假设降级和只出热门造成的损失与请求无关（直接乘 C2 的平均降幅），洪峰时段的用户和平时不同，这只是量级估计。"]
    Path(out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
