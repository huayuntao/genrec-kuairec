#!/bin/bash
# 推广搜模拟上线：真实日志流式回放（方案见 results/replay/PROTOCOL.md）。在 GPU 上按顺序跑，已有结果的步骤跳过。
# 用法：bash scripts/run_replay.sh [train|offline|smoke|online|latency|compare|all]
# 每步的进程号写进 logs/rerank_v6_py.pid，内存看门狗（scripts/memguard.sh）超阈值时只杀这一步。
set -e
R=${R:-/root/autodl-tmp/jobprep/recsys}
P=${P:-/root/autodl-tmp/venv/bin/python}
O=$R/results/replay
L=$R/logs
mkdir -p $O $L
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $R/code/genrec
py() { local log=$1; shift; $P "$@" > $log 2>&1 & echo $! > $L/rerank_v6_py.pid; wait $!; }
RK=$O/ranker_v6_d11.pt
EV="--eval-day 12 --eval-gen inc_gen_d512_t11.pt --eval-dot inc_dot_d512_t11.pt --ranker $RK"
s=${1:-all}
if [ $s = train ] || [ $s = all ]; then
  [ -f $RK ] || py $L/replay_train.log replay.py train --train-day 11 --train-gen inc_gen_d512_t10.pt \
      --train-dot inc_dot_d512_t10.pt --ranker $RK
fi
if [ $s = offline ] || [ $s = all ]; then
  [ -f $O/offline_d12.npz ] || py $L/replay_offline.log replay.py offline $EV --res $O/offline_d12.npz
fi
if [ $s = smoke ]; then        # 前 2,000 个请求，检查一致性和耗时
  py $L/replay_smoke.log replay.py online $EV --limit 2000 --res $O/smoke_d12.npz
fi
if [ $s = online ] || [ $s = all ]; then
  [ -f $O/online_d12.npz ] || py $L/replay_online.log replay.py online $EV --res $O/online_d12.npz
fi
if [ $s = latency ] || [ $s = all ]; then
  [ -f $O/online_d12_mb1.npz ] || py $L/replay_latency.log replay.py online $EV --mb 1 --limit 2000 --lags 1 \
      --res $O/online_d12_mb1.npz
fi
if [ $s = compare ] || [ $s = all ]; then
  $P replay.py compare --eval-day 12 --res $O/offline_d12.npz,$O/online_d12.npz,$O/online_d12_mb1.npz \
      --report $O/report.md > $L/replay_compare.log 2>&1
fi
echo "REPLAY_DONE $s $(TZ=Asia/Shanghai date '+%F %T')"
