#!/bin/bash
# 推广搜上线演练 C1（实时流异常）+ C2（分级降级）：同一批抽样请求上跑各场景（方案见 results/replay/DRILL.md）。
# 用法：bash scripts/run_drill.sh [场景名 ...]（默认全部；已有结果的跳过）
# 每步的进程号写进 logs/rerank_v6_py.pid，内存看门狗超阈值时只杀这一步。
set -e
R=${R:-/root/autodl-tmp/jobprep/recsys}
P=${P:-/root/autodl-tmp/venv/bin/python}
O=$R/results/replay/drill
L=$R/logs
mkdir -p $O $L
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $R/code/genrec
py() { local log=$1; shift; $P "$@" > $log 2>&1 & echo $! > $L/rerank_v6_py.pid; wait $!; }
RK=$R/results/replay/ranker_v6_d11.pt
EV="--eval-day 12 --eval-gen inc_gen_d512_t11.pt --eval-dot inc_dot_d512_t11.pt --ranker $RK"
SEL="--lags 1 --sample 20 --dense 490,545"          # 全天每 20 个请求取 1 个，最忙的时段（含中断和恢复）全取
declare -A ARGS=(
  [base]=""
  [outage]="--outage 493,523 --catchup 5"
  [dup5]="--dup 0.05"
  [drop5]="--drop 0.05"
  [deg1]="--degrade 1"
  [deg2]="--degrade 2"
)
ORDER="base outage dup5 drop5 deg1 deg2"
for s in ${@:-$ORDER}; do
  [ -f $O/$s.npz ] && continue
  echo "start $s $(TZ=Asia/Shanghai date '+%T')"
  py $L/drill_$s.log replay.py online $EV $SEL ${ARGS[$s]} --res $O/$s.npz
done
echo "DRILL_DONE $(TZ=Asia/Shanghai date '+%F %T')"
