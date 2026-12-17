#!/bin/bash
# 推广搜上线演练第二批：C6 刷量污染实时热门、C3 短历史用户（方案见 results/replay/DRILL.md）。
# C6 和 C1/C2 是同一批抽样请求（结果放 drill/，和 drill/base.npz 配对）；C3 是另一批请求（放 drill/cold/）。
# 用法：bash scripts/run_drill2.sh [场景名 ...]（默认全部；已有结果的跳过）
set -e
R=${R:-/root/autodl-tmp/jobprep/recsys}
P=${P:-/root/autodl-tmp/venv/bin/python}
O=$R/results/replay/drill
L=$R/logs
mkdir -p $O/cold $L
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $R/code/genrec
py() { local log=$1; shift; $P "$@" > $log 2>&1 & echo $! > $L/rerank_v6_py.pid; wait $!; }
RK=$R/results/replay/ranker_v6_d11.pt
EV="--eval-day 12 --eval-gen inc_gen_d512_t11.pt --eval-dot inc_dot_d512_t11.pt --ranker $RK"
SEL="--lags 1 --sample 20 --dense 490,545"
declare -A ARGS=(
  [bots]="$SEL --bots 10,20,20"
  [bots_guard]="$SEL --bots 10,20,20 --guard 15"
  [guard]="$SEL --guard 15"
  [bots_stealth]="$SEL --bots 50,20,4"   # 没开防护，总点击量和 bots 一样，结果也就一样，什么都没验证；留着说明，真正要看的是下一行
  [bots_stealth_guard]="$SEL --bots 50,20,4 --guard 15"
  [cold/base]="--lags 1 --users cold"
  [cold/deg2]="--lags 1 --users cold --degrade 2"
)
ORDER="bots bots_guard guard bots_stealth_guard cold/base cold/deg2"
for s in ${@:-$ORDER}; do
  [ -f $O/$s.npz ] && continue
  echo "start $s $(TZ=Asia/Shanghai date '+%T')"
  py $L/drill2_${s//\//_}.log replay.py online $EV ${ARGS[$s]} --res $O/$s.npz
done
echo "DRILL2_DONE $(TZ=Asia/Shanghai date '+%F %T')"
