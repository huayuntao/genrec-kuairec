#!/bin/bash
# 推广搜上线演练 C4（模型日更失败）：第 12 天继续用旧的召回模型（t10 = 晚一天，t9 = 晚两天），其余和演练基线完全相同。
# 粗排模型不变（ranker_v6_d11）。请求抽样与 run_drill.sh 相同，结果和 drill/base.npz 逐请求配对比较（方案见 results/replay/DRILL.md）。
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
SEL="--lags 1 --sample 20 --dense 490,545"
for t in 10 9; do
  [ -f $O/stale_t$t.npz ] && continue
  echo "start stale_t$t $(TZ=Asia/Shanghai date '+%T')"
  py $L/drill_stale_t$t.log replay.py online --eval-day 12 --eval-gen inc_gen_d512_t$t.pt --eval-dot inc_dot_d512_t$t.pt \
     --ranker $RK $SEL --res $O/stale_t$t.npz
done
# 补充（11:25 加，看完 t10/t9 结果后）：只有生成式是旧的（t10），双塔仍是最新的（t11），区分是哪个模型过时导致的损失
if [ ! -f $O/stale_gen_t10.npz ]; then
  echo "start stale_gen_t10 $(TZ=Asia/Shanghai date '+%T')"
  py $L/drill_stale_gen_t10.log replay.py online --eval-day 12 --eval-gen inc_gen_d512_t10.pt --eval-dot inc_dot_d512_t11.pt \
     --ranker $RK $SEL --res $O/stale_gen_t10.npz
fi
echo "STALE_DONE $(TZ=Asia/Shanghai date '+%F %T')"
