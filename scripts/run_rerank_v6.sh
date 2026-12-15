#!/bin/bash
# 第六轮（README 6.8）：新视频不计先验点击的去偏主召回（gdb2）、内容 + 双塔排序的前缀展开（exp2）、所有候选的生成式分、保留原生成式。
# 取值在官方协议第 8 天验证集上选出（tail_probe.py、r6_probe.py），是 rerank.py 的默认值；同一次运行里也训练 v4、v5 作对照。
# 在 genrec/ 目录下运行，GPU 上按顺序跑；已有结果的组合跳过（可以断点续跑）。
# $EXTRA 里的参数会加到每次 rerank.py 上（自动重试时用：减小批大小或查询数）。
# 每次 rerank.py 的进程号写进 logs/rerank_v6_py.pid，给内存看门狗（scripts/memguard.sh）用。
set -e
R=${R:-/root/autodl-tmp/jobprep/recsys}
P=${P:-/root/autodl-tmp/venv/bin/python}
O=$R/results/rerank_v6
L=$R/logs
mkdir -p $O $L
# 减少显存碎片：后几天物料池更大，12 GB 显卡上碎片会导致分配失败
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

py() {   # py 日志 参数...：后台起 rerank.py、记下进程号、等它结束并返回它的退出码
  local log=$1; shift
  $P "$@" > $log 2>&1 &
  echo $! > $L/rerank_v6_py.pid
  wait $!
}

# 官方协议：官方验证集训练粗排，第 8 天全部测试查询评测
[ -f $O/off_d8_full.json ] || py $L/rerank_v6_off_d8_full.log rerank.py --protocol official --train-day 8 \
    --train-gen off_gen_d512.pt --train-dot off_dot_d512.pt --eval-day 8 --eval-gen off_gen_d512.pt --eval-dot off_dot_d512.pt \
    --eval-n 0 $EXTRA --out $O/off_d8_full

# 次日协议滚动：第 t 天训练粗排（召回模型只见过 t 之前），第 t+1 天评测
run() {
  [ -f $O/nex_d$1to$4.json ] && return 0
  py $L/rerank_v6_nex_d$1to$4.log rerank.py --protocol nextday --train-day $1 --train-gen $2 --train-dot $3 \
      --eval-day $4 --eval-gen $5 --eval-dot $6 $EXTRA --out $O/nex_d$1to$4
}
run 8 nex_gen_d512.pt nex_dot_d512.pt 9 inc_gen_d512_t8.pt inc_dot_d512_t8.pt
run 9 inc_gen_d512_t8.pt inc_dot_d512_t8.pt 10 inc_gen_d512_t9.pt inc_dot_d512_t9.pt
run 10 inc_gen_d512_t9.pt inc_dot_d512_t9.pt 11 inc_gen_d512_t10.pt inc_dot_d512_t10.pt
run 11 inc_gen_d512_t10.pt inc_dot_d512_t10.pt 12 inc_gen_d512_t11.pt inc_dot_d512_t11.pt
$P summarize_rerank.py --dir $O --pairs 8:9,9:10,10:11,11:12 --out $O/summary_nextday > $L/rerank_v6_summary.log 2>&1
