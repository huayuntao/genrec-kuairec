#!/usr/bin/env bash
# 精排多目标实验（第 8 天训练、第 9 天评测），单卡顺序执行。
# 用法（在 code/genrec 下）：bash ../scripts/run_rank.sh [等待的进程号]
cd "$(dirname "$0")/../genrec"
PY=/root/autodl-tmp/venv/bin/python
RS=../../results/rank
LG=../../logs
mkdir -p $RS
if [ -n "$1" ]; then
  while kill -0 "$1" 2>/dev/null; do sleep 60; done     # 等前一批 GPU 任务结束
fi

step() {
  local name=$1; shift
  echo "$(date +%H:%M:%S) 开始 $name"
  if "$@" > $LG/rank_$name.log 2>&1; then echo "$(date +%H:%M:%S) 完成 $name"; else echo "$(date +%H:%M:%S) 失败 $name"; fi
}

# 结构对比（等权）
step shared_eq $PY rank.py --arch shared --weighting equal --out $RS/shared_eq.json
step mmoe_eq   $PY rank.py --arch mmoe   --weighting equal --out $RS/mmoe_eq.json
step ple_eq    $PY rank.py --arch ple    --weighting equal --out $RS/ple_eq.json
# 损失加权
step ple_uw    $PY rank.py --arch ple --weighting uw       --out $RS/ple_uw.json
step ple_gn    $PY rank.py --arch ple --weighting gradnorm --out $RS/ple_gn.json
# ESMM
step ple_gn_esmm $PY rank.py --arch ple --weighting gradnorm --esmm --out $RS/ple_gn_esmm.json --save-scores $RS/ple_gn_esmm_scores.npz
# 消融：去掉目标注意力、去掉物料实时统计
step ple_gn_nodin $PY rank.py --arch ple --weighting gradnorm --no-din --out $RS/ple_gn_nodin.json
step ple_gn_nort  $PY rank.py --arch ple --weighting gradnorm --no-rt  --out $RS/ple_gn_nort.json
echo "$(date +%H:%M:%S) 全部结束"
