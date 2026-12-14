#!/usr/bin/env bash
# 多天次日上线评测的整批任务（单卡顺序执行，某一步失败不影响后面的步骤）：
#   1) 第 8 天：用第 7 天训练的模型跑 online_eval（复现原结果 + 新增分析）
#   2) 生成式、双塔各自从第 7 天的模型出发，按天增量训练（每天 1 轮），存下每天的模型
#   3) 第 9～12 天：用前一天的增量模型跑 online_eval
# 用法（在 code/genrec 下）：bash ../scripts/run_online.sh
cd "$(dirname "$0")/../genrec"
PY=/root/autodl-tmp/venv/bin/python
CK=../../ckpt
RS=../../results
LG=../../logs
mkdir -p $RS/online $RS/ranks
M="--d 512 --layers 6 --heads 8"

step() {   # step 名称 命令...
  local name=$1; shift
  echo "$(date +%H:%M:%S) 开始 $name"
  if "$@" > $LG/$name.log 2>&1; then echo "$(date +%H:%M:%S) 完成 $name"; else echo "$(date +%H:%M:%S) 失败 $name（见 $LG/$name.log）"; fi
}

step online_d8 $PY online_eval.py --gen-ckpt $CK/nex_gen_d512.pt --dot-ckpt $CK/nex_dot_d512.pt \
  --train-day 7 --day 8 --out $RS/online/online_d8.json
for H in gen dot; do
  step inc_${H}_d512 $PY train.py --protocol nextday --head $H $M --epochs 1 --lr 5e-4 \
    --load $CK/nex_${H}_d512.pt --hist-days 7 --days 8,9,10,11,12 --eval-max 30000 --quota "" \
    --save-each "$CK/inc_${H}_d512_t{d}.pt" --dump-ranks $RS/ranks/inc_${H}_d512 --out $RS/inc_${H}_d512.json
done
for T in 8 9 10 11; do
  D=$((T + 1))
  step online_d$D $PY online_eval.py --gen-ckpt $CK/inc_gen_d512_t$T.pt --dot-ckpt $CK/inc_dot_d512_t$T.pt \
    --first-day 7 --train-day $T --day $D --out $RS/online/online_d$D.json
done
echo "$(date +%H:%M:%S) 全部结束"
