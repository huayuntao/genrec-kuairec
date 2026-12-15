#!/bin/bash
# 粗排容量与集成（README 6.8 末尾）：粗排容量 / 集成（只跑官方协议）：v5、v6、v6_big（512-256）各 3 个种子，并评测 3 个种子打分平均的集成
L=/root/autodl-tmp/jobprep/recsys/logs
O=/root/autodl-tmp/jobprep/recsys/results/rerank_b5
P=/root/autodl-tmp/venv/bin/python
cd /root/autodl-tmp/jobprep/recsys/code/genrec
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $O
setsid nohup bash ../scripts/memguard.sh 12800 > $L/rerank_b5_memguard.log 2>&1 < /dev/null &
echo $! > $L/rerank_b5_memguard.pid
ARGS="--protocol official --train-day 8 --train-gen off_gen_d512.pt --train-dot off_dot_d512.pt --eval-day 8 --eval-gen off_gen_d512.pt --eval-dot off_dot_d512.pt --groups v5,v6,v6_big --ens 1"
$P rerank.py $ARGS --train-n 2000 --eval-n 2000 --epochs 1 --out $O/smoke > $L/rerank_b5_smoke.log 2>&1 &
echo $! > $L/rerank_v6_py.pid; wait $! || { echo "冒烟失败"; kill $(cat $L/rerank_b5_memguard.pid); exit 1; }
rm -f $O/smoke.*
echo "$(TZ=Asia/Shanghai date +%T) 冒烟通过"
$P rerank.py $ARGS --eval-n 0 --out $O/off_d8_full > $L/rerank_b5_off_d8_full.log 2>&1 &
echo $! > $L/rerank_v6_py.pid; wait $!; code=$?
kill $(cat $L/rerank_b5_memguard.pid)
echo "$(TZ=Asia/Shanghai date +%T) B5_DONE code=$code"
