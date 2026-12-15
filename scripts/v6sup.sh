#!/bin/bash
# 第六轮整批的看护：跑 run_rerank_v6.sh；失败就保存失败日志，按原因换参数从断点续跑，最多重试两次。
#   显存不够（CUDA out of memory）：召回和特征的批大小减半（--bs 64 --feat-bs 32），结果不变；
#   被内存看门狗杀掉：训练查询减到 8 万（官方协议的评测查询也减到 8 万），同一次运行里各组用同一批查询，组间比较仍成立。
L=/root/autodl-tmp/jobprep/recsys/logs
O=/root/autodl-tmp/jobprep/recsys/results/rerank_v6
cd /root/autodl-tmp/jobprep/recsys/code/genrec
EXTRA=""; OOM=""; SMALL=""
for attempt in 0 1 2; do
  echo "$(date +%T) 第 $attempt 次运行，EXTRA=\"$EXTRA\""
  if EXTRA="$EXTRA" bash ../scripts/run_rerank_v6.sh; then
    echo "$(date +%T) 整批成功"; echo 0 > $L/rerank_v6_final.done; exit 0
  fi
  [ $attempt = 2 ] && break
  oom=0; killed=0
  for f in $L/rerank_v6_off_d8_full.log $L/rerank_v6_nex_d*to*.log; do
    [ -f "$f" ] || continue
    case "$f" in *_fail*) continue;; esac
    b=$(basename $f .log); b=${b#rerank_v6_}
    [ -f $O/$b.json ] && continue
    grep -q "out of memory" $f && oom=1
    grep -q "Traceback" $f || killed=1
    mv $f ${f%.log}_fail$attempt.log
    echo "$(date +%T) $b 失败：显存不够=$oom，被杀=$killed"
  done
  # 参数按原因各设一次（不重复叠加）
  [ $oom = 1 ] && OOM="--bs 64 --feat-bs 32"
  if [ $killed = 1 ]; then
    SMALL="--train-n 80000"
    [ ! -f $O/off_d8_full.json ] && SMALL="$SMALL --eval-n 80000"
  fi
  EXTRA="$OOM $SMALL"
done
echo "$(date +%T) 重试两次仍失败"; echo 1 > $L/rerank_v6_final.done
