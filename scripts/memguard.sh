#!/bin/bash
# 内存看门狗：容器内存上限 15 GB（/sys/fs/cgroup/memory.max），进程内存（anon）顶到上限附近时内核会反复回收页缓存，
# 整台机器（包括 sshd）几乎卡死。这里每 3 秒看一次，anon 超过 LIMIT_MIB 就只杀掉当前这次 rerank.py
# （进程号来自 logs/rerank_v6_py.pid），让它按失败处理，给系统留出余量。用法：bash memguard.sh 12800
# 注意：阈值用 bash 的 64 位整数算。mawk 的 printf "%d" 超过 2^31-1 会被截断（之前因此把阈值算成了 2 GB）。
LIMIT_MIB=${1:-12800}
L=/root/autodl-tmp/jobprep/recsys/logs
lim=$(( LIMIT_MIB * 1048576 ))
echo "$(date +%T) 阈值 ${LIMIT_MIB} MiB = ${lim} 字节；容器上限 $(cat /sys/fs/cgroup/memory.max) 字节"
peak=0
while true; do
  a=$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat)
  (( a > peak )) && peak=$a
  if (( a > lim )) && [ -f $L/rerank_v6_py.pid ]; then
    pid=$(cat $L/rerank_v6_py.pid)
    if kill -0 $pid 2>/dev/null; then
      echo "$(date +%T) MEMGUARD anon $(( a / 1048576 )) MiB > ${LIMIT_MIB} MiB，杀掉 rerank.py $pid"
      kill -9 $pid
      echo $pid >> $L/rerank_v6_memguard_killed.txt
    fi
  fi
  (( $(date +%s) % 600 < 3 )) && echo "$(date +%T) anon 当前 $(( a / 1048576 )) MiB，峰值 $(( peak / 1048576 )) MiB"
  sleep 3
done
