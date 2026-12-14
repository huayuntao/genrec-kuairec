#!/bin/bash
# bad case 分析 + 多路召回融合粗排（第 6 章）。在 genrec/ 目录下运行，GPU 上按顺序跑。
set -e
R=${R:-/root/autodl-tmp/jobprep/recsys}
P=${P:-/root/autodl-tmp/venv/bin/python}
mkdir -p $R/results/badcase $R/results/rerank $R/logs

$P badcase.py --gen-ckpt $R/ckpt/off_gen_d512.pt --dot-ckpt $R/ckpt/off_dot_d512.pt \
    --out $R/results/badcase/off_d8 > $R/logs/badcase_off_d8.log 2>&1
$P badcase.py --protocol nextday --gen-ckpt $R/ckpt/nex_gen_d512.pt --dot-ckpt $R/ckpt/nex_dot_d512.pt \
    --out $R/results/badcase/nex_d8 > $R/logs/badcase_nex_d8.log 2>&1

# 官方协议：官方验证集训练粗排，第 8 天全部测试查询评测
$P rerank.py --protocol official --train-day 8 --train-gen off_gen_d512.pt --train-dot off_dot_d512.pt \
    --eval-day 8 --eval-gen off_gen_d512.pt --eval-dot off_dot_d512.pt --eval-n 0 \
    --out $R/results/rerank/off_d8_full > $R/logs/rerank_off_d8_full.log 2>&1

# 次日协议滚动：第 t 天训练粗排（召回模型只见过 t 之前），第 t+1 天评测
run() {
  $P rerank.py --protocol nextday --train-day $1 --train-gen $2 --train-dot $3 \
      --eval-day $4 --eval-gen $5 --eval-dot $6 --out $R/results/rerank/nex_d$1to$4 > $R/logs/rerank_nex_d$1to$4.log 2>&1
}
run 8 nex_gen_d512.pt nex_dot_d512.pt 9 inc_gen_d512_t8.pt inc_dot_d512_t8.pt
run 9 inc_gen_d512_t8.pt inc_dot_d512_t8.pt 10 inc_gen_d512_t9.pt inc_dot_d512_t9.pt
run 10 inc_gen_d512_t9.pt inc_dot_d512_t9.pt 11 inc_gen_d512_t10.pt inc_dot_d512_t10.pt
run 11 inc_gen_d512_t10.pt inc_dot_d512_t10.pt 12 inc_gen_d512_t11.pt inc_dot_d512_t11.pt
$P summarize_rerank.py --dir $R/results/rerank --pairs 8:9,9:10,10:11,11:12 --out $R/results/rerank/summary_nextday
