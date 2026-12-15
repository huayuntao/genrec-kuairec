#!/bin/bash
# 第四轮（README 6.6）：五路召回（加实时 i2i）+ 跨天时间特征 + 零点不清零的实时热门。在 genrec/ 目录下运行，GPU 上按顺序跑。
# i2i 的取值（W=3、S=20、M=1000、tau=24h）在官方协议第 8 天验证集上选出（i2i_probe.py），是 rerank.py 的默认值。
set -e
R=${R:-/root/autodl-tmp/jobprep/recsys}
P=${P:-/root/autodl-tmp/venv/bin/python}
O=$R/results/rerank_v4
mkdir -p $O $R/logs

# 官方协议：官方验证集训练粗排，第 8 天全部测试查询评测
$P rerank.py --protocol official --train-day 8 --train-gen off_gen_d512.pt --train-dot off_dot_d512.pt \
    --eval-day 8 --eval-gen off_gen_d512.pt --eval-dot off_dot_d512.pt --eval-n 0 \
    --out $O/off_d8_full > $R/logs/rerank_v4_off_d8_full.log 2>&1

# 次日协议滚动：第 t 天训练粗排（召回模型只见过 t 之前），第 t+1 天评测
run() {
  $P rerank.py --protocol nextday --train-day $1 --train-gen $2 --train-dot $3 \
      --eval-day $4 --eval-gen $5 --eval-dot $6 --out $O/nex_d$1to$4 > $R/logs/rerank_v4_nex_d$1to$4.log 2>&1
}
run 8 nex_gen_d512.pt nex_dot_d512.pt 9 inc_gen_d512_t8.pt inc_dot_d512_t8.pt
run 9 inc_gen_d512_t8.pt inc_dot_d512_t8.pt 10 inc_gen_d512_t9.pt inc_dot_d512_t9.pt
run 10 inc_gen_d512_t9.pt inc_dot_d512_t9.pt 11 inc_gen_d512_t10.pt inc_dot_d512_t10.pt
run 11 inc_gen_d512_t10.pt inc_dot_d512_t10.pt 12 inc_gen_d512_t11.pt inc_dot_d512_t11.pt
$P summarize_rerank.py --dir $O --pairs 8:9,9:10,10:11,11:12 --out $O/summary_nextday > $R/logs/rerank_v4_summary.log 2>&1
