#!/bin/bash
# 第五轮：长尾探针的测试集评测（官方协议第 8 天全部测试查询；取值在验证集上选定，见 README 6.7）
set -e
cd "$(dirname "$0")/../genrec"
R=/root/autodl-tmp/jobprep/recsys/results
L=/root/autodl-tmp/jobprep/recsys/logs
PY=/root/autodl-tmp/venv/bin/python
# a) 替换主召回：全层去偏 α=0.2
$PY tail_probe.py --day 8 --split test --n 0 --deb-from 1 --alphas 0,0.2 --expand "" \
    --out $R/tail/test_d8_a > $L/tail_probe_test_d8_a.log 2>&1
# b) 长尾通道：从第 3 层去偏 α=1.2；前缀展开：第 2 层前 200 个前缀
$PY tail_probe.py --day 8 --split test --n 0 --deb-from 3 --alphas 0,1.2 --expand 2:200 --max-size 150000 \
    --out $R/tail/test_d8_b > $L/tail_probe_test_d8_b.log 2>&1
$PY tail_union.py --v4 $R/rerank_v4/off_d8_full.npz --probe $R/tail/test_d8_a.npz $R/tail/test_d8_b.npz \
    --out $R/tail/union_d8.json > $L/tail_union_d8.log 2>&1
