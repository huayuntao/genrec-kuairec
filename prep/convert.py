"""把 KuaiRecV2 的原始 TSV 转成紧凑格式。

物料：item_day{d}.tsv（sid_list, emb_vec, item_id, tag_list）
  -> items_day{d}.npz：item_id int32, sid int16[n,8], emb float16[n,64], day int8
交互：interaction_day{d}.tsv
  -> inter_day{d}.parquet（列类型压缩；保留原始行顺序）

用法：python convert.py --raw /autodl-fs/data/kuairecv2 --out DIR --item-days 1-8 --inter-days 7-8
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq


def days(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def split_numbers(col: pa.ChunkedArray, width: int, dtype) -> np.ndarray:
    lists = pc.split_pattern(col, ",")
    lens = pc.list_value_length(lists).to_numpy(zero_copy_only=False)
    bad = np.nonzero(lens != width)[0]
    if len(bad):
        raise ValueError(f"{len(bad)} rows do not have {width} values, e.g. row {bad[0]} len {lens[bad[0]]}")
    flat = pc.list_flatten(lists)
    vals = pc.cast(flat, pa.float32() if np.issubdtype(dtype, np.floating) else pa.int32())
    return vals.to_numpy(zero_copy_only=False).astype(dtype).reshape(-1, width)


def convert_items(raw: Path, out: Path, d: int):
    dst = out / f"items_day{d}.npz"
    if dst.exists():
        return
    t = time.time()
    tbl = pacsv.read_csv(
        raw / "item" / f"item_day{d}.tsv",
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(column_types={
            "sid_list": pa.string(), "emb_vec": pa.string(), "item_id": pa.float64(), "tag_list": pa.string()}),
        read_options=pacsv.ReadOptions(block_size=64 << 20),
    )
    item_f = tbl["item_id"].to_numpy()
    item_id = item_f.astype(np.int64)
    assert np.all(item_id == item_f) and item_id.max() < 2**31, "item_id 不是整数"
    sid = split_numbers(tbl["sid_list"], 8, np.int16)
    emb = split_numbers(tbl["emb_vec"], 64, np.float16)
    np.savez(dst, item_id=item_id.astype(np.int32), sid=sid, emb=emb,
             day=np.full(len(item_id), d, dtype=np.int8))
    print(f"items day{d}: {len(item_id):,} rows, sid max {sid.max()}, {time.time() - t:.0f}s", flush=True)


INTER_TYPES = {
    "time_ms": pa.int64(), "is_click": pa.int8(), "is_long_view": pa.int8(), "is_like": pa.int8(),
    "is_follow": pa.int8(), "is_forward": pa.int8(), "is_comment": pa.int8(), "is_hate": pa.int8(),
    "is_search": pa.int8(), "is_profile_enter": pa.int8(), "playtime_ms": pa.int64(), "duration_ms": pa.int64(),
    "device": pa.int32(), "item": pa.int64(), "user": pa.int64(),
}


def convert_inter(raw: Path, out: Path, d: int):
    dst = out / f"inter_day{d}.parquet"
    if dst.exists():
        return
    t = time.time()
    tbl = pacsv.read_csv(
        raw / "interactions" / f"interaction_day{d}.tsv",
        parse_options=pacsv.ParseOptions(delimiter="\t"),
        convert_options=pacsv.ConvertOptions(column_types=INTER_TYPES),
        read_options=pacsv.ReadOptions(block_size=64 << 20),
    )
    for c in ("item", "user"):
        assert pc.max(tbl[c]).as_py() < 2**31
    cols = {}
    for name in tbl.column_names:
        col = tbl[name]
        if name in ("item", "user", "device"):
            col = pc.cast(col, pa.int32())
        elif name in ("playtime_ms", "duration_ms"):
            col = pc.cast(pc.min_element_wise(col, pa.scalar(2**31 - 1, pa.int64())), pa.int32())
        cols[name] = col
    pq.write_table(pa.table(cols), dst, compression="zstd")
    print(f"inter day{d}: {tbl.num_rows:,} rows, {time.time() - t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/autodl-fs/data/kuairecv2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--item-days", default="1-8")
    ap.add_argument("--inter-days", default="7-8")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for d in days(a.item_days):
        convert_items(raw, out, d)
    for d in days(a.inter_days):
        convert_inter(raw, out, d)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    main()
