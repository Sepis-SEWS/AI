"""Export the frozen model's exact feature matrix by patient split."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from predict_v2 import ROOT, WINDOW, construct, feature_names, load_frozen_model
from run_adaptive_search import MANIFEST, endpoints, read_raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "validation"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output.suffix != ".parquet":
        parser.error("--output must be a .parquet path")
    patients = json.loads(MANIFEST.read_text())["split"][args.split][:args.limit]
    names = feature_names()
    model, stats = load_frozen_model(root=ROOT)
    schema = pa.schema([
        ("patient_id", pa.string()), ("ICULOS", pa.int32()), ("SepsisLabel", pa.int8()),
        *((name, pa.float32()) for name in names),
    ], metadata={b"split": args.split.encode(), b"model": b"v2-16"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".parquet.tmp", delete=False) as tmp:
        temporary_path = Path(tmp.name)
    rows = 0
    try:
        with pq.ParquetWriter(temporary_path, schema, compression="zstd") as writer:
            for offset in range(0, len(patients), 128):
                ids = patients[offset:offset + 128]
                raw, labels, offsets = read_raw(ids)
                selected, _ = endpoints(offsets)
                if not len(selected):
                    continue
                features = construct(raw, offsets, stats["median"], stats["scale"], "personal")
                if features.shape != (len(selected), model.n_features_in_):
                    raise ValueError("Frozen feature count or endpoint alignment changed")
                frame = pd.DataFrame(features, columns=names)
                frame.insert(0, "SepsisLabel", labels[selected])
                frame.insert(0, "ICULOS", raw[selected, -1])
                frame.insert(0, "patient_id", np.repeat(ids, np.maximum(np.diff(offsets) - WINDOW + 1, 0)))
                writer.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False))
                rows += len(frame)
        temporary_path.replace(args.output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"{args.split}: {rows:,} rows, {len(names):,} model features")


if __name__ == "__main__":
    main()
