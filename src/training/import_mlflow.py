"""Restore saved v2 tuning results as explicitly retrospective MLflow runs."""

import argparse
import csv
import hashlib
import math
import os
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=ROOT / "mlruns")
    args = parser.parse_args()
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(args.store.resolve().as_uri())
    experiment = mlflow.set_experiment("SEWS saved tuning results")
    imported = mlflow.search_runs(experiment_ids=[experiment.experiment_id],
                                  max_results=50000, output_format="list")
    fingerprints = {run.data.tags.get("source_fingerprint") for run in imported}
    count = 0
    for leaderboard in sorted((ROOT / "reports").glob("*/leaderboard.csv")):
        trial_family = leaderboard.parent.name
        with leaderboard.open(newline="", encoding="utf-8") as source:
            for index, row in enumerate(csv.DictReader(source), 1):
                fingerprint = hashlib.sha256(repr((trial_family, row)).encode()).hexdigest()
                if fingerprint in fingerprints:
                    continue
                metrics = {}
                for key in ("inner_ap", "ap", "auroc", "val_ap", "val_auroc", "validation_ap",
                            "validation_auroc", "utility", "brier", "ece"):
                    try:
                        value = float(row.get(key) or "nan")
                    except ValueError:
                        continue
                    if math.isfinite(value):
                        metrics[key] = value
                with mlflow.start_run(run_name=f"{trial_family}/{row.get('id') or index}"):
                    mlflow.set_tags({
                        "source_fingerprint": fingerprint,
                        "source_report": str(leaderboard.relative_to(ROOT)),
                        "recording": "retrospective import from saved tuning reports",
                    })
                    mlflow.log_params({key: value for key, value in row.items() if key not in metrics})
                    mlflow.log_metrics(metrics)
                fingerprints.add(fingerprint)
                count += 1
    print(f"Imported {count} MLflow runs · {args.store.resolve()}")


if __name__ == "__main__":
    main()
