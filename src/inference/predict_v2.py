"""Read-only frozen v2-16 inference for SEWS research use, not clinical use."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile
import joblib
import numpy as np
from xgboost import DMatrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "preprocessing"))
sys.path.insert(0, str(ROOT / "src" / "training"))
from run_adaptive_search import ALL
from run_history_feature_search import construct, history_names
from run_ordered_feature_search import VITALS as SEGMENT_VARIABLES
from evaluate_frozen_v2 import logits

MODEL_FILE = "reports/tree_v2_16/final/d8767483601d3c60/model.joblib"
POLICY_FILE = "reports/final_v2/policy.json"
CALIBRATOR_FILE = "reports/final_v2/calibrator.joblib"
ARCHIVE_FILE = "dist/sews-v2-16-inference.zip"
THRESHOLD = 0.10338947921991348
WINDOW = 24
MODEL_HASH = "8d29dd1360ef45d983a331294b701fb0d56f83e398396fff9078459028feb4ea"
CAL_HASH = "5f0132259e2fd57466effbbdf9dc27519d92eb8d93be43f23966e19d9d510ec9"
EXPLANATION_SCALE = "XGBoost raw margin (log-odds)"

def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def load_frozen_model(root=ROOT):
    root = Path(root)
    paths = POLICY_FILE, MODEL_FILE, CALIBRATOR_FILE
    archive = root / ARCHIVE_FILE
    if archive.is_file():
        try:
            with ZipFile(archive) as package:
                policy_data, model_data, calibrator_data = (package.read(path) for path in paths)
        except (BadZipFile, KeyError) as error:
            raise ValueError("Invalid frozen inference ZIP") from error
    else:
        policy_data, model_data, calibrator_data = ((root / path).read_bytes() for path in paths)

    policy = json.loads(policy_data)
    if (policy["hashes"]["model"] != MODEL_HASH
            or policy["calibrator_sha256"] != CAL_HASH
            or policy["threshold_raw"] != THRESHOLD
            or policy["first_23"] != "no alerts"):
        raise ValueError("Frozen policy mismatch")
    for file, data, expected in ((MODEL_FILE, model_data, MODEL_HASH),
                                 (CALIBRATOR_FILE, calibrator_data, CAL_HASH)):
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Frozen artifact checksum mismatch: " + file)
    bundle = joblib.load(BytesIO(model_data))
    if bundle["config"]["mode"] != "personal" or bundle["config"]["base"]["arch"] != "xgb":
        raise ValueError("Wrong model configuration")
    model = bundle["model"]
    model.set_params(device="cpu")
    med, scale = np.asarray(bundle["median"]), np.asarray(bundle["scale"])
    if med.shape != (len(ALL),) or scale.shape != med.shape or not np.isfinite(med).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid frozen preprocessing statistics")
    return model, {"median": med, "scale": scale, "policy": policy,
                   "calibrator": joblib.load(BytesIO(calibrator_data))}

def build_raw(observations):
    if not isinstance(observations, list) or not observations:
        raise ValueError("Nonempty observations list required")
    raw = np.empty((len(observations), len(ALL)), dtype=np.float32)
    for i, row in enumerate(observations):
        if not isinstance(row, dict) or set(row) != set(ALL):
            raise ValueError("Each row must contain exactly the 40 original features; missing measurements use null")
        for j, name in enumerate(ALL):
            v = row[name]
            if v is None:
                raw[i,j] = np.nan
            elif type(v) in (int, float) and np.isfinite(v):
                raw[i,j] = v
                if not np.isfinite(raw[i,j]):
                    raise ValueError("Value exceeds float32 range")
            else:
                raise ValueError("Invalid observation: " + name)
    hours = raw[:, -1]
    if not np.isfinite(hours).all() or hours[0] < 1 or np.any(hours != np.floor(hours)) or np.any(np.diff(hours) != 1):
        raise ValueError("ICULOS must be contiguous positive integer hours")
    return raw

def feature_names():
    """Names in the order of transform, tabular, segments, and personal history."""
    channels = [f"{name}.{channel}" for name in ALL
                for channel in ("value", "observed", "measurement_age", "never_observed")]
    channels += [f"{channel}.{name}" for channel in ("delta_6h", "observed_6h", "count_6h")
                 for name in ALL]
    channels += ["shock_index", "shock_index_valid"]
    names = [f"{stat}.{channel}" for stat in ("latest", "mean_24h", "std_24h", "delta_24h")
             for channel in channels]
    segment_channels = [f"{name}.{channel}" for channel in ("value", "observed", "measurement_age")
                        for name in SEGMENT_VARIABLES]
    names += [f"hours_{start}_to_{start + 5}.{stat}.{channel}"
              for start in (-23, -17, -11, -5) for stat in ("mean", "std")
              for channel in segment_channels]
    names += history_names("personal")
    return names


def shap_values(model, rows):
    names = feature_names()
    if len(names) != rows.shape[1] or len(set(names)) != len(names):
        raise ValueError("TreeSHAP feature order mismatch")
    best_iteration = getattr(model, "best_iteration", None)
    iteration_range = (0, best_iteration + 1) if best_iteration is not None else (0, 0)
    contributions = model.get_booster().predict(
        DMatrix(rows), pred_contribs=True, iteration_range=iteration_range
    )
    margins = model.predict(rows, output_margin=True)
    if (contributions.shape != (len(rows), len(names) + 1) or not np.isfinite(contributions).all()
            or not np.allclose(contributions.sum(axis=1, dtype=np.float64), margins, atol=1e-4, rtol=1e-4)):
        raise ValueError("TreeSHAP contributions do not reproduce the prediction margin")
    return names, contributions, margins


def feature_context(name, endpoint_index):
    """Source variables and inclusive observation offsets for contextual evidence."""
    if "__" in name:
        stat, source = name.split("__")
        end = 5 - endpoint_index if stat in ("initial6_mean", "initial6_count") else 0
        return [source], None, end
    parts = name.split(".")
    start, end = -23, 0
    if parts[0].startswith("hours_"):
        _, start_text, _, end_text = parts.pop(0).split("_")
        start, end = int(start_text), int(end_text)
    elif parts[0] == "latest":
        if parts[-1] in ("value", "measurement_age", "never_observed"):
            start = None
        else:
            start = -6 if parts[1] in ("delta_6h", "observed_6h", "count_6h") else 0
    sources = [part for part in parts if part in ALL]
    if parts[-1] in ("shock_index", "shock_index_valid"):
        sources = ["HR", "SBP"]
    return sources, start, end


def tree_shap(model, row):
    names, contributions, margins = shap_values(model, row)
    return {
        "available": True,
        "base_value": float(contributions[0, -1]),
        "raw_margin": float(margins[0]),
        "features": [
            {"name": name, "value": float(value), "contribution": float(contribution)}
            for name, value, contribution in zip(names, row[0], contributions[0, :-1])
        ],
    }


def result_at(count, score=None, calibrated=None):
    return dict(status="insufficient_history" if score is None else "scored",
                risk_score=score, alert=score is not None and score >= THRESHOLD,
                score_threshold=THRESHOLD, records_received=count,
                minimum_records=WINDOW, calibrated_probability=calibrated)


def explanation_metadata():
    return dict(available=False, method="TreeSHAP", model_version=f"v2-16:{MODEL_HASH}",
                output_scale=EXPLANATION_SCALE, features=[], unavailable_reason="insufficient_history")


def model_rows(raw, model, stats):
    x = construct(raw, np.array([0, len(raw)], dtype=np.int64),
                  stats["median"], stats["scale"], "personal")
    if x.shape[1] != model.n_features_in_:
        raise ValueError("Frozen feature count mismatch")
    return x


def score_rows(x, model, stats):
    p = model.predict_proba(x)[:, 1]
    q = stats["calibrator"].predict_proba(logits(p))[:, 1]
    if not ((0 <= p) & (p <= 1) & (0 <= q) & (q <= 1)).all():
        raise ValueError("Invalid model output")
    return p, q


def predict(observations, model, stats, *, explain=False):
    raw = build_raw(observations)
    result = result_at(len(raw))
    if len(raw) >= WINDOW:
        x = model_rows(raw, model, stats)[-1:]
        p, q = score_rows(x, model, stats)
        result = result_at(len(raw), float(p[0]), float(q[0]))
    if explain:
        result["explanation"] = explanation_metadata()
        if result["status"] == "scored":
            result["explanation"].update(tree_shap(model, x), unavailable_reason=None)
    return result


def predict_timeline(observations, model, stats, *, start=0):
    """Score new causal endpoints in order, retaining compact attributions for storage."""
    raw = build_raw(observations)
    for index in range(start, min(len(raw), WINDOW - 1)):
        yield dict(result_at(index + 1), explanation=explanation_metadata())
    first = max(start, WINDOW - 1)
    if first >= len(raw):
        return
    rows = model_rows(raw, model, stats)[first - (WINDOW - 1):]
    for offset in range(0, len(rows), 128):
        batch = rows[offset:offset + 128]
        scores, calibrated = score_rows(batch, model, stats)
        names, contributions, margins = shap_values(model, batch)
        for index, (p, q, values, margin) in enumerate(zip(scores, calibrated, contributions, margins)):
            endpoint_index = first + offset + index
            ranked = np.argsort(-np.abs(values[:-1]), kind="stable")
            features = []
            for column in ranked[:8]:
                if values[column] == 0:
                    break
                name = names[column]
                sources, window_start, window_end = feature_context(name, endpoint_index)
                features.append(dict(name=name, contribution=float(values[column]),
                                     sources=sources, window_start=window_start, window_end=window_end))
            explanation = explanation_metadata()
            explanation.update(available=True, unavailable_reason=None, raw_margin=float(margin),
                               base_value=float(values[-1]), features=features,
                               other_contribution=math.fsum(values[ranked[8:]]))
            yield dict(result_at(endpoint_index + 1, float(p), float(q)), explanation=explanation)

def self_test(model, stats):
    # Synthetic contract smoke test only; no patient dataset reads.
    rows = [dict.fromkeys(ALL) for _ in range(30)]
    for i, row in enumerate(rows):
        row.update(ICULOS=i+1, HR=80+i, SBP=110, Age=60)
    assert predict(rows[:23], model, stats)["status"] == "insufficient_history"
    assert predict(rows[:23], model, stats, explain=True)["explanation"]["unavailable_reason"] == "insufficient_history"
    raw = build_raw(rows)
    x = construct(raw, np.array([0,len(raw)],dtype=np.int64), stats["median"], stats["scale"], "personal")
    reference = model.predict_proba(x)[:,1]
    timeline = list(predict_timeline(rows, model, stats, start=22))
    assert len(timeline) == len(rows) - 22
    assert not timeline[0]["explanation"]["available"]
    for n in (24, 25, 30):
        result = predict(rows[:n], model, stats)
        assert result["status"] == "scored"
        assert np.isclose(result["risk_score"], reference[n-24], atol=2e-5, rtol=1e-4)
        assert result["alert"] == (result["risk_score"] >= THRESHOLD)
        explained = predict(rows[:n], model, stats, explain=True)
        explanation = explained.pop("explanation")
        assert explained == result
        assert len(explanation["features"]) == x.shape[1]
        assert np.isclose(1 / (1 + np.exp(-explanation["raw_margin"])), result["risk_score"])
        stored = timeline[n - 23]
        assert np.isclose(stored["risk_score"], result["risk_score"], atol=1e-6)
        assert stored["alert"] == result["alert"]
        per_feature = {feature["name"]: feature["contribution"] for feature in explanation["features"]}
        for feature in stored["explanation"]["features"]:
            assert np.isclose(feature["contribution"], per_feature[feature["name"]], atol=1e-5)
    for invalid in ([dict(rows[0], SepsisLabel=0)], [dict(rows[0], ICULOS=0)], [dict(rows[0], HR=float("inf"))]):
        try:
            build_raw(invalid)
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")
    print("SELF TEST OK: frozen hashes, history, missingness, prefix parity, alert, TreeSHAP, invalid input; NO TEST READ")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-json", type=Path)
    group.add_argument("--self-test", action="store_true")
    parser.add_argument("--explain", action="store_true", help="Include TreeSHAP for --input-json")
    args = parser.parse_args()
    if args.explain and args.input_json is None:
        parser.error("--explain requires --input-json")
    model, stats = load_frozen_model()
    if args.self_test:
        self_test(model, stats)
    else:
        data = json.loads(args.input_json.read_text(encoding="utf-8"))
        rows = data["observations"] if isinstance(data, dict) else data
        print(json.dumps(predict(rows, model, stats, explain=args.explain), allow_nan=False, indent=2))

if __name__ == "__main__":
    main()
