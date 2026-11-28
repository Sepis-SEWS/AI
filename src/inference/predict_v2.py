"""Read-only frozen v2-16 inference for SEWS research use, not clinical use."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "preprocessing"))
sys.path.insert(0, str(ROOT / "src" / "training"))
from run_adaptive_search import ALL
from run_history_feature_search import construct
from evaluate_frozen_v2 import logits

MODEL_FILE = "reports/tree_v2_16/final/d8767483601d3c60/model.joblib"
POLICY_FILE = "reports/final_v2/policy.json"
CALIBRATOR_FILE = "reports/final_v2/calibrator.joblib"
THRESHOLD = 0.10338947921991348
WINDOW = 24
MODEL_HASH = "8d29dd1360ef45d983a331294b701fb0d56f83e398396fff9078459028feb4ea"
CAL_HASH = "5f0132259e2fd57466effbbdf9dc27519d92eb8d93be43f23966e19d9d510ec9"

def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def load_frozen_model(root=ROOT):
    root = Path(root)
    policy = json.loads((root / POLICY_FILE).read_text(encoding="utf-8"))
    if (policy["hashes"]["model"] != MODEL_HASH
            or policy["calibrator_sha256"] != CAL_HASH
            or policy["threshold_raw"] != THRESHOLD
            or policy["first_23"] != "no alerts"):
        raise ValueError("Frozen policy mismatch")
    for file, expected in ((MODEL_FILE, MODEL_HASH), (CALIBRATOR_FILE, CAL_HASH)):
        if file_sha256(root / file) != expected:
            raise ValueError("Frozen artifact checksum mismatch: " + file)
    bundle = joblib.load(root / MODEL_FILE)
    if bundle["config"]["mode"] != "personal" or bundle["config"]["base"]["arch"] != "xgb":
        raise ValueError("Wrong model configuration")
    model = bundle["model"]
    model.set_params(device="cpu")
    med, scale = np.asarray(bundle["median"]), np.asarray(bundle["scale"])
    if med.shape != (len(ALL),) or scale.shape != med.shape or not np.isfinite(med).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid frozen preprocessing statistics")
    return model, {"median": med, "scale": scale, "calibrator": joblib.load(root / CALIBRATOR_FILE)}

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

def predict(observations, model, stats):
    raw = build_raw(observations)
    result = dict(status="insufficient_history", risk_score=None, alert=False,
                  score_threshold=THRESHOLD, records_received=len(raw),
                  minimum_records=WINDOW, calibrated_probability=None)
    if len(raw) < WINDOW:
        return result
    x = construct(raw, np.array([0, len(raw)], dtype=np.int64),
                  stats["median"], stats["scale"], "personal")
    if x.shape[1] != model.n_features_in_:
        raise ValueError("Frozen feature count mismatch")
    p = float(model.predict_proba(x[-1:])[:,1][0])
    q = float(stats["calibrator"].predict_proba(logits(np.array([p], dtype=np.float32)))[:,1][0])
    if not (0 <= p <= 1 and 0 <= q <= 1):
        raise ValueError("Invalid model output")
    result.update(status="scored", risk_score=p, alert=p >= THRESHOLD,
                  calibrated_probability=q)
    return result

def self_test(model, stats):
    # Synthetic contract smoke test only; no patient dataset reads.
    rows = [dict.fromkeys(ALL) for _ in range(30)]
    for i, row in enumerate(rows):
        row.update(ICULOS=i+1, HR=80+i, SBP=110, Age=60)
    assert predict(rows[:23], model, stats)["status"] == "insufficient_history"
    raw = build_raw(rows)
    x = construct(raw, np.array([0,len(raw)],dtype=np.int64), stats["median"], stats["scale"], "personal")
    reference = model.predict_proba(x)[:,1]
    for n in (24, 25, 30):
        result = predict(rows[:n], model, stats)
        assert result["status"] == "scored"
        assert np.isclose(result["risk_score"], reference[n-24], atol=2e-5, rtol=1e-4)
        assert result["alert"] == (result["risk_score"] >= THRESHOLD)
    for invalid in ([dict(rows[0], SepsisLabel=0)], [dict(rows[0], ICULOS=0)], [dict(rows[0], HR=float("inf"))]):
        try:
            build_raw(invalid)
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")
    print("SELF TEST OK: frozen hashes, history, missingness, prefix parity, alert, invalid input; NO TEST READ")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-json", type=Path)
    group.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    model, stats = load_frozen_model()
    if args.self_test:
        self_test(model, stats)
    else:
        data = json.loads(args.input_json.read_text(encoding="utf-8"))
        rows = data["observations"] if isinstance(data, dict) else data
        print(json.dumps(predict(rows, model, stats), allow_nan=False, indent=2))

if __name__ == "__main__":
    main()
