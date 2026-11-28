"""Read-only serving parity against archived Validation predictions (no Test)."""
from __future__ import annotations
import json
import numpy as np
from predict_v2 import (ROOT, ALL, MODEL_FILE, POLICY_FILE, load_frozen_model,
                        predict, file_sha256, THRESHOLD)
from run_adaptive_search import MANIFEST, BASELINE, read_raw

def main():
    policy = json.loads((ROOT / POLICY_FILE).read_text(encoding="utf-8"))
    if file_sha256(MANIFEST) != policy["hashes"]["manifest"]:
        raise ValueError("Locked manifest changed")
    groups = json.loads(MANIFEST.read_text(encoding="utf-8"))["split"]
    allowed = set(groups["validation"])
    forbidden = set(groups["test"]) | set(groups["train"])
    if allowed & forbidden:
        raise ValueError("Overlapping splits")
    model, stats = load_frozen_model()
    with np.load(BASELINE, allow_pickle=False) as archive:
        ids = archive["patient_ids"].astype(str)
        hours = archive["icul_os"]
    scores = np.load((ROOT / MODEL_FILE).with_name("scores.npy"), allow_pickle=False)
    if len(ids) != len(scores) or len(hours) != len(scores) or not set(ids).issubset(allowed):
        raise ValueError("Archived Validation alignment mismatch")
    patients = list(dict.fromkeys(ids.tolist()))[:12]
    if not patients:
        raise ValueError("No Validation records")
    count = 0
    max_diff = 0.0
    for pid in patients:
        raw, _, offsets = read_raw([pid])
        rows = [{name: float(v) if np.isfinite(v) else None
                 for name, v in zip(ALL, row)} for row in raw]
        ix = np.flatnonzero(ids == pid)
        if len(ix) != len(raw)-23 or not np.array_equal(hours[ix], raw[23:,-1]):
            raise ValueError("Archived patient timeline mismatch")
        if predict(rows[:23], model, stats)["status"] != "insufficient_history":
            raise AssertionError("Early history status mismatch")
        for n in sorted({24, (24+len(rows))//2, len(rows)}):
            expected = float(scores[ix[n-24]])
            result = predict(rows[:n], model, stats)
            actual = result["risk_score"]
            if not np.isclose(actual, expected, atol=2e-5, rtol=1e-4):
                raise AssertionError("Archived raw score mismatch")
            if result["alert"] != (actual >= THRESHOLD):
                raise AssertionError("Alert policy mismatch")
            count += 1
            max_diff = max(max_diff, abs(actual-expected))
    print(json.dumps(dict(status="PASS", validation_patients=len(patients),
                          checked_endpoints=count, max_abs_score_diff=max_diff,
                          training_performed=False, test_patients_evaluated=0), indent=2))

if __name__ == "__main__":
    main()
