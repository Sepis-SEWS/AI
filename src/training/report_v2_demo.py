"""Build v2-16 Validation curves and summarize the research warning bands."""

import json

import joblib
from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from evaluate_frozen_v2 import CAND, OUT, logits
from run_adaptive_search import BASELINE, atomic_json


def reliability(labels, scores):
    indices = np.minimum((scores * 10).astype(int), 9)
    bins = []
    for i in range(10):
        mask = indices == i
        if mask.any():
            bins.append(dict(count=int(mask.sum()), mean_score=float(scores[mask].mean()),
                             positive_fraction=float(labels[mask].mean())))
    ece = sum(b["count"] * abs(b["mean_score"] - b["positive_fraction"]) for b in bins) / len(labels)
    return dict(bins=bins, ece=ece, brier=float(np.mean((scores - labels) ** 2)))


def operating_point(labels, predicted, ids, threshold):
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    return dict(threshold=threshold, tp=tp, fp=fp, fn=fn, tn=tn,
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                precision=tp / (tp + fp) if tp + fp else 0,
                positive_hours=tp + fp, patients_flagged=len(np.unique(ids[predicted])))


def main():
    plt.switch_backend("Agg")
    validation = json.loads((OUT / "validation.json").read_text())
    with np.load(BASELINE, allow_pickle=False) as data:
        ids, labels = data["patient_ids"].astype(str), data["labels"]
    raw = np.load(CAND / "scores.npy", allow_pickle=False)
    if raw.shape != labels.shape or not np.isclose(average_precision_score(labels, raw), validation["ap"]):
        raise ValueError("Saved scores do not reproduce the Validation result")
    calibrated = joblib.load(OUT / "calibrator.joblib").predict_proba(logits(raw))[:, 1]
    fpr, tpr, thresholds = roc_curve(labels, raw)
    feasible = np.flatnonzero((fpr <= 0.10) & np.isfinite(thresholds))
    warning = float(thresholds[feasible[np.argmax(tpr[feasible])]])
    alert = validation["threshold_raw"]
    warning_point = operating_point(labels, raw >= warning, ids, warning)
    alert_point = operating_point(labels, raw >= alert, ids, alert)
    precision, recall, _ = precision_recall_curve(labels, raw)
    sampled = np.unique(np.linspace(0, len(precision) - 1, min(len(precision), 2000), dtype=int))
    atomic_json(OUT / "pr_curve.json", {"precision": precision[sampled].tolist(),
                "recall": recall[sampled].tolist(), "ap": validation["ap"], "sampled_for_display": True})
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    ax.step(recall, precision, where="post", color="#1764a0", label=f"v2-16 · AP {validation['ap']:.3f}")
    ax.axhline(labels.mean(), linestyle="--", color="#62646a", label=f"Prevalence · {labels.mean():.2%}")
    for name, point, color in [("Warning", warning_point, "#a75e00"), ("Alert", alert_point, "#c5362d")]:
        ax.scatter(point["sensitivity"], point["precision"], color=color, zorder=3, label=name)
    ax.set(xlabel="Recall", ylabel="Precision", title="Validation precision–recall", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="upper right")
    fig.savefig(OUT / "pr_curve.png", dpi=160)
    plt.close(fig)
    atomic_json(OUT / "dashboard_metrics.json", dict(
        model="v2-16", split="validation",
        model_sha256=json.loads((OUT / "policy.json").read_text())["hashes"]["model"],
        rows=len(labels), positive_rate=float(labels.mean()), ap=validation["ap"],
        calibration=dict(raw=reliability(labels, raw), calibrated=reliability(labels, calibrated)),
        operating_points={
            "warning_or_higher": warning_point,
            "warning_only": operating_point(labels, (raw >= warning) & (raw < alert), ids, warning),
            "alert": alert_point,
            "assignment_warning_or_higher": operating_point(labels, raw >= .5, ids, .5),
            "assignment_alert": operating_point(labels, raw >= .75, ids, .75),
        },
    ))


if __name__ == "__main__":
    main()
