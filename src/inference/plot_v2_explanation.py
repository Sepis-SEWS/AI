"""Plot TreeSHAP contributions for one frozen v2-16 prediction."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from predict_v2 import load_frozen_model, predict


VARIABLE_LABELS = {
    "Temp": "temperature", "Resp": "respiratory rate", "ICULOS": "time in ICU",
    "O2Sat": "oxygen saturation", "BaseExcess": "base excess", "HR": "heart rate",
}
STATS = {
    "latest": "Latest", "mean_24h": "24 h mean", "std_24h": "24 h std. dev.",
    "delta_24h": "24 h change", "mean": "Mean", "std": "Std. dev.",
}
CHANNELS = {
    "value": "", "observed": " measurement flag", "measurement_age": " measurement age",
    "never_observed": " never-measured flag",
}
TRENDS = {"delta_6h": "6 h change", "observed_6h": "6 h paired measurement flag",
          "count_6h": "6 h measurement count"}
PERSONAL = {
    "first_value": "First measurement", "first_age": "Time since first measurement",
    "delta_first": "Change from first measurement", "initial6_mean": "First 6 h mean",
    "delta_initial6": "Change from first 6 h mean", "initial6_count": "First 6 h measurement fraction",
    "personal_valid": "Measurement available flag",
}


def display_feature(name):
    if "__" in name:
        stat, variable = name.split("__")
        return f"{PERSONAL[stat]} · {VARIABLE_LABELS.get(variable, variable)}"
    parts = name.split(".")
    interval = ""
    if parts[0].startswith("hours_"):
        _, start, _, end = parts.pop(0).split("_")
        interval = f" · {abs(int(start))}–{abs(int(end))} h ago"
    stat, first, *rest = parts
    if not rest:
        return f"{STATS[stat]} {first.replace('_', ' ')}{interval}"
    second = rest[0]
    if first in TRENDS:
        return f"{STATS[stat]} {TRENDS[first]} · {VARIABLE_LABELS.get(second, second)}"
    return f"{STATS[stat]} {VARIABLE_LABELS.get(first, first)}{CHANNELS[second]}{interval}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.input_json.read_text(encoding="utf-8"))
    observations = data["observations"] if isinstance(data, dict) else data
    model, stats = load_frozen_model()
    result = predict(observations, model, stats, explain=True)
    explanation = result["explanation"]
    if not explanation["available"]:
        parser.error(f"TreeSHAP needs at least {result['minimum_records']} consecutive observations")

    ranked = sorted(explanation["features"], key=lambda item: abs(item["contribution"]), reverse=True)
    shown = ranked[:8]
    labels = [display_feature(item["name"]) for item in shown]
    labels.append(f"Other {len(ranked) - len(shown):,} features (net)")
    values = [item["contribution"] for item in shown]
    values.append(sum(item["contribution"] for item in ranked[len(shown):]))
    colors = ["#b03d36" if value > 0 else "#256795" for value in values[:-1]] + ["#687584"]

    fig, ax = plt.subplots(figsize=(10.5, 5.4), layout="constrained")
    bars = ax.barh(labels, values, color=colors)
    ax.bar_label(bars, labels=[f"{value:+.3f}" for value in values], padding=5, fontsize=10)
    ax.invert_yaxis()
    ax.axvline(0, color="#536170", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.margins(x=0.22)
    ax.set_xlabel("TreeSHAP contribution to raw prediction (log-odds)", labelpad=10)
    ax.set_title(
        f"v2-16 Personal XGBoost  |  ICU hour {observations[-1]['ICULOS']:g}\n"
        f"Raw score {result['risk_score']:.5f}  ·  "
        f"Base margin {explanation['base_value']:+.3f}  →  Predicted margin {explanation['raw_margin']:+.3f}",
        loc="left", pad=14,
    )
    fig.savefig(args.output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
