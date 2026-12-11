"""plot validation mae for the group models"""

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

RESULTS_DIR = Path(__file__).resolve().parent / "outputs" / "validation"
# the chart goes in figures/ (outputs/ is gitignored) so it can be committed
CHART_PATH = Path(__file__).resolve().parent / "figures" / "validation_mae.png"
MODELS = {
    "linear_regression": "Hourly linear regression",
    "random_forest": "Hourly random forest",
    "lstm": "LSTM",
    "cnn_lstm": "CNN-LSTM",
}


def save_validation_score(model_name, metrics):
    """save the latest validation mae for one model"""
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")
    mae = float(metrics["MAE"])
    if not math.isfinite(mae) or mae < 0:
        raise ValueError("Validation MAE must be finite and nonnegative")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {"model": model_name, "split": "validation", "mae_mph": mae}
    destination = RESULTS_DIR / f"{model_name}.json"
    # replace a complete result so plotting never reads a partial write
    with NamedTemporaryFile(mode="w", dir=RESULTS_DIR, suffix=".tmp", delete=False) as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
        temporary = Path(file.name)
    temporary.replace(destination)
    print(f"Saved validation score to {destination}")


def main():
    parser = argparse.ArgumentParser(description="Compare saved validation MAE in mph")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output", type=Path, default=CHART_PATH)
    args = parser.parse_args()

    names = []
    scores = []
    missing = []
    # use a fixed model order so repeated charts are easy to compare
    for model_name, label in MODELS.items():
        path = args.results_dir / f"{model_name}.json"
        if not path.exists():
            missing.append(label)
            continue
        try:
            result = json.loads(path.read_text())
            score = float(result["mae_mph"])
            if result["model"] != model_name or result["split"] != "validation":
                raise ValueError("Model name or split does not match")
            if not math.isfinite(score) or score < 0:
                raise ValueError("MAE must be finite and nonnegative")
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"Invalid result in {path}: {error}")
        names.append(label.replace("Hourly ", "Hourly\n"))
        scores.append(score)

    if not scores:
        parser.error("No validation scores found. Run the model scripts first.")
    if missing:
        print("Missing validation scores for " + ", ".join(missing))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    bars = ax.bar(names, scores, color="#377aa6", width=0.6)
    ax.bar_label(bars, fmt="%.4f", padding=5)
    ax.set_ylabel("Validation MAE (mph)")
    ax.set_title("Traffic forecasting validation MAE")
    # start at zero so bar heights represent the error fairly
    ax.set_ylim(0, max(max(scores) * 1.2, 1))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    if missing:
        fig.supxlabel("Pending results: " + ", ".join(missing), fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    plt.close(fig)
    print(f"Saved chart to {args.output}")


if __name__ == "__main__":
    main()
