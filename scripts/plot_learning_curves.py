"""Plot latest dataset benchmark learning curves."""

from __future__ import annotations

import csv
import json
from pathlib import Path


DEFAULT_OUTPUT_DIR = Path("outputs/learning_curves")
DEFAULT_ASSET_DIR = Path("docs/assets")


def find_latest_comparison(output_dir: Path = DEFAULT_OUTPUT_DIR) -> Path:
    files = sorted(output_dir.glob("learning_curve_comparison_*.json"))
    if not files:
        raise FileNotFoundError(f"no learning curve comparison JSON found in {output_dir}")
    return files[-1]


def load_comparison(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_curve_csv(path: str | Path) -> list[dict[str, float]]:
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "step": float(row["step"]),
                    "baseline_eval_loss": float(row["baseline_eval_loss"]),
                    "biomlp_eval_loss": float(row["biomlp_eval_loss"]),
                }
            )
    return rows


def plot_learning_curves(rows: list[dict[str, float]], output_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = [row["step"] for row in rows]
    baseline = [row["baseline_eval_loss"] for row in rows]
    biomlp = [row["biomlp_eval_loss"] for row in rows]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, baseline, marker="o", label="Baseline")
    ax.plot(steps, biomlp, marker="o", label="BioMLP")
    ax.set_title("Dataset Benchmark Eval Loss")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Eval loss (lower is better)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_advantage(rows: list[dict[str, float]], output_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = [row["step"] for row in rows]
    advantage = [
        row["baseline_eval_loss"] - row["biomlp_eval_loss"]
        for row in rows
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, advantage, marker="o", color="#2563eb")
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_title("BioMLP Advantage Over Baseline")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Baseline eval loss minus BioMLP eval loss")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def main() -> None:
    comparison_path = find_latest_comparison()
    comparison = load_comparison(comparison_path)
    rows = load_curve_csv(str(comparison["curve_csv_path"]))
    learning_curve_path = plot_learning_curves(
        rows,
        DEFAULT_ASSET_DIR / "dataset_learning_curve.png",
    )
    advantage_path = plot_advantage(
        rows,
        DEFAULT_ASSET_DIR / "dataset_biomlp_advantage.png",
    )
    print(f"comparison source: {comparison_path}")
    print(f"chart saved: {learning_curve_path}")
    print(f"chart saved: {advantage_path}")


if __name__ == "__main__":
    main()
