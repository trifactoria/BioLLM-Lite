"""Plot the latest robustness benchmark: clean vs noisy loss, and degradation."""

from __future__ import annotations

import json
from pathlib import Path


DEFAULT_OUTPUT_DIR = Path("outputs/robustness")
DEFAULT_ASSET_DIR = Path("docs/assets")


def find_latest_metrics(output_dir: Path = DEFAULT_OUTPUT_DIR) -> Path:
    files = sorted(output_dir.glob("robustness_*.json"))
    if not files:
        raise FileNotFoundError(f"no robustness_*.json found in {output_dir}")
    return files[-1]


def load_metrics(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_clean_vs_noisy(metrics: dict[str, object], output_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = ["Baseline", "BioMLP"]
    clean = [
        float(metrics["baseline_clean_eval_loss"]),
        float(metrics["patched_clean_eval_loss"]),
    ]
    noisy = [
        float(metrics["baseline_noisy_eval_loss"]),
        float(metrics["patched_noisy_eval_loss"]),
    ]

    x = range(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([i - width / 2 for i in x], clean, width, label="Clean", color="#bfdbfe")
    ax.bar([i + width / 2 for i in x], noisy, width, label="Noisy", color="#fca5a5")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Eval loss (lower is better)")
    ax.set_title(
        "Clean vs Noisy Eval Loss\n"
        f"noise_std={metrics.get('noise_std')} mode={metrics.get('mode')} "
        f"neighbor={metrics.get('neighbor_mode')}"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_degradation(metrics: dict[str, object], output_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = ["Baseline", "BioMLP"]
    degradation = [
        float(metrics["baseline_degradation"]),
        float(metrics["patched_degradation"]),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, degradation, color="#fca5a5", edgecolor="#1f2937")
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_ylabel("Noisy minus clean eval loss")
    ax.set_title("Degradation Under Input Noise (lower is better)")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, degradation, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def main() -> None:
    metrics_path = find_latest_metrics()
    metrics = load_metrics(metrics_path)
    clean_vs_noisy_path = plot_clean_vs_noisy(
        metrics, DEFAULT_ASSET_DIR / "robustness_clean_vs_noisy.png"
    )
    degradation_path = plot_degradation(
        metrics, DEFAULT_ASSET_DIR / "robustness_degradation.png"
    )
    print(f"metrics source: {metrics_path}")
    print(f"chart saved: {clean_vs_noisy_path}")
    print(f"chart saved: {degradation_path}")


if __name__ == "__main__":
    main()
