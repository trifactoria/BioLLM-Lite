"""Generate result charts from the latest experiment summary JSON files."""

from __future__ import annotations

import json
from pathlib import Path


ABLATION_GLOB = "ablation_summary_*.json"
MULTISEED_GLOB = "multiseed_summary_*.json"
DEFAULT_ABLATION_DIR = Path("outputs/ablations")
DEFAULT_MULTISEED_DIR = Path("outputs/multiseed")
DEFAULT_ASSET_DIR = Path("docs/assets")
DISPLAY_LABELS = {
    "baseline": "Baseline",
    "identity": "Identity Control",
    "lambda_zero_pre_down_proj": "Lambda=0 Control",
    "post_mlp": "BioMLP After MLP",
    "pre_down_proj": "BioMLP Inside MLP",
}
PLOT_NOTE = (
    "Eval loss drop after 50 tiny fine-tuning steps, "
    "averaged across 5 shuffled seeds."
)


def find_latest_file(directory: Path, pattern: str) -> Path | None:
    files = sorted(directory.glob(pattern))
    return files[-1] if files else None


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_latest_results(
    *,
    ablation_dir: Path = DEFAULT_ABLATION_DIR,
    multiseed_dir: Path = DEFAULT_MULTISEED_DIR,
) -> tuple[dict[str, object], dict[str, object] | None, Path, Path | None]:
    ablation_path = find_latest_file(ablation_dir, ABLATION_GLOB)
    if ablation_path is None:
        raise FileNotFoundError(f"no {ABLATION_GLOB} files found under {ablation_dir}")

    multiseed_path = find_latest_file(multiseed_dir, MULTISEED_GLOB)
    multiseed = load_json(multiseed_path) if multiseed_path is not None else None
    return load_json(ablation_path), multiseed, ablation_path, multiseed_path


def ablation_rows(ablation: dict[str, object]) -> list[dict[str, object]]:
    rows = ablation.get("summary")
    if not isinstance(rows, list):
        raise ValueError("ablation summary JSON must contain a summary list")
    return rows


def chart_labels(rows: list[dict[str, object]]) -> list[str]:
    return [
        DISPLAY_LABELS.get(str(row["config_name"]), str(row["config_name"]))
        for row in rows
    ]


def chart_values(rows: list[dict[str, object]], key: str) -> list[float]:
    return [float(row[key]) for row in rows]


def eval_loss_improvements(rows: list[dict[str, object]]) -> list[float]:
    return [-float(row["mean_eval_delta"]) for row in rows]


def has_final_eval_loss(rows: list[dict[str, object]]) -> bool:
    """Return True only if every row carries the primary final-loss metric.

    Summaries written before final eval loss became the primary metric omit
    this key; in that case the final-loss chart is skipped so older outputs
    still plot.
    """

    return bool(rows) and all("mean_final_eval_loss" in row for row in rows)


def final_eval_losses(rows: list[dict[str, object]]) -> list[float]:
    return [float(row["mean_final_eval_loss"]) for row in rows]


def advantages_over_baseline(rows: list[dict[str, object]]) -> list[float]:
    return [-float(row["mean_advantage_vs_baseline"]) for row in rows]


def best_biomlp_indexes(rows: list[dict[str, object]], values: list[float]) -> list[int]:
    candidates = [
        index
        for index, row in enumerate(rows)
        if str(row["config_name"]) in {"post_mlp", "pre_down_proj"}
    ]
    if not candidates:
        return []
    best_value = max(values[index] for index in candidates)
    return [index for index in candidates if values[index] == best_value]


def make_friendly_bar_chart(
    *,
    rows: list[dict[str, object]],
    labels: list[str],
    values: list[float],
    title: str,
    ylabel: str,
    output_path: Path,
    ylim_top: float | None = None,
    annotate_best: bool = True,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(labels, values, color="#dbeafe", edgecolor="#1f2937", linewidth=0.8)
    best_indexes = best_biomlp_indexes(rows, values)
    for best_index in best_indexes:
        bars[best_index].set_hatch("///")
    if annotate_best and len(best_indexes) == 1:
        best_index = best_indexes[0]
        ax.annotate(
            "Best BioMLP",
            xy=(
                bars[best_index].get_x() + bars[best_index].get_width() / 2,
                values[best_index],
            ),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            arrowprops={"arrowstyle": "->", "linewidth": 0.8},
        )
    elif annotate_best and len(best_indexes) > 1:
        for best_index in best_indexes:
            ax.annotate(
                "Tied",
                xy=(
                    bars[best_index].get_x() + bars[best_index].get_width() / 2,
                    values[best_index],
                ),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )

    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_title(f"{title}\nHigher is better.", pad=14)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", alpha=0.25)
    if ylim_top is not None:
        ax.set_ylim(top=ylim_top)
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.3f}" if abs(value) < 1 else f"{value:.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.text(0.5, 0.01, PLOT_NOTE, ha="center", fontsize=9, color="#4b5563")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def make_bar_chart(
    *,
    labels: list[str],
    values: list[float],
    title: str,
    ylabel: str,
    output_path: Path,
    color: str,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, values, color=color)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def generate_charts(
    *,
    ablation: dict[str, object],
    asset_dir: Path = DEFAULT_ASSET_DIR,
) -> list[Path]:
    rows = ablation_rows(ablation)
    labels = chart_labels(rows)

    charts = []
    if has_final_eval_loss(rows):
        # Primary metric: the final held-out eval loss each config reaches.
        # Lower is better, so this uses the plain (non "higher is better") chart.
        charts.append(
            make_bar_chart(
                labels=labels,
                values=final_eval_losses(rows),
                title="Final Eval Loss (lower is better)",
                ylabel="Final held-out eval loss",
                output_path=asset_dir / "final_eval_loss.png",
                color="#bfdbfe",
            )
        )

    charts.extend([
        make_friendly_bar_chart(
            rows=rows,
            labels=labels,
            values=eval_loss_improvements(rows),
            title="Eval Loss Improvement",
            ylabel="Eval loss improvement",
            output_path=asset_dir / "eval_loss_improvement.png",
        ),
        make_friendly_bar_chart(
            rows=rows,
            labels=labels,
            values=advantages_over_baseline(rows),
            title="Advantage Over Baseline",
            ylabel="Extra improvement over baseline",
            output_path=asset_dir / "advantage_over_baseline.png",
        ),
        make_friendly_bar_chart(
            rows=rows,
            labels=labels,
            values=chart_values(rows, "win_count_vs_baseline"),
            title="Seed Win Count",
            ylabel="Seeds better than baseline",
            output_path=asset_dir / "seed_win_rate.png",
            ylim_top=max(chart_values(rows, "win_count_vs_baseline")) + 1,
            annotate_best=True,
        ),
    ])
    return charts


def main() -> None:
    ablation, multiseed, ablation_path, multiseed_path = load_latest_results()
    chart_paths = generate_charts(ablation=ablation)

    print(f"ablation source: {ablation_path}")
    if multiseed_path is not None:
        print(f"multiseed source: {multiseed_path}")
    if multiseed is None:
        print("multiseed source: not found")
    for chart_path in chart_paths:
        print(f"chart saved: {chart_path}")


if __name__ == "__main__":
    main()
