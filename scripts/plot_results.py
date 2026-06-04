"""Generate result charts from the latest experiment summary JSON files."""

from __future__ import annotations

import json
from pathlib import Path


ABLATION_GLOB = "ablation_summary_*.json"
MULTISEED_GLOB = "multiseed_summary_*.json"
DEFAULT_ABLATION_DIR = Path("outputs/ablations")
DEFAULT_MULTISEED_DIR = Path("outputs/multiseed")
DEFAULT_ASSET_DIR = Path("docs/assets")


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
    return [str(row["config_name"]) for row in rows]


def chart_values(rows: list[dict[str, object]], key: str) -> list[float]:
    return [float(row[key]) for row in rows]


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

    return [
        make_bar_chart(
            labels=labels,
            values=chart_values(rows, "mean_eval_delta"),
            title="Ablation Mean Eval Loss Delta",
            ylabel="Mean eval loss delta",
            output_path=asset_dir / "ablation_mean_eval_delta.png",
            color="#3b82f6",
        ),
        make_bar_chart(
            labels=labels,
            values=chart_values(rows, "mean_advantage_vs_baseline"),
            title="Mean Advantage vs Baseline",
            ylabel="Delta minus baseline delta",
            output_path=asset_dir / "ablation_advantage_vs_baseline.png",
            color="#10b981",
        ),
        make_bar_chart(
            labels=labels,
            values=chart_values(rows, "win_count_vs_baseline"),
            title="Win Count vs Baseline",
            ylabel="Seeds won vs baseline",
            output_path=asset_dir / "ablation_win_count_vs_baseline.png",
            color="#f59e0b",
        ),
    ]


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
