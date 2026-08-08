#!/usr/bin/env python3
"""Plot figure-ready summaries for final DFS predictions on all-real OOD data."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["artifact_count"] = int(row.get("artifact_count") or 0)
        row["artifact_labels"] = [
            label.strip()
            for label in (row.get("artifact_labels") or "").split("|")
            if label.strip()
        ]
    return rows


def verdict_summary(rows: list[dict[str, Any]]) -> dict[str, int]:
    summary = {
        "real": 0,
        "fake": 0,
        "real_with_artifacts": 0,
        "fake_with_artifacts": 0,
    }
    for row in rows:
        verdict = row.get("final_verdict")
        if verdict not in {"real", "fake"}:
            continue
        summary[verdict] += 1
        if row.get("artifact_count", 0) > 0:
            summary[f"{verdict}_with_artifacts"] += 1
    return summary


def _labels(row: dict[str, Any]) -> set[str]:
    value = row.get("artifact_labels", [])
    if isinstance(value, str):
        return {label.strip() for label in value.split("|") if label.strip()}
    return {str(label).strip() for label in value if str(label).strip()}


def artifact_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = sorted({label for row in rows for label in _labels(row)})
    output: list[dict[str, Any]] = []
    for label in labels:
        real_count = sum(label in _labels(row) and row.get("final_verdict") == "real" for row in rows)
        fake_count = sum(label in _labels(row) and row.get("final_verdict") == "fake" for row in rows)
        sample_count = real_count + fake_count
        output.append({
            "label": label,
            "real_count": real_count,
            "fake_count": fake_count,
            "sample_count": sample_count,
            "error_rate": fake_count / sample_count if sample_count else 0.0,
        })
    return output


def save_artifact_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["label"])
        writer.writeheader()
        writer.writerows(rows)


def _label_text(label: str) -> str:
    return label.replace(" and ", " & ")


def render(rows: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = verdict_summary(rows)
    stats = artifact_rows(rows)
    save_artifact_csv(output_dir / "ood_artifact_figure_data.csv", stats)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "figure.dpi": 140,
    })
    real_color = "#2878B5"
    fake_color = "#D1495B"
    neutral_color = "#7A8A99"
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16, 7.5), constrained_layout=True)

    # Panel A: final DFS outcome and the artifact-on-real phenomenon.
    categories = ["Final real", "Final fake"]
    values = [summary["real"], summary["fake"]]
    bars = ax_a.bar(categories, values, color=[real_color, fake_color], width=0.58)
    ax_a.set_ylabel("Number of videos")
    ax_a.set_title("A. Final DFS verdict\n(all 329 OOD videos assumed real)", fontweight="bold")
    ax_a.set_ylim(0, max(values) * 1.18)
    for bar, value in zip(bars, values):
        ax_a.text(bar.get_x() + bar.get_width() / 2, value + 4, f"{value}\n({value / len(rows):.1%})",
                  ha="center", va="bottom", fontweight="bold")
    ax_a.text(0.02, 0.96, f"Real outputs with ≥1 artifact: {summary['real_with_artifacts']}\n"
              f"({summary['real_with_artifacts'] / summary['real']:.1%} of final-real)",
              transform=ax_a.transAxes, ha="left", va="top", color=neutral_color,
              bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F3F5F7", "edgecolor": "none"})
    ax_a.spines[["top", "right"]].set_visible(False)

    # Panel B: canonical artifact labels retained after verdict-gated parsing.
    by_frequency = sorted(stats, key=lambda row: (row["fake_count"], row["label"]), reverse=True)
    y = np.arange(len(by_frequency))
    ax_b.barh(y, [row["fake_count"] for row in by_frequency], color=fake_color, label="Final fake")
    ax_b.set_yticks(y, [_label_text(row["label"]) for row in by_frequency])
    ax_b.set_xlabel("Videos mentioning artifact")
    ax_b.set_title("B. Canonical artifacts retained only for final-fake outputs", fontweight="bold")
    ax_b.legend(frameon=False, loc="lower right")
    ax_b.invert_yaxis()
    ax_b.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Final DFS on Soccer OOD videos: verdict-gated artifact parsing",
                 fontsize=17, fontweight="bold")
    fig.text(0.5, -0.01,
             "Canonical artifact labels are retained only when the final DFS verdict is fake. "
             "Raw DFS artifacts are preserved separately for debugging.",
             ha="center", fontsize=9, color="#4F5B66")
    png_path = output_dir / "ood_dfs_artifacts_vs_false_positives.png"
    pdf_path = output_dir / "ood_dfs_artifacts_vs_false_positives.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path, output_dir / "ood_artifact_figure_data.csv"]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows",
        type=Path,
        default=root / ".runtime/ood-vqa-dfs/stats/final_prediction_rows.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / ".runtime/ood-vqa-dfs/figures",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = load_rows(args.rows.expanduser().resolve())
    paths = render(rows, args.output_dir.expanduser().resolve())
    print(f"Plotted {len(rows)} final DFS sample(s)")
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
