#!/usr/bin/env python3
"""Create reproducible figures for detector-guided DFS public_val results."""

from __future__ import annotations

import argparse
import csv
import json
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Any


CANONICAL_ARTIFACT_LABELS = (
    "Blurriness", "Blockiness", "Noise", "Banding", "Color Inconsistency",
    "Blending Artifacts", "Lighting Inconsistency", "Unnatural Texture",
    "Temporal Artifacts", "Flicker", "Reflection Inconsistency", "Shadow Inconsistency",
    "Spatial & Contact Incoherence", "Unrealistic Background", "Anatomical Inconsistency",
    "Unnatural Expressions", "Object Integrity Flaws", "Unrecognizable Text",
    "Unnatural Gaze or Blinking", "Unnatural Body or Head Movement",
)


def binary_metrics(ground_truth: set[str], predicted: set[str]) -> dict[str, float | int]:
    tp = len(ground_truth & predicted)
    fp = len(predicted - ground_truth)
    fn = len(ground_truth - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def load_ground_truth(path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Ground-truth CSV is empty: {path}")
    labels = [label for label in CANONICAL_ARTIFACT_LABELS if label in rows[0]]
    return {row["sample_id"]: row for row in rows}, labels


def load_successful_results(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return [row for row in rows if row.get("status") == "ok"]


def truth_set(row: dict[str, str], labels: list[str]) -> set[str]:
    return {label for label in labels if str(row.get(label, "")).strip().lower() in {"true", "1", "yes"}}


def predicted_set(row: dict[str, Any]) -> set[str]:
    final_verdict = str((row.get("fusion") or {}).get("label") or row.get("verdict") or "").strip().lower()
    if final_verdict != "fake":
        return set()
    return {str(label).strip() for label in row.get("artifact_labels", []) if str(label).strip()}


def artifact_table(
    results: list[dict[str, Any]],
    ground_truth: dict[str, dict[str, str]],
    labels: list[str],
) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for label in labels:
        support = tp = fp = fn = 0
        for result in results:
            gt = truth_set(ground_truth[result["sample_id"]], labels)
            pred = predicted_set(result)
            support += label in gt
            tp += label in gt and label in pred
            fp += label not in gt and label in pred
            fn += label in gt and label not in pred
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        table.append({
            "label": label,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        })
    return table


def track_table(
    results: list[dict[str, Any]],
    ground_truth: dict[str, dict[str, str]],
    labels: list[str],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[str(result.get("track_id") or "unknown")].append(result)
    table: list[dict[str, Any]] = []
    for track_id, rows in sorted(grouped.items()):
        correct = tp = fp = fn = 0
        for result in rows:
            gt_row = ground_truth[result["sample_id"]]
            gt = str(gt_row.get("label", "")).lower()
            correct += result.get("verdict") == gt
            metrics = binary_metrics(truth_set(gt_row, labels), predicted_set(result))
            tp += int(metrics["tp"])
            fp += int(metrics["fp"])
            fn += int(metrics["fn"])
        table.append({
            "track_id": track_id,
            "n": len(rows),
            "verdict_accuracy": correct / len(rows) if rows else 0.0,
            "artifact_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "artifact_tp": tp,
            "artifact_fp": fp,
            "artifact_fn": fn,
        })
    return table


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _confusion(results: list[dict[str, Any]], ground_truth: dict[str, dict[str, str]], prediction_key: str) -> list[list[int]]:
    # Rows are GT [real, fake], columns are prediction [real, fake].
    matrix = [[0, 0], [0, 0]]
    for result in results:
        truth = 1 if str(ground_truth[result["sample_id"]]["label"]).lower() == "fake" else 0
        if prediction_key == "detector":
            prediction = (result.get("detector_score_input") or {}).get("prediction")
        else:
            prediction = result.get("verdict")
        if prediction not in {"real", "fake"}:
            continue
        predicted = 1 if prediction == "fake" else 0
        matrix[truth][predicted] += 1
    return matrix


def _heatmap(ax: Any, matrix: list[list[int]], title: str) -> None:
    import matplotlib.pyplot as plt

    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.set_title(title)
    ax.set_xticks([0, 1], labels=["real", "fake"])
    ax.set_yticks([0, 1], labels=["real", "fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(matrix[row][col]), ha="center", va="center", fontsize=13,
                    color="white" if matrix[row][col] > max(max(line) for line in matrix) * 0.55 else "#102a43")
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def _short_label(label: str) -> str:
    return textwrap.fill(label, width=22)


def render_figures(
    results: list[dict[str, Any]],
    ground_truth: dict[str, dict[str, str]],
    labels: list[str],
    output_dir: Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_rows = artifact_table(results, ground_truth, labels)
    track_rows = track_table(results, ground_truth, labels)
    _save_csv(output_dir / "artifact_metrics.csv", artifact_rows)
    _save_csv(output_dir / "track_metrics.csv", track_rows)

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.dpi": 120})
    paths: list[Path] = []

    fig, axes = plt.subplots(2, 2, figsize=(17, 13), constrained_layout=True)
    _heatmap(axes[0, 0], _confusion(results, ground_truth, "detector"), "Detector fusion")
    _heatmap(axes[0, 1], _confusion(results, ground_truth, "dfs"), "Final DFS verdict")

    ordered = sorted(artifact_rows, key=lambda row: row["support"], reverse=True)
    y = np.arange(len(ordered))
    height = 0.25
    axes[1, 0].barh(y + height, [row["precision"] for row in ordered], height, label="Precision", color="#2f80ed")
    axes[1, 0].barh(y, [row["recall"] for row in ordered], height, label="Recall", color="#27ae60")
    axes[1, 0].barh(y - height, [row["f1"] for row in ordered], height, label="F1", color="#f2994a")
    axes[1, 0].set_yticks(y, labels=[f'{_short_label(row["label"])} (n={row["support"]})' for row in ordered])
    axes[1, 0].set_xlim(0, 1)
    axes[1, 0].set_xlabel("Score")
    axes[1, 0].set_title("Canonical artifact extraction")
    axes[1, 0].legend(loc="lower right")
    axes[1, 0].invert_yaxis()

    track_ids = [row["track_id"] for row in track_rows]
    x = np.arange(len(track_rows))
    axes[1, 1].bar(x - 0.2, [row["verdict_accuracy"] for row in track_rows], 0.4, label="Real/fake accuracy", color="#56ccf2")
    axes[1, 1].bar(x + 0.2, [row["artifact_f1"] for row in track_rows], 0.4, label="Artifact F1", color="#bb6bd9")
    axes[1, 1].set_xticks(x, track_ids)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_ylabel("Score")
    axes[1, 1].set_title("Performance by TRIDENT track")
    axes[1, 1].legend(loc="upper right")
    fig.suptitle("TRIDENT public_val — Detector-guided DFS + LLM artifact parser", fontsize=16, fontweight="bold")
    path = output_dir / "public_val_dfs_summary.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(13, 9), constrained_layout=True)
    zero_point_index = 0
    for row in artifact_rows:
        if row["support"] == 0:
            continue
        ax.scatter(row["recall"], row["precision"], s=max(35, row["support"] * 2.2), alpha=0.78,
                   color="#2f80ed" if row["precision"] >= 0.5 else "#eb5757", edgecolor="white", linewidth=0.8)
        if row["precision"] == 0.0 and row["recall"] == 0.0:
            ax.annotate(
                row["label"],
                (row["recall"], row["precision"]),
                xytext=(0.02, 0.03 + zero_point_index * 0.045),
                textcoords="data",
                fontsize=8,
                arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": 0.7},
            )
            zero_point_index += 1
        else:
            ax.annotate(row["label"], (row["recall"], row["precision"]), xytext=(4, 4),
                        textcoords="offset points", fontsize=8)
    ax.axvline(0.5, color="#999999", linestyle="--", linewidth=0.8)
    ax.axhline(0.5, color="#999999", linestyle="--", linewidth=0.8)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Recall — how much GT artifact evidence was recovered")
    ax.set_ylabel("Precision — how often a predicted artifact was correct")
    ax.set_title("Artifact precision–recall profile\nPoint size = GT support; red = precision < 50%")
    path = output_dir / "artifact_precision_recall.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    error_rows = sorted(artifact_rows, key=lambda row: row["fp"] + row["fn"], reverse=True)
    fig, ax = plt.subplots(figsize=(12, 8), constrained_layout=True)
    selected = error_rows[:12]
    y = np.arange(len(selected))
    ax.barh(y + 0.18, [row["fp"] for row in selected], 0.34, label="False positives", color="#eb5757")
    ax.barh(y - 0.18, [row["fn"] for row in selected], 0.34, label="False negatives", color="#f2c94c")
    ax.set_yticks(y, labels=[row["label"] for row in selected])
    ax.set_xlabel("Count")
    ax.set_title("Where artifact extraction fails most often")
    ax.legend()
    ax.invert_yaxis()
    path = output_dir / "artifact_error_breakdown.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    correctness_rows = [
        row for row in artifact_rows
        if row["tp"] + row["fp"] + row["fn"] > 0
    ]
    correctness_rows.sort(key=lambda row: (row["fp"] + row["fn"], row["label"]), reverse=True)
    fig, ax = plt.subplots(figsize=(13, 10), constrained_layout=True)
    y = np.arange(len(correctness_rows))
    tp_values = [row["tp"] for row in correctness_rows]
    fp_values = [row["fp"] for row in correctness_rows]
    fn_values = [row["fn"] for row in correctness_rows]
    ax.barh(y, tp_values, color="#27ae60", label="Correct (TP)")
    ax.barh(y, fp_values, left=tp_values, color="#eb5757", label="Wrong: false positive")
    ax.barh(y, fn_values, left=[tp + fp for tp, fp in zip(tp_values, fp_values)],
            color="#f2c94c", label="Wrong: false negative")
    ax.set_yticks(y, labels=[f'{row["label"]} (GT n={row["support"]})' for row in correctness_rows])
    ax.set_xlabel("Number of sample-label decisions")
    ax.set_title("Artifact correctness by label\nTP = correctly recovered; FP/FN = incorrect", fontweight="bold")
    ax.legend(loc="lower right", frameon=False)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    path = output_dir / "artifact_correct_vs_incorrect.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)
    return paths


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=root / ".runtime/public-val-dfs-detector/results.jsonl")
    parser.add_argument("--ground-truth", type=Path, default=Path("~/trident/OEQ/public_val/answers_video.csv"))
    parser.add_argument("--output-dir", type=Path, default=root / ".runtime/public-val-dfs-detector/figures")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = load_successful_results(args.results.expanduser().resolve())
    ground_truth, labels = load_ground_truth(args.ground_truth.expanduser().resolve())
    results = [row for row in results if row.get("sample_id") in ground_truth]
    paths = render_figures(results, ground_truth, labels, args.output_dir.expanduser().resolve())
    print(f"Plotted {len(results)} successful sample(s)")
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
