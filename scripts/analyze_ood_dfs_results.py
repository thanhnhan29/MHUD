#!/usr/bin/env python3
"""Aggregate final DFS predictions and canonical artifact labels for OOD figures."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / ".runtime/ood-vqa-dfs/results.jsonl"
DEFAULT_OUTPUT = ROOT / ".runtime/ood-vqa-dfs/stats"


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_number}")
        rows.append(row)
    return rows


def latest_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Keep the last record per sample so a retry replaces an earlier error."""

    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "").strip()
        if sample_id:
            latest[sample_id] = row
    return latest


def final_verdict(row: dict[str, Any]) -> str:
    return str(row.get("fusion", {}).get("label") or row.get("verdict") or "unknown").strip().lower()


def artifact_labels(row: dict[str, Any]) -> list[str]:
    if final_verdict(row) == "real":
        return []
    labels = row.get("artifact_labels") or row.get("artifact_parser", {}).get("artifact_labels") or []
    return list(dict.fromkeys(str(label).strip() for label in labels if str(label).strip()))


def build_summary(rows: list[dict[str, Any]], *, ground_truth: str) -> dict[str, Any]:
    usable = [row for row in rows if row.get("status") == "ok"]
    verdicts = Counter(final_verdict(row) for row in usable)
    errors = [row for row in usable if final_verdict(row) != ground_truth]
    correct = len(usable) - len(errors)
    proposed_final = Counter(
        (
            str(row.get("analysis", {}).get("proposed_verdict") or "unknown"),
            final_verdict(row),
        )
        for row in usable
    )
    return {
        "ground_truth_assumption": ground_truth,
        "latest_unique_samples": len(rows),
        "usable_ok": len(usable),
        "error_count": len(errors),
        "correct_count": correct,
        "errors_under_assumption": len(errors),
        "correct_under_assumption": correct,
        "error_rate": len(errors) / len(usable) if usable else 0.0,
        "final_verdict_counts": dict(verdicts),
        "final_verdict_rates": {
            label: count / len(usable) if usable else 0.0
            for label, count in verdicts.items()
        },
        "proposed_to_final_counts": {
            f"{proposed}->{final}": count
            for (proposed, final), count in sorted(proposed_final.items())
        },
        "dfs_override_count": sum(
            bool(row.get("fusion", {}).get("overridden_by_agent")) for row in usable
        ),
        "artifact_sample_count": sum(bool(artifact_labels(row)) for row in usable),
        "artifact_mention_count": sum(len(artifact_labels(row)) for row in usable),
    }


def artifact_stats(rows: list[dict[str, Any]], *, ground_truth: str) -> list[dict[str, Any]]:
    usable = [row for row in rows if row.get("status") == "ok"]
    errors = [row for row in usable if final_verdict(row) != ground_truth]
    correct = [row for row in usable if final_verdict(row) == ground_truth]
    overall_error_rate = len(errors) / len(usable) if usable else 0.0
    all_labels = sorted({label for row in usable for label in artifact_labels(row)})
    stats: list[dict[str, Any]] = []
    for label in all_labels:
        with_label = [row for row in usable if label in artifact_labels(row)]
        error_count = sum(final_verdict(row) != ground_truth for row in with_label)
        correct_count = len(with_label) - error_count
        label_error_rate = error_count / len(with_label) if with_label else 0.0
        stats.append({
            "label": label,
            "sample_count": len(with_label),
            "error_count": error_count,
            "correct_count": correct_count,
            "error_rate": label_error_rate,
            "prevalence_all": len(with_label) / len(usable) if usable else 0.0,
            "prevalence_errors": error_count / len(errors) if errors else 0.0,
            "prevalence_correct": correct_count / len(correct) if correct else 0.0,
            "error_rate_lift": label_error_rate / overall_error_rate if overall_error_rate else None,
        })
    stats.sort(key=lambda item: (-item["error_count"], -item["sample_count"], item["label"]))
    return stats


def prediction_rows(rows: list[dict[str, Any]], *, ground_truth: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda item: str(item.get("sample_id") or "")):
        if row.get("status") != "ok":
            continue
        detector = (row.get("detectors") or [{}])[0]
        labels = artifact_labels(row)
        output.append({
            "sample_id": row.get("sample_id"),
            "relative_video": row.get("relative_video"),
            "question_ids": ",".join(str(value) for value in row.get("question_ids", [])),
            "ground_truth": ground_truth,
            "final_verdict": final_verdict(row),
            "is_error": int(final_verdict(row) != ground_truth),
            "proposed_verdict": row.get("analysis", {}).get("proposed_verdict"),
            "detector_score": detector.get("fake_score"),
            "artifact_count": len(labels),
            "artifact_labels": "|".join(labels),
            "dfs_overridden": int(bool(row.get("fusion", {}).get("overridden_by_agent"))),
        })
    return output


def _score_summary(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    scores = [
        float((row.get("detectors") or [{}])[0]["fake_score"])
        for row in rows
        if row.get("status") == "ok"
        and (row.get("detectors") or [{}])[0].get("fake_score") is not None
    ]
    if not scores:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": len(scores),
        "mean": statistics.mean(scores),
        "median": statistics.median(scores),
        "min": min(scores),
        "max": max(scores),
    }


def write_report(input_path: Path, output_dir: Path, *, ground_truth: str) -> dict[str, Any]:
    raw = load_rows(input_path)
    latest = latest_rows(raw)
    rows = list(latest.values())
    summary = build_summary(rows, ground_truth=ground_truth)
    summary.update({
        "input": str(input_path.resolve()),
        "raw_line_count": len(raw),
        "score_summary": _score_summary(rows),
    })
    labels = artifact_stats(rows, ground_truth=ground_truth)
    predictions = prediction_rows(rows, ground_truth=ground_truth)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "artifact_label_stats.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "artifact_label_stats.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(labels[0]) if labels else ["label"])
        writer.writeheader()
        writer.writerows(labels)
    with (output_dir / "final_prediction_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]) if predictions else ["sample_id"])
        writer.writeheader()
        writer.writerows(predictions)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize final DFS OOD predictions and artifact labels")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ground-truth", choices=("real", "fake"), default="real")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = write_report(
        args.input.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        ground_truth=args.ground_truth,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
