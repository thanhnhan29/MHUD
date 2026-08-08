from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/analyze_ood_dfs_results.py"
SPEC = importlib.util.spec_from_file_location("analyze_ood_dfs_results", SCRIPT)
assert SPEC and SPEC.loader
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class AnalyzeOodDfsResultsTests(unittest.TestCase):
    def test_latest_rows_keep_the_successful_retry(self) -> None:
        rows = [
            {"sample_id": "a", "status": "error"},
            {"sample_id": "b", "status": "ok", "verdict": "real"},
            {"sample_id": "a", "status": "ok", "verdict": "real"},
        ]

        latest = module.latest_rows(rows)

        self.assertEqual(len(latest), 2)
        self.assertEqual(latest["a"]["status"], "ok")

    def test_artifact_stats_measure_final_dfs_errors_for_real_ood(self) -> None:
        rows = [
            {"sample_id": "r1", "status": "ok", "verdict": "real", "artifact_labels": ["Noise"]},
            {"sample_id": "r2", "status": "ok", "verdict": "fake", "artifact_labels": ["Noise", "Flicker"]},
            {"sample_id": "r3", "status": "ok", "verdict": "real", "artifact_labels": []},
        ]

        stats = module.artifact_stats(rows, ground_truth="real")

        noise = next(item for item in stats if item["label"] == "Noise")
        self.assertEqual(noise["sample_count"], 1)
        self.assertEqual(noise["error_count"], 1)
        self.assertEqual(noise["error_rate"], 1.0)

    def test_summary_uses_final_verdict_and_not_detector_fields(self) -> None:
        rows = [
            {"sample_id": "r1", "status": "ok", "verdict": "real"},
            {"sample_id": "r2", "status": "ok", "verdict": "fake"},
        ]

        summary = module.build_summary(rows, ground_truth="real")

        self.assertEqual(summary["final_verdict_counts"], {"real": 1, "fake": 1})
        self.assertEqual(summary["error_count"], 1)
        self.assertEqual(summary["error_rate"], 0.5)

    def test_artifact_labels_are_empty_for_final_real_outputs(self) -> None:
        row = {
            "verdict": "real",
            "fusion": {"label": "real"},
            "artifact_labels": ["Noise"],
            "artifact_parser": {"artifact_labels": ["Blockiness"]},
        }

        self.assertEqual(module.artifact_labels(row), [])


if __name__ == "__main__":
    unittest.main()
