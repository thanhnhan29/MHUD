from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/plot_ood_dfs_figures.py"
SPEC = importlib.util.spec_from_file_location("plot_ood_dfs_figures", SCRIPT)
assert SPEC and SPEC.loader
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class PlotOodDfsFiguresTests(unittest.TestCase):
    def test_final_verdict_summary_uses_final_dfs_label(self) -> None:
        rows = [
            {"final_verdict": "real", "artifact_count": 0},
            {"final_verdict": "real", "artifact_count": 2},
            {"final_verdict": "fake", "artifact_count": 1},
        ]

        summary = module.verdict_summary(rows)

        self.assertEqual(summary["real"], 2)
        self.assertEqual(summary["fake"], 1)
        self.assertEqual(summary["real_with_artifacts"], 1)
        self.assertEqual(summary["fake_with_artifacts"], 1)

    def test_artifact_rows_split_real_outputs_from_false_positives(self) -> None:
        rows = [
            {"final_verdict": "real", "artifact_labels": "Noise|Blockiness"},
            {"final_verdict": "fake", "artifact_labels": "Noise"},
            {"final_verdict": "real", "artifact_labels": ""},
        ]

        stats = module.artifact_rows(rows)

        noise = next(row for row in stats if row["label"] == "Noise")
        self.assertEqual(noise["real_count"], 1)
        self.assertEqual(noise["fake_count"], 1)
        self.assertEqual(noise["sample_count"], 2)
        self.assertEqual(noise["error_rate"], 0.5)

if __name__ == "__main__":
    unittest.main()
