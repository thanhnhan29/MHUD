from __future__ import annotations

import importlib.util
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_dfs_deepfake.py"
SPEC = importlib.util.spec_from_file_location("run_dfs_deepfake", SCRIPT)
assert SPEC and SPEC.loader
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)

DFS_BATCH_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_public_val_dfs_batch.py"
DFS_BATCH_SPEC = importlib.util.spec_from_file_location("run_public_val_dfs_batch", DFS_BATCH_SCRIPT)
assert DFS_BATCH_SPEC and DFS_BATCH_SPEC.loader
dfs_batch = importlib.util.module_from_spec(DFS_BATCH_SPEC)
DFS_BATCH_SPEC.loader.exec_module(dfs_batch)

PLOT_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/plot_public_val_dfs_figures.py"
PLOT_SPEC = importlib.util.spec_from_file_location("plot_public_val_dfs_figures", PLOT_SCRIPT)
assert PLOT_SPEC and PLOT_SPEC.loader
plot_module = importlib.util.module_from_spec(PLOT_SPEC)
PLOT_SPEC.loader.exec_module(plot_module)


class PublicValInferenceTests(unittest.TestCase):
    def test_resolves_manifest_sample_inside_public_val(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = root / "OEQ/public_val"
            media = split / "media/video/sample.mp4"
            media.parent.mkdir(parents=True)
            media.write_bytes(b"video")
            (split / "manifest_video.csv").write_text(
                "sample_id,media_path,modality\nvid-001,media/video/sample.mp4,video\n",
                encoding="utf-8",
            )

            sample_id, resolved = module.resolve_public_video(root, "vid-001", None)

            self.assertEqual(sample_id, "vid-001")
            self.assertEqual(resolved, media.resolve())

    def test_rejects_explicit_video_outside_public_val(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "OEQ/private_test/media/video/secret.mp4"
            outside.parent.mkdir(parents=True)
            outside.write_bytes(b"video")

            with self.assertRaises(ValueError):
                module.resolve_public_video(root, None, outside)

    def test_check_vllm_accepts_the_only_served_model(self) -> None:
        response = json.dumps({"data": [{"id": "Qwen3.5-9B"}]}).encode()
        with patch.object(module.urllib.request, "urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = response

            model = module.check_vllm("http://127.0.0.1:22002/v1", None)

            self.assertEqual(model, "Qwen3.5-9B")

    def test_check_vllm_rejects_unserved_configured_model(self) -> None:
        response = json.dumps({"data": [{"id": "Qwen3.5-9B"}]}).encode()
        with patch.object(module.urllib.request, "urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = response

            with self.assertRaises(RuntimeError):
                module.check_vllm("http://127.0.0.1:22002/v1", "wrong-model")

    def test_build_payload_keeps_sample_metadata_and_analysis(self) -> None:
        analysis = {"verdict": "fake", "warnings": []}

        payload = module.build_payload("vid-001", Path("/tmp/sample.mp4"), "Qwen3.5-9B", analysis)

        self.assertEqual(payload["sample_id"], "vid-001")
        self.assertEqual(payload["split"], "public_val")
        self.assertEqual(payload["model"], "Qwen3.5-9B")
        self.assertEqual(payload["analysis"], analysis)

    def test_batch_limits_manifest_rows_and_resumes_completed_ids(self) -> None:
        rows = [{"sample_id": f"s-{index}"} for index in range(4)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            output.write_text('{"sample_id": "s-1", "status": "ok"}\n', encoding="utf-8")

            selected = dfs_batch.select_rows(rows, limit=3, completed=dfs_batch.load_completed_ids(output))

            self.assertEqual([row["sample_id"] for row in selected], ["s-0", "s-2"])

    def test_batch_resume_retries_error_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            output.write_text(
                '{"sample_id": "s-error", "status": "error"}\n'
                '{"sample_id": "s-ok", "status": "ok"}\n',
                encoding="utf-8",
            )

            completed = dfs_batch.load_completed_ids(output)

            self.assertEqual(completed, {"s-ok"})

    def test_visual_only_fusion_is_explicitly_low_confidence(self) -> None:
        fusion = dfs_batch.visual_only_fusion()

        self.assertEqual(fusion.method, "dfs_visual_only")
        self.assertEqual(fusion.evidence_strength, "low")

    def test_dfs_metadata_exposes_stage_trace(self) -> None:
        metadata = dfs_batch.build_dfs_metadata(["think", "reflection", "synthesis"])

        self.assertEqual(metadata["mode"], "visual_only")
        self.assertEqual(metadata["stages"], ["think", "reflection", "synthesis"])
        self.assertEqual(metadata["calls"], 3)

    def test_detector_score_row_becomes_auditable_detector_evidence(self) -> None:
        row = {
            "sample_id": "s-001",
            "track_id": "track_09",
            "prediction": "fake",
            "decision_reason": "dfd_high_fake",
            "dfd_prediction": "fake",
            "dfd_mean_score": "0.82",
            "dfd_max_score": "0.91",
            "dfd_status": "ok",
            "videofact_prediction": "fake",
            "videofact_mean_score": "0.77",
            "videofact_max_score": "0.88",
            "videofact_model_type": "df",
            "thresholds": {"tau_dfd_fake": 0.5084, "tau_dfd_real": 0.3007, "tau_vf_mid": 0.5105},
        }

        evidence = dfs_batch.detector_evidence_from_score_row(row)

        self.assertEqual([item.name for item in evidence], ["dfd-fcg", "videofact"])
        self.assertEqual(evidence[0].label, "fake")
        self.assertAlmostEqual(evidence[0].fake_score or 0.0, 0.82)
        self.assertAlmostEqual(evidence[1].fake_score or 0.0, 0.88)
        self.assertEqual(evidence[1].version, "df")
        self.assertEqual(evidence[1].details["source"], "public_val_detector_score_file")
        self.assertEqual(evidence[1].details["score_used_for_fusion"], "max_score")

    def test_score_index_accepts_the_single_legacy_leading_r_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.jsonl"
            path.write_text('r{"question_id":"s-001","prediction":"real"}\n', encoding="utf-8")

            scores = dfs_batch.load_detector_score_index(path)

            self.assertEqual(scores["s-001"]["prediction"], "real")

    def test_detector_score_row_uses_its_own_thresholds_and_prediction_fusion(self) -> None:
        row = {
            "sample_id": "s-002",
            "prediction": "real",
            "decision_reason": "dfd_missing_videofact_low_real",
            "dfd_prediction": "real",
            "dfd_mean_score": None,
            "dfd_status": "error",
            "videofact_prediction": "fake",
            "videofact_mean_score": 0.70,
            "videofact_max_score": 0.75,
            "videofact_model_type": "df",
            "thresholds": {"tau_dfd_fake": 0.5084, "tau_dfd_real": 0.3007, "tau_vf_mid": 0.5105, "tau_vf_missing": 0.98},
        }

        evidence = dfs_batch.detector_evidence_from_score_row(row)
        fusion = dfs_batch.fusion_from_detector_score_row(row, evidence)

        self.assertEqual(evidence[0].status, "error")
        self.assertEqual(evidence[1].status, "ok")
        self.assertEqual(fusion.label, "real")
        self.assertEqual(fusion.method, "videofact_only_strict_v1")
        self.assertEqual(fusion.details["decision_reason"], "dfd_missing_videofact_low_real")

    def test_track_taxonomy_is_restricted_to_the_public_trident_track(self) -> None:
        labels = dfs_batch.track_artifact_labels("track_09")

        self.assertEqual(len(labels), 9)
        self.assertIn("Anatomical Inconsistency", labels)
        self.assertNotIn("Banding", labels)

    def test_llm_artifact_parser_keeps_only_allowed_canonical_labels(self) -> None:
        class FakeLLM:
            model = "fake"

            async def complete(self, **kwargs):
                return json.dumps({
                    "artifact_labels": ["Temporal Artifacts", "Made Up Artifact"],
                    "artifact_evidence": [
                        {"label": "Temporal Artifacts", "evidence": "frame jitter", "location": "face", "timestamps": [1.2]},
                        {"label": "Made Up Artifact", "evidence": "unsupported", "location": None, "timestamps": []},
                    ],
                    "out_of_taxonomy": [],
                })

        result = asyncio.run(
            dfs_batch.parse_artifacts_with_llm(
                FakeLLM(),
                raw_analysis={"explanation": "jitter", "artifacts": []},
                allowed_labels=["Temporal Artifacts", "Flicker"],
            )
        )

        self.assertEqual(result.artifact_labels, ["Temporal Artifacts"])
        self.assertEqual(result.artifact_evidence[0].label, "Temporal Artifacts")
        self.assertEqual(result.out_of_taxonomy, ["Made Up Artifact"])

    def test_plot_metric_helper_computes_artifact_precision_recall(self) -> None:
        metrics = plot_module.binary_metrics(
            ground_truth={"Temporal Artifacts", "Flicker"},
            predicted={"Temporal Artifacts", "Noise"},
        )

        self.assertEqual(metrics, {"tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5})

    def test_plot_parser_ignores_artifacts_for_final_real(self) -> None:
        real_row = {
            "verdict": "real",
            "fusion": {"label": "real"},
            "artifact_labels": ["Noise"],
        }
        fake_row = {
            "verdict": "fake",
            "fusion": {"label": "fake"},
            "artifact_labels": ["Noise"],
        }

        self.assertEqual(plot_module.predicted_set(real_row), set())
        self.assertEqual(plot_module.predicted_set(fake_row), {"Noise"})


if __name__ == "__main__":
    unittest.main()
