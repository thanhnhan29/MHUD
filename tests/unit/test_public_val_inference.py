from __future__ import annotations

import importlib.util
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


if __name__ == "__main__":
    unittest.main()
