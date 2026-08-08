from __future__ import annotations

import asyncio
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_ood_vqa_video_dfs_batch.py"
SPEC = importlib.util.spec_from_file_location("run_ood_vqa_video_dfs_batch", SCRIPT)
assert SPEC and SPEC.loader
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class OodVideoInferenceTests(unittest.TestCase):
    def test_discovery_returns_only_unique_mp4_files_and_question_links(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "test"
            materials = root / "materials"
            materials.mkdir(parents=True)
            (materials / "clip-a.mp4").write_bytes(b"video")
            (materials / "clip-b.MP4").write_bytes(b"video")
            (materials / "frame.jpg").write_bytes(b"image")
            (root / "test.json").write_text(
                json.dumps([
                    {"question_id": "q1", "materials": ["materials/clip-a.mp4", "materials/frame.jpg"]},
                    {"question_id": "q2", "materials": ["materials/clip-a.mp4"]},
                    {"question_id": "q3", "materials": None},
                ]),
                encoding="utf-8",
            )

            rows = module.discover_videos(root, root / "test.json")

            self.assertEqual([row["relative_video"] for row in rows], ["materials/clip-a.mp4", "materials/clip-b.MP4"])
            self.assertEqual(rows[0]["question_ids"], ["q1", "q2"])
            self.assertEqual(rows[1]["question_ids"], [])

    def test_select_rows_respects_limit_and_successful_resume(self) -> None:
        rows = [{"sample_id": f"ood_{index}"} for index in range(4)]

        selected = module.select_rows(rows, limit=2, completed={"ood_0"})

        self.assertEqual([row["sample_id"] for row in selected], ["ood_1"])

    def test_videofact_evidence_is_fused_before_dfs(self) -> None:
        evidence = module.detector_evidence_from_payload({
            "name": "videofact",
            "version": "b928ec9e",
            "modality": "video",
            "status": "ok",
            "label": "fake",
            "fake_score": 0.98,
            "threshold": 0.33,
            "frame_scores": [],
            "details": {"num_frames": 8},
        })

        fusion = module.fusion_from_videofact_evidence(evidence)

        self.assertEqual(evidence.name, "videofact")
        self.assertEqual(fusion.label, "fake")
        self.assertEqual(fusion.method, "videofact_only_strict_v1")
        self.assertEqual(fusion.evidence_strength, "low")

    def test_artifact_parser_returns_empty_for_final_real_without_llm_call(self) -> None:
        class FailingLLM:
            async def complete(self, **kwargs):
                raise AssertionError("artifact parser must not call the LLM for final real")

        result = asyncio.run(
            module.parse_artifacts_with_llm(
                FailingLLM(),
                raw_analysis={"proposed_verdict": "fake", "artifacts": [{"name": "Noise"}]},
                allowed_labels=["Noise"],
                final_verdict="real",
            )
        )

        self.assertEqual(result.artifact_labels, [])
        self.assertEqual(result.artifact_evidence, [])


if __name__ == "__main__":
    unittest.main()
