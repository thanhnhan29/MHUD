from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from workers.common.contracts import WorkerInferRequest, detector_evidence
from workers.common.paths import configured_path


class NativeWorkerTests(unittest.TestCase):
    def test_request_contract_has_no_pydantic_dependency(self) -> None:
        request = WorkerInferRequest.from_mapping(
            {"request_id": "abc", "media_path": "/tmp/media.mp4", "modality": "video"}
        )
        self.assertEqual(request.modality, "video")
        with self.assertRaises(ValueError):
            WorkerInferRequest.from_mapping({"request_id": "abc", "modality": "audio"})

    def test_evidence_is_api_compatible_mapping(self) -> None:
        result = detector_evidence(
            name="detector",
            version="1",
            modality="image",
            label="real",
            fake_score=0.1,
            real_score=0.9,
            threshold=0.5,
            latency_ms=12.0,
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["frame_scores"], [])

    def test_explicit_path_overrides_auto_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            expected = Path(directory) / "weights.ckpt"
            expected.touch()
            with patch.dict(os.environ, {"TEST_MODEL_PATH": str(expected)}):
                self.assertEqual(configured_path("TEST_MODEL_PATH", ["/missing"]), expected.resolve())


if __name__ == "__main__":
    unittest.main()
