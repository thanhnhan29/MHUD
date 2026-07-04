import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from mhud.agent.dfs import DeepfakeDFSAgent
from mhud.core.config import Settings
from mhud.core.schemas import DetectorEvidence
from mhud.media.manager import MediaManager
from mhud.service import ForensicAgent


class FakeDetectors:
    def __init__(self, events):
        self.events = events

    async def detect(self, media):
        self.events.append("detector_complete")
        return [DetectorEvidence(
            name="omniaid",
            version="test",
            modality="image",
            label="fake",
            fake_score=0.9,
            real_score=0.1,
            threshold=0.68,
        )]

    async def statuses(self):
        return []


class FakeLLM:
    model = "fake-vllm"

    def __init__(self, events):
        self.events = events

    async def complete(self, *, system, content, max_tokens=512, temperature=0.0):
        self.events.append("llm")
        if "planner" in system:
            return "<decision>DECOMPOSE</decision><subtasks><task>\nrole: analyst\nobjective: inspect face\nfocus: boundaries\ntype: visual\n</task></subtasks>"
        if "strict forensic reviewer" in system:
            return "No override is needed."
        if "Produce only one JSON object" in system:
            return json.dumps({
                "proposed_verdict": "fake",
                "explanation": "Detector and visual boundary evidence agree.",
                "artifacts": [{"name": "Blending Artifacts", "evidence": "halo", "location": "face", "timestamps": []}],
                "detector_alignment": "agree",
                "override_detector": False,
                "override_reason": None,
                "reflection_supports_override": False,
            })
        return "A subtle halo is visible around the face boundary."


class OrderingTests(unittest.IsolatedAsyncioTestCase):
    async def test_detector_completes_before_first_llm_call(self):
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.png"
            Image.new("RGB", (16, 16), "white").save(source)
            settings = Settings(request_root=root / "requests")
            service = ForensicAgent(
                settings=settings,
                detectors=FakeDetectors(events),
                dfs=DeepfakeDFSAgent(FakeLLM(events)),
                media_manager=MediaManager(settings),
            )
            result = await service.analyze(source)
        self.assertEqual(result.verdict, "fake")
        self.assertEqual(events[0], "detector_complete")
        self.assertGreater(events.count("llm"), 0)


if __name__ == "__main__":
    unittest.main()
