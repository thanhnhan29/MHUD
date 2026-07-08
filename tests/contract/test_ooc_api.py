import importlib.util
import tempfile
import unittest
from pathlib import Path


HAS_API_DEPS = bool(importlib.util.find_spec("fastapi") and importlib.util.find_spec("multipart"))


@unittest.skipUnless(HAS_API_DEPS, "FastAPI test dependencies are not installed")
class OOCAPITests(unittest.IsolatedAsyncioTestCase):
    async def test_ooc_endpoint_accepts_text_image_and_reference(self):
        import httpx
        from PIL import Image

        from mhud.api.app import create_app
        from mhud.core.config import Settings
        from mhud.core.schemas import AnalysisResult, DetectorEvidence, FusionResult, LLMInfo
        from mhud.media.manager import MediaManager
        from mhud.ooc.schemas import OOCLLMInfo, OOCResult

        class Detectors:
            async def statuses(self):
                return []

        class LLM:
            model = "fake"

            async def ready(self):
                return True

        class DFS:
            llm = LLM()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "input.png"
            Image.new("RGB", (8, 8), "white").save(image_path)
            settings = Settings(api_key=None, request_root=root / "requests")

            class Agent:
                detectors = Detectors()
                dfs = DFS()
                media_manager = MediaManager(settings)

                async def analyze_asset(self, asset):
                    detector = DetectorEvidence(name="omniaid", modality="image", label="real", fake_score=0.1)
                    fusion = FusionResult(label="real", method="test", evidence_strength="high")
                    return AnalysisResult(
                        request_id=asset.request_id,
                        modality="image",
                        verdict="real",
                        evidence_strength="high",
                        explanation="No clear artifacts.",
                        fusion=fusion,
                        detectors=[detector],
                        llm=LLMInfo(model="fake", stages=4),
                    )

            class OOCAgent:
                async def run(self, *, text, image_path, reference_text=None, request_id=None):
                    self.seen = (text, reference_text, Path(image_path).is_file())
                    return OOCResult(
                        request_id=request_id or "abc",
                        label="OOC",
                        result=1,
                        explanation="Caption 1 conflicts with the reference and image.",
                        taxonomy=["Event/Action Mismatch"],
                        findings=[],
                        llm=OOCLLMInfo(model="fake-ooc", stages=3),
                    )

            agent = Agent()
            ooc_agent = OOCAgent()
            transport = httpx.ASGITransport(app=create_app(settings, agent, ooc_agent))
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.post(
                    "/v1/ooc/analyze",
                    data={"text": "Caption 1", "reference_text": "Caption 2"},
                    files={"file": ("input.png", image_path.read_bytes(), "image/png")},
                )

            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["label"], "OOC")
            self.assertEqual(body["result"], 1)
            self.assertEqual(body["llm"]["model"], "fake-ooc")
            self.assertEqual(ooc_agent.seen, ("Caption 1", "Caption 2", True))


if __name__ == "__main__":
    unittest.main()
