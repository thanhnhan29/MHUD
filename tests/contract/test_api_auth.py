import importlib.util
import tempfile
import unittest
from pathlib import Path


HAS_API_DEPS = bool(importlib.util.find_spec("fastapi") and importlib.util.find_spec("multipart"))


@unittest.skipUnless(HAS_API_DEPS, "FastAPI test dependencies are not installed")
class APIAuthTests(unittest.IsolatedAsyncioTestCase):
    async def test_models_requires_configured_bearer_token(self):
        import httpx

        from mhud.api.app import create_app
        from mhud.core.config import Settings

        class Detectors:
            async def statuses(self):
                return []

        class LLM:
            async def ready(self):
                return True

        class DFS:
            llm = LLM()

        class Agent:
            detectors = Detectors()
            dfs = DFS()

        app = create_app(Settings(api_key="secret"), Agent())
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            self.assertEqual((await client.get("/v1/models")).status_code, 401)
            response = await client.get("/v1/models", headers={"Authorization": "Bearer secret"})
            self.assertEqual(response.status_code, 200)

    async def test_multipart_analysis_uses_and_cleans_request_workspace(self):
        import httpx
        from PIL import Image

        from mhud.api.app import create_app
        from mhud.core.config import Settings
        from mhud.core.schemas import AnalysisResult, DetectorEvidence, FusionResult, LLMInfo
        from mhud.media.manager import MediaManager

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
                    self.assert_asset_exists = Path(asset.path).is_file()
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

            agent = Agent()
            transport = httpx.ASGITransport(app=create_app(settings, agent))
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.post(
                    "/v1/analyze",
                    files={"file": ("input.png", image_path.read_bytes(), "image/png")},
                )
            self.assertEqual(response.status_code, 200)
            self.assertTrue(agent.assert_asset_exists)
            request_root = settings.request_root
            self.assertFalse(request_root.exists() and any(request_root.iterdir()))


if __name__ == "__main__":
    unittest.main()
