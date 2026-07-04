import asyncio
import time
import unittest

from mhud.core.schemas import DetectorEvidence, MediaAsset
from mhud.detectors.coordinator import DetectorCoordinator


class SlowClient:
    modality = "video"

    def __init__(self, name):
        self.name = name

    async def infer(self, media):
        await asyncio.sleep(0.1)
        return DetectorEvidence(name=self.name, modality="video", fake_score=0.5, label="fake")


class ConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_video_detectors_run_concurrently(self):
        coordinator = DetectorCoordinator([SlowClient("dfd-fcg"), SlowClient("videofact")])
        media = MediaAsset(
            request_id="test",
            path="/tmp/nonexistent.mp4",
            filename="x.mp4",
            modality="video",
            mime_type="video/mp4",
            size_bytes=10,
        )
        started = time.perf_counter()
        results = await coordinator.detect(media)
        elapsed = time.perf_counter() - started
        self.assertEqual(len(results), 2)
        self.assertLess(elapsed, 0.18)


if __name__ == "__main__":
    unittest.main()
