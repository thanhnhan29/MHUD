import unittest

from mhud.core.config import FusionThresholds
from mhud.core.errors import DetectorUnavailableError
from mhud.core.schemas import DetectorEvidence
from mhud.detectors.fusion import fuse_image, fuse_video


def evidence(name: str, modality: str, score: float | None, status: str = "ok") -> DetectorEvidence:
    return DetectorEvidence(
        name=name,
        modality=modality,
        status=status,
        fake_score=score,
        label=("fake" if score is not None and score >= 0.5 else "real") if status == "ok" else None,
    )


class FusionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.thresholds = FusionThresholds()

    def test_image_boundary_and_strength(self):
        boundary = fuse_image([evidence("omniaid", "image", 0.68)], self.thresholds)
        self.assertEqual(boundary.label, "fake")
        self.assertEqual(boundary.evidence_strength, "low")
        high_real = fuse_image([evidence("omniaid", "image", 0.10)], self.thresholds)
        self.assertEqual((high_real.label, high_real.evidence_strength), ("real", "high"))

    def test_video_dfd_low_and_high(self):
        low = fuse_video([
            evidence("dfd-fcg", "video", 0.30),
            evidence("videofact", "video", 0.20),
        ], self.thresholds)
        self.assertEqual((low.label, low.details["decision_reason"]), ("real", "dfd_score_low_real"))
        high = fuse_video([
            evidence("dfd-fcg", "video", 0.70),
            evidence("videofact", "video", 0.80),
        ], self.thresholds)
        self.assertEqual((high.label, high.evidence_strength), ("fake", "high"))

    def test_video_mid_uses_videofact(self):
        fake = fuse_video([
            evidence("dfd-fcg", "video", 0.46),
            evidence("videofact", "video", 0.60),
        ], self.thresholds)
        real = fuse_video([
            evidence("dfd-fcg", "video", 0.46),
            evidence("videofact", "video", 0.40),
        ], self.thresholds)
        self.assertEqual(fake.label, "fake")
        self.assertEqual(real.label, "real")

    def test_video_dfd_only_is_low_strength(self):
        result = fuse_video([evidence("dfd-fcg", "video", 0.70)], self.thresholds)
        self.assertEqual(result.label, "fake")
        self.assertEqual(result.evidence_strength, "low")
        self.assertEqual(result.method, "dfd_only_calibrated_v1")

    def test_video_missing_dfd_uses_strict_threshold(self):
        fake = fuse_video([evidence("videofact", "video", 0.95)], self.thresholds)
        real = fuse_video([evidence("videofact", "video", 0.949)], self.thresholds)
        self.assertEqual(fake.label, "fake")
        self.assertEqual(real.label, "real")
        self.assertEqual(fake.evidence_strength, "low")

    def test_all_failed_is_not_default_real(self):
        with self.assertRaises(DetectorUnavailableError):
            fuse_video([evidence("dfd-fcg", "video", None, "error")], self.thresholds)


if __name__ == "__main__":
    unittest.main()
