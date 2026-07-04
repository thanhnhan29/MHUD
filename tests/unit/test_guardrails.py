import unittest

from mhud.agent.guardrails import apply_hybrid_guardrail
from mhud.core.schemas import AgentDraft, ArtifactFinding, FusionResult


class GuardrailTests(unittest.TestCase):
    def fusion(self, strength: str = "low") -> FusionResult:
        return FusionResult(label="real", method="test", evidence_strength=strength)

    def draft(self, **overrides) -> AgentDraft:
        values = {
            "proposed_verdict": "fake",
            "explanation": "Visible boundary warping.",
            "artifacts": [ArtifactFinding(name="Blending Artifacts", evidence="halo", location="face")],
            "detector_alignment": "disagree",
            "override_detector": True,
            "override_reason": "Concrete facial boundary artifact",
            "reflection_supports_override": True,
        }
        values.update(overrides)
        return AgentDraft(**values)

    def test_low_strength_grounded_override_is_allowed(self):
        verdict, fusion, warnings = apply_hybrid_guardrail(self.draft(), self.fusion(), "image")
        self.assertEqual(verdict, "fake")
        self.assertTrue(fusion.overridden_by_agent)
        self.assertTrue(warnings)

    def test_medium_or_high_override_is_blocked(self):
        for strength in ("medium", "high"):
            verdict, fusion, _ = apply_hybrid_guardrail(self.draft(), self.fusion(strength), "image")
            self.assertEqual(verdict, "real")
            self.assertFalse(fusion.overridden_by_agent)

    def test_ungrounded_override_is_blocked(self):
        draft = self.draft(artifacts=[])
        verdict, _, warnings = apply_hybrid_guardrail(draft, self.fusion(), "video")
        self.assertEqual(verdict, "real")
        self.assertIn("guardrail", warnings[0])


if __name__ == "__main__":
    unittest.main()
