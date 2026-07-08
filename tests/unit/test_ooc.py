import tempfile
import unittest
from pathlib import Path

from PIL import Image

from mhud.ooc.dfs import OOCDFSAgent
from mhud.ooc.media import prepare_ooc_image_content
from mhud.ooc.schemas import OOCResult


class FakeLLM:
    model = "fake-ooc"

    def __init__(self, final: str):
        self.final = final
        self.calls: list[str] = []

    async def complete(self, *, system, content, max_tokens=512, temperature=0.0):
        self.calls.append(system)
        if "planner" in system:
            return """<analysis>check caption against image</analysis>
<decision>DECOMPOSE</decision>
<subtasks>
<task>
role: visual-text consistency analyst
objective: Compare Caption 1 with the image
focus: event/action
type: visual
</task>
</subtasks>"""
        if "strict OOC reviewer" in system:
            return '{"ooc_supported": true, "conclusion": "Mismatch is material."}'
        if "out-of-context image-caption analyst" in system:
            return self.final
        return "Finding: the image does not show the claimed event. Category: Event/Action Mismatch."


class OOCTests(unittest.IsolatedAsyncioTestCase):
    def _image(self) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "sample.png"
        Image.new("RGB", (8, 8), "white").save(path)
        return path

    def test_parse_reason_result_ooc(self):
        raw = """REASON: Caption 1 claims a violent riot, but the image shows a calm indoor scene. Caption 2 also describes a meeting, so the framing is materially misleading.
RESULT: 1
TAXONOMY: Event/Action Mismatch, Sensational/Misleading Framing
FINDINGS_JSON: [{"category": "Event/Action Mismatch", "evidence": "No riot is visible.", "location": "scene", "confidence": "high"}]"""
        parsed = OOCDFSAgent._parse_response(raw)
        self.assertEqual(parsed["result"], 1)
        self.assertIn("Event/Action Mismatch", parsed["taxonomy"])
        self.assertEqual(parsed["findings"][0].category, "Event/Action Mismatch")

    def test_parse_reason_result_not_ooc(self):
        raw = """REASON: Caption 1 says the image shows a small white square, which is consistent with the image. No reference contradiction is provided.
RESULT: 0
TAXONOMY: None
FINDINGS_JSON: []"""
        parsed = OOCDFSAgent._parse_response(raw)
        result = OOCResult(
            request_id="abc",
            label="Not OOC",
            result=parsed["result"],
            explanation=parsed["reason"],
            taxonomy=parsed["taxonomy"],
            findings=parsed["findings"],
            llm={"model": "fake-ooc", "stages": 1},
        )
        self.assertEqual(result.label, "Not OOC")
        self.assertEqual(result.result, 0)

    def test_image_content_is_openai_compatible(self):
        content = prepare_ooc_image_content(self._image())
        self.assertEqual(content[0]["type"], "image_url")
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/png;base64,"))

    async def test_agent_with_fake_llm_returns_ooc(self):
        raw = """REASON: Caption 1 claims a violent riot, but the image does not show that event. The mismatch is material rather than merely missing detail.
RESULT: 1
TAXONOMY: Event/Action Mismatch
FINDINGS_JSON: [{"category": "Event/Action Mismatch", "evidence": "The claimed action is not visible.", "location": "main scene", "confidence": "medium"}]"""
        agent = OOCDFSAgent(FakeLLM(raw), max_subtasks=1, reflection=True)
        result = await agent.run(text="A violent riot is happening.", image_path=self._image())
        self.assertEqual(result.label, "OOC")
        self.assertEqual(result.result, 1)
        self.assertEqual(result.llm.model, "fake-ooc")
        self.assertGreaterEqual(result.llm.stages, 4)


if __name__ == "__main__":
    unittest.main()
