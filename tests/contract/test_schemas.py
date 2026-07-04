import unittest

from mhud.core.schemas import AnalysisResult


class SchemaContractTests(unittest.TestCase):
    def test_analysis_response_round_trip(self):
        payload = {
            "request_id": "abc",
            "modality": "image",
            "verdict": "fake",
            "evidence_strength": "high",
            "explanation": "Visible compositing boundary.",
            "artifacts": [{
                "name": "Blending Artifacts",
                "evidence": "halo",
                "location": "face",
                "timestamps": [],
            }],
            "fusion": {
                "label": "fake",
                "method": "omniaid_dino_v1",
                "evidence_strength": "high",
            },
            "detectors": [{
                "name": "omniaid",
                "version": "test",
                "modality": "image",
                "status": "ok",
                "label": "fake",
                "fake_score": 0.9,
            }],
            "llm": {"model": "test-vllm", "strategy": "dfs", "stages": 4},
            "timings": {"total_ms": 10.0},
            "warnings": [],
        }
        result = AnalysisResult.model_validate(payload)
        self.assertEqual(AnalysisResult.model_validate_json(result.model_dump_json()), result)


if __name__ == "__main__":
    unittest.main()
