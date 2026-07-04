import os
import unittest


@unittest.skipUnless(os.getenv("MHUD_E2E_FILE"), "Set MHUD_E2E_FILE for configured GPU smoke test")
class GPUSmokeTests(unittest.TestCase):
    def test_configured_media(self):
        from mhud import MHUDClient

        result = MHUDClient(
            os.getenv("MHUD_E2E_SERVER", "http://127.0.0.1:8080"),
            os.getenv("MHUD_API_KEY") or None,
        ).analyze(os.environ["MHUD_E2E_FILE"])
        self.assertIn(result.verdict, {"real", "fake"})
        self.assertTrue(result.detectors)
        self.assertGreater(result.llm.stages, 0)


if __name__ == "__main__":
    unittest.main()
