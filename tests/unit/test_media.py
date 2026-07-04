import tempfile
import unittest
from pathlib import Path

from PIL import Image

from mhud.core.config import Settings
from mhud.core.errors import MediaValidationError
from mhud.media.manager import MediaManager, sniff_media


class MediaTests(unittest.TestCase):
    def test_sniffs_content_and_cleans_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "misleading.bin"
            Image.new("RGB", (8, 8), "white").save(source, format="PNG")
            manager = MediaManager(Settings(request_root=root / "requests"))
            asset = manager.ingest_path(source)
            self.assertEqual((asset.modality, asset.mime_type), ("image", "image/png"))
            workspace = Path(asset.path).parent
            self.assertTrue(workspace.exists())
            manager.cleanup(asset)
            self.assertFalse(workspace.exists())

    def test_rejects_unknown_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jpg"
            path.write_bytes(b"not an image")
            with self.assertRaises(MediaValidationError):
                sniff_media(path)

    def test_enforces_image_size_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "image.png"
            Image.new("RGB", (8, 8), "white").save(source)
            manager = MediaManager(Settings(request_root=root / "requests", image_max_bytes=10))
            with self.assertRaises(MediaValidationError):
                manager.ingest_path(source)


if __name__ == "__main__":
    unittest.main()
