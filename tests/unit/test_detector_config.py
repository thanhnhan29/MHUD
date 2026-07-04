import unittest

from mhud.core.config import Settings
from mhud.detectors.coordinator import DetectorCoordinator


class DetectorConfigTests(unittest.TestCase):
    def test_videofact_only_configuration(self):
        settings = Settings(
            enabled_modalities=("video",),
            dfd_enabled=False,
            videofact_enabled=True,
        )
        clients = DetectorCoordinator.from_settings(settings).clients
        self.assertEqual([client.name for client in clients], ["videofact"])


if __name__ == "__main__":
    unittest.main()
