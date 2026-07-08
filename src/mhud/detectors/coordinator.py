from __future__ import annotations

import asyncio

from mhud.core.config import Settings
from mhud.core.schemas import DetectorEvidence, MediaAsset, ModelStatus
from mhud.detectors.client import DetectorWorkerClient


class DetectorCoordinator:
    def __init__(self, clients: list[DetectorWorkerClient]) -> None:
        self.clients = clients

    @classmethod
    def from_settings(cls, settings: Settings) -> "DetectorCoordinator":
        clients: list[DetectorWorkerClient] = []
        if "image" in settings.enabled_modalities and settings.omniaid_url:
            clients.append(
                DetectorWorkerClient(
                    name="omniaid",
                    version="60965f48",
                    modality="image",
                    url=settings.omniaid_url,
                    license_name="MIT",
                    timeout=settings.detector_timeout,
                )
            )
        if "video" in settings.enabled_modalities and settings.dfd_enabled and settings.dfd_url:
            clients.append(
                DetectorWorkerClient(
                    name="dfd-fcg",
                    version="3c0b8408",
                    modality="video",
                    url=settings.dfd_url,
                    license_name="license-unverified",
                    timeout=settings.detector_timeout,
                )
            )
        if "video" in settings.enabled_modalities and settings.videofact_enabled and settings.videofact_url:
            clients.append(
                DetectorWorkerClient(
                    name="videofact",
                    version="b928ec9e",
                    modality="video",
                    url=settings.videofact_url,
                    license_name="CC-BY-NC-4.0",
                    timeout=settings.detector_timeout,
                )
            )
        return cls(clients)

    async def detect(
        self, 
        media: MediaAsset,
        use_omniaid: bool = True,
        use_dfd: bool = True,
        use_videofact: bool = True
    ) -> list[DetectorEvidence]:
        selected = []
        for client in self.clients:
            if client.modality == media.modality:
                # Kiểm tra công tắc trước khi đưa vào danh sách chạy
                if client.name == "omniaid" and not use_omniaid:
                    continue
                if client.name == "dfd-fcg" and not use_dfd:
                    continue
                if client.name == "videofact" and not use_videofact:
                    continue
                selected.append(client)
                
        if not selected:
            return []
        return list(await asyncio.gather(*(client.infer(media) for client in selected)))

    async def statuses(self) -> list[ModelStatus]:
        if not self.clients:
            return []
        return list(await asyncio.gather(*(client.status() for client in self.clients)))
