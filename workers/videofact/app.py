from workers.common.app import create_worker_app
from workers.videofact.backend import VideoFACTBackend

app = create_worker_app(VideoFACTBackend())
