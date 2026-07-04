from workers.common.app import create_worker_app
from workers.omniaid.backend import OmniAIDBackend

app = create_worker_app(OmniAIDBackend())
