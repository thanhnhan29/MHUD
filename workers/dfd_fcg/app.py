from workers.common.app import create_worker_app
from workers.dfd_fcg.backend import DFDFCGBackend

app = create_worker_app(DFDFCGBackend())
