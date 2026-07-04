class MHUDError(RuntimeError):
    """Base error with an HTTP-safe message."""


class MediaValidationError(MHUDError):
    pass


class DetectorUnavailableError(MHUDError):
    pass


class LLMResponseError(MHUDError):
    pass
