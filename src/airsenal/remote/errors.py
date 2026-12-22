"""Errors raised when a request to an external service fails."""


class RemoteError(RuntimeError):
    """A request to an external service failed."""


class RemoteConnectionError(RemoteError):
    """The service could not be reached."""


class RemoteHTTPError(RemoteError):
    """The service returned an error status code."""

    def __init__(self, msg: str, status_code: int | None = None) -> None:
        super().__init__(msg)
        self.status_code = status_code
