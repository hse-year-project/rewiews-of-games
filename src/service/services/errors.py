class ServiceError(Exception):
    """An expected failure; the app answers it with ErrorOut and this status."""

    status_code = 400
    code = "bad_request"

    def __init__(self, detail: str, code: str | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        if code:
            self.code = code


class Unauthorized(ServiceError):
    status_code, code = 401, "not_authenticated"


class Forbidden(ServiceError):
    status_code, code = 403, "forbidden"


class NotFound(ServiceError):
    status_code, code = 404, "not_found"


class Conflict(ServiceError):
    status_code, code = 409, "conflict"


class Unavailable(ServiceError):
    status_code, code = 503, "unavailable"
