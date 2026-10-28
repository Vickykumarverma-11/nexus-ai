"""Request-scoped context for correlation IDs."""

from contextlib import contextmanager
from contextvars import ContextVar, Token
from uuid import uuid4

_request_id: ContextVar[str | None] = ContextVar(
    "nexus_request_id",
    default=None,
)


def get_request_id() -> str | None:
    """Return the current request ID, if one is set."""
    return _request_id.get()


@contextmanager
def request_context(request_id: str | None = None):
    """Set a request ID for a context and restore it afterwards."""
    current_id = request_id or str(uuid4())
    token: Token[str | None] = _request_id.set(current_id)

    try:
        yield current_id
    finally:
        _request_id.reset(token)
