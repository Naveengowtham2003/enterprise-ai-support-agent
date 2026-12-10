
from contextvars import ContextVar


# Stores the request ID for the current execution context.
request_id_var: ContextVar[str] = ContextVar(
    "request_id",
    default="-",
)
