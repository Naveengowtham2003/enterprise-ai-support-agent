
class ApplicationError(Exception):
    """Base exception for application-level errors."""

    def __init__(
        self,
        message: str,
        code: str,
        status_code: int,
    ) -> None:
        self.message = message
        self.code = code
        self.status_code = status_code

        super().__init__(message)


class TicketNotFoundError(ApplicationError):
    """Raised when a requested ticket does not exist."""

    def __init__(self, ticket_id: int) -> None:
        super().__init__(
            message=f"Ticket with ID {ticket_id} was not found.",
            code="TICKET_NOT_FOUND",
            status_code=404,
        )

class UserAlreadyExistsError(ApplicationError):
    """Raised when a user attempts to register with an existing email."""

    def __init__(self) -> None:
        super().__init__(
            message="An account with this email already exists.",
            code="USER_ALREADY_EXISTS",
            status_code=409,
        )
