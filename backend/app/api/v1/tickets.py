
from fastapi import APIRouter, status

from backend.app.schemas.ticket import TicketCreate

router = APIRouter(
    prefix="/tickets",
    tags=["Tickets"],
)


@router.post(
    "/",
    status_code=status.HTTP_201_CREATED,
    response_model=TicketCreate,
)
def create_ticket(ticket: TicketCreate):
    return ticket
