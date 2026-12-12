
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.dependencies import get_current_user
from backend.app.core.exceptions import TicketNotFoundError
from backend.app.db.dependencies import get_db
from backend.app.db.transactions import commit_or_rollback
from backend.app.models.ticket import Ticket
from backend.app.models.user import User, UserRole
from backend.app.schemas.ticket import (
    TicketCreate,
    TicketResponse,
    TicketUpdate,
)

router = APIRouter(prefix="/tickets", tags=["Tickets"])

VALID_ROLES = {
    UserRole.CUSTOMER.value,
    UserRole.SUPPORT_AGENT.value,
    UserRole.ADMIN.value,
}


def validate_user_role(current_user: User) -> None:
    if current_user.role not in VALID_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid user role.",
        )


def ensure_ticket_access(ticket: Ticket, current_user: User) -> None:
    validate_user_role(current_user)

    if current_user.role == UserRole.CUSTOMER.value:
        if ticket.user_id != current_user.id:
            raise TicketNotFoundError(ticket.id)


@router.post(
    "/",
    status_code=status.HTTP_201_CREATED,
    response_model=TicketResponse,
)
def create_ticket(
    ticket: TicketCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    validate_user_role(current_user)

    new_ticket = Ticket(
        **ticket.model_dump(),
        user_id=current_user.id,
    )

    db.add(new_ticket)
    commit_or_rollback(db)
    db.refresh(new_ticket)

    return new_ticket


@router.get("/", response_model=list[TicketResponse])
def get_tickets(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    validate_user_role(current_user)

    statement = select(Ticket)

    if current_user.role == UserRole.CUSTOMER.value:
        statement = statement.where(
            Ticket.user_id == current_user.id
        )

    statement = (
        statement
        .order_by(Ticket.id.desc())
        .offset(skip)
        .limit(limit)
    )

    return db.scalars(statement).all()


@router.get("/{ticket_id}", response_model=TicketResponse)
def get_ticket(
    ticket_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    statement = select(Ticket).where(Ticket.id == ticket_id)
    ticket = db.scalar(statement)

    if ticket is None:
        raise TicketNotFoundError(ticket_id)

    ensure_ticket_access(ticket, current_user)

    return ticket


@router.patch("/{ticket_id}", response_model=TicketResponse)
def update_ticket(
    ticket_id: int,
    ticket_data: TicketUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    statement = select(Ticket).where(Ticket.id == ticket_id)
    ticket = db.scalar(statement)

    if ticket is None:
        raise TicketNotFoundError(ticket_id)

    ensure_ticket_access(ticket, current_user)

    update_data = ticket_data.model_dump(exclude_unset=True)

    for field, value in update_data.items():
        setattr(ticket, field, value)

    commit_or_rollback(db)
    db.refresh(ticket)

    return ticket


@router.delete(
    "/{ticket_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_ticket(
    ticket_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    statement = select(Ticket).where(Ticket.id == ticket_id)
    ticket = db.scalar(statement)

    if ticket is None:
        raise TicketNotFoundError(ticket_id)

    ensure_ticket_access(ticket, current_user)

    db.delete(ticket)
    commit_or_rollback(db)

    return None
