
from enum import Enum

from pydantic import BaseModel, EmailStr, Field


class TicketPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class TicketCreate(BaseModel):
    title: str = Field(
        min_length=5,
        max_length=120,
        description="Short title describing the support issue",
    )

    description: str = Field(
        min_length=10,
        max_length=2000,
        description="Detailed description of the issue",
    )

    priority: TicketPriority = TicketPriority.MEDIUM

    email: EmailStr
