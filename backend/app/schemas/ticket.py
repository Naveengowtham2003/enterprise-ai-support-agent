
from datetime import datetime
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    model_validator,
)


class TicketPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class TicketCreate(BaseModel):
    title: str = Field(min_length=5, max_length=120)
    description: str = Field(min_length=10, max_length=2000)
    priority: TicketPriority = TicketPriority.MEDIUM
    email: EmailStr

    model_config = ConfigDict(extra="forbid")


class TicketUpdate(BaseModel):
    title: str | None = Field(
        default=None,
        min_length=5,
        max_length=120,
    )
    description: str | None = Field(
        default=None,
        min_length=10,
        max_length=2000,
    )
    priority: TicketPriority | None = None
    email: EmailStr | None = None

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def reject_explicit_nulls(self):
        for field_name in self.model_fields_set:
            if getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null")
        return self


class TicketResponse(BaseModel):
    id: int
    title: str
    description: str
    priority: TicketPriority
    email: EmailStr
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
