"""add ticket ownership

Revision ID: bfd66174362e
Revises: 3e920bc671ec
Create Date: 2026-12-12 11:15:30.206053

"""

"""add ticket ownership

Revision ID: bfd66174362e
Revises: 3e920bc671ec
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "bfd66174362e"
down_revision: Union[str, Sequence[str], None] = "3e920bc671ec"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Add nullable ownership column.
    op.add_column(
        "tickets",
        sa.Column("user_id", sa.Integer(), nullable=True),
    )

    # 2. Create an index for ownership queries.
    op.create_index(
        "ix_tickets_user_id",
        "tickets",
        ["user_id"],
        unique=False,
    )

    # 3. Create a named foreign key.
    op.create_foreign_key(
        "fk_tickets_user_id_users",
        "tickets",
        "users",
        ["user_id"],
        ["id"],
        ondelete="SET NULL",
    )

    # 4. Backfill ownership only when the normalized email
    #    matches exactly one registered user.
    op.execute(
        sa.text("""
            WITH unique_user_emails AS (
                SELECT
                    LOWER(BTRIM(email)) AS normalized_email,
                    MIN(id) AS user_id
                FROM users
                GROUP BY LOWER(BTRIM(email))
                HAVING COUNT(*) = 1
            )
            UPDATE tickets AS t
            SET user_id = u.user_id
            FROM unique_user_emails AS u
            WHERE LOWER(BTRIM(t.email)) = u.normalized_email
              AND t.user_id IS NULL;
        """)
    )


def downgrade() -> None:
    # Remove ownership relationship and its associated index.
    op.drop_constraint(
        "fk_tickets_user_id_users",
        "tickets",
        type_="foreignkey",
    )

    op.drop_index(
        "ix_tickets_user_id",
        table_name="tickets",
    )

    op.drop_column("tickets", "user_id")
