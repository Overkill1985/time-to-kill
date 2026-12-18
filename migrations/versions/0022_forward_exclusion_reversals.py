"""forward exclusion reversals: append-only marks on exclusions made by mistake

Revision ID: 0022
Revises: 0021
Create Date: 2026-12-17
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import ttk.db.models

revision: str = "0022"
down_revision: str | Sequence[str] | None = "0021"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

APPEND_ONLY = ("forward_exclusion_reversals",)


def upgrade() -> None:
    op.create_table(
        "forward_exclusion_reversals",
        sa.Column("forward_prediction_id", sa.Integer(), nullable=False),
        sa.Column("reason", sa.String(length=200), nullable=False),
        sa.Column("reference_line", sa.Float(), nullable=True),
        sa.Column("created_at", ttk.db.models.UTCDateTime(), nullable=False),
        sa.ForeignKeyConstraint(
            ["forward_prediction_id"],
            ["forward_exclusions.forward_prediction_id"],
            name=op.f("fk_forward_exclusion_reversals_forward_prediction_id_forward_exclusions"),
        ),
        sa.PrimaryKeyConstraint(
            "forward_prediction_id", name=op.f("pk_forward_exclusion_reversals")
        ),
    )
    if op.get_bind().dialect.name != "sqlite":
        raise NotImplementedError("Add immutability triggers for this database dialect")
    for table in APPEND_ONLY:
        for action in ("UPDATE", "DELETE"):
            op.execute(
                f"CREATE TRIGGER {table}_no_{action.lower()} BEFORE {action} ON {table} "
                f"BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END"
            )


def downgrade() -> None:
    for table in APPEND_ONLY:
        for action in ("update", "delete"):
            op.execute(f"DROP TRIGGER IF EXISTS {table}_no_{action}")
    op.drop_table("forward_exclusion_reversals")
