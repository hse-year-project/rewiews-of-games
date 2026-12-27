from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

role = sa.Enum("user", "admin", name="role", schema="service")


def upgrade() -> None:
    role.create(op.get_bind())
    op.add_column(
        "users",
        sa.Column("role", role, nullable=False, server_default="user"),
        schema="service",
    )
    op.execute("UPDATE service.users SET role = 'admin'")  # base users had every right
    op.create_table(
        "model_versions",
        sa.Column("version", sa.String(length=64), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("data_until", sa.Date(), nullable=False),
        sa.Column("trained_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("games", sa.Integer(), nullable=False),
        sa.Column("series", sa.Integer(), nullable=False),
        sa.Column("params", sa.JSON(), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("version", name=op.f("pk_model_versions")),
        schema="service",
    )
    op.create_table(
        "request_log",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("method", sa.String(length=8), nullable=False),
        sa.Column("route", sa.String(length=128), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_request_log")),
        schema="service",
    )
    op.create_index(
        op.f("ix_service_request_log_created_at"), "request_log", ["created_at"], schema="service"
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_service_request_log_created_at"), "request_log", schema="service")
    op.drop_table("request_log", schema="service")
    op.drop_table("model_versions", schema="service")
    op.drop_column("users", "role", schema="service")
    role.drop(op.get_bind())
