"""Users and predictions.

Revision ID: 0001
Revises:
Create Date: 2026-12-23
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("username", sa.String(length=64), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_users")),
        sa.UniqueConstraint("username", name=op.f("uq_users_username")),
        schema="service",
    )
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("appid", sa.Integer(), nullable=False),
        sa.Column("forecast_week", sa.Date(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["service.users.id"],
            name=op.f("fk_predictions_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_predictions")),
        schema="service",
    )
    op.create_index(
        op.f("ix_service_predictions_appid"), "predictions", ["appid"], schema="service"
    )
    op.create_index(
        op.f("ix_service_predictions_user_id"), "predictions", ["user_id"], schema="service"
    )
    op.create_table(
        "prediction_items",
        sa.Column("prediction_id", sa.Integer(), nullable=False),
        sa.Column("type", sa.String(length=128), nullable=False),
        sa.Column("share", sa.Float(), nullable=False),
        sa.Column("last_share", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(
            ["prediction_id"],
            ["service.predictions.id"],
            name=op.f("fk_prediction_items_prediction_id_predictions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("prediction_id", "type", name=op.f("pk_prediction_items")),
        schema="service",
    )


def downgrade() -> None:
    op.drop_table("prediction_items", schema="service")
    op.drop_index(op.f("ix_service_predictions_user_id"), "predictions", schema="service")
    op.drop_index(op.f("ix_service_predictions_appid"), "predictions", schema="service")
    op.drop_table("predictions", schema="service")
    op.drop_table("users", schema="service")
