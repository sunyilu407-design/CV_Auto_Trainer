"""add task checkpoint columns for cross-machine resume

Revision ID: 0002_task_checkpoint
Revises: 0001_baseline
"""
from alembic import op
import sqlalchemy as sa

revision = "0002_task_checkpoint"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None


def _existing_columns(table: str) -> set[str]:
    insp = sa.inspect(op.get_bind())
    if table not in insp.get_table_names():
        return set()
    return {c["name"] for c in insp.get_columns(table)}


def upgrade() -> None:
    cols = _existing_columns("tasks")
    with op.batch_alter_table("tasks") as batch_op:
        if "current_stage" not in cols:
            batch_op.add_column(sa.Column("current_stage", sa.String(), nullable=True, server_default="upload"))
        if "completed_stages" not in cols:
            batch_op.add_column(sa.Column("completed_stages", sa.JSON(), nullable=True))
        if "workflow_state" not in cols:
            batch_op.add_column(sa.Column("workflow_state", sa.JSON(), nullable=True))
        if "created_on_device" not in cols:
            batch_op.add_column(sa.Column("created_on_device", sa.String(), nullable=True))
        if "split_stats" not in cols:
            batch_op.add_column(sa.Column("split_stats", sa.JSON(), nullable=True))
        if "quality_report" not in cols:
            batch_op.add_column(sa.Column("quality_report", sa.JSON(), nullable=True))


def downgrade() -> None:
    cols = _existing_columns("tasks")
    with op.batch_alter_table("tasks") as batch_op:
        for name in ("created_on_device", "workflow_state", "completed_stages", "current_stage"):
            if name in cols:
                batch_op.drop_column(name)
