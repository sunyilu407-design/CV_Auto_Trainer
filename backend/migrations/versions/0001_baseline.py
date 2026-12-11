"""baseline schema

基线迁移：按当前 ORM 元数据建表（checkfirst，幂等）。
已有数据库（由旧版 create_all + _ensure_columns 创建）执行
`alembic stamp head` 即可纳入版本管理；之后的结构变更请新增迁移文件。

Revision ID: 0001_baseline
Revises:
"""
from alembic import op

revision = "0001_baseline"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    from models.db import Base

    Base.metadata.create_all(bind=op.get_bind(), checkfirst=True)


def downgrade() -> None:
    from models.db import Base

    Base.metadata.drop_all(bind=op.get_bind())
