"""Create PostgreSQL snapshot storage."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql as pg

revision = "20261205_01"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "snapshots",
        sa.Column("id", pg.UUID(as_uuid=False), primary_key=True),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("image", sa.LargeBinary, nullable=False),
        sa.Column("frame_sha256", sa.String(64), nullable=False),
        sa.Column("width", sa.Integer, nullable=False),
        sa.Column("height", sa.Integer, nullable=False),
        sa.Column("source", sa.String(8), nullable=False),
        sa.Column("profile", sa.String(12), nullable=False),
        sa.Column("model", pg.JSONB, nullable=False),
        sa.Column("detections", pg.JSONB, nullable=False),
        sa.Column("contours", pg.JSONB, nullable=False),
        sa.Column("counts", pg.JSONB, nullable=False),
        sa.Column("target", pg.JSONB),
        sa.Column("idempotency_key", sa.Text, nullable=False, unique=True),
        sa.Column("nutrition", pg.JSONB),
    )
    op.create_index("ix_snapshots_captured_at", "snapshots", ["captured_at"])


def downgrade():
    op.drop_table("snapshots")
