import os
from functools import lru_cache

from sqlalchemy import (Column, DateTime, Integer, LargeBinary, MetaData, String, Table,
                        Text, create_engine, delete, select, text, update)
from sqlalchemy.dialects.postgresql import JSONB, UUID, insert
from sqlalchemy.engine import make_url

metadata = MetaData()
snapshots = Table(
    "snapshots", metadata,
    Column("id", UUID(as_uuid=False), primary_key=True),
    Column("captured_at", DateTime(timezone=True), nullable=False, index=True),
    Column("image", LargeBinary, nullable=False),
    Column("frame_sha256", String(64), nullable=False),
    Column("width", Integer, nullable=False),
    Column("height", Integer, nullable=False),
    Column("source", String(8), nullable=False),
    Column("profile", String(12), nullable=False),
    Column("model", JSONB, nullable=False),
    Column("detections", JSONB, nullable=False),
    Column("contours", JSONB, nullable=False),
    Column("counts", JSONB, nullable=False),
    Column("target", JSONB),
    Column("idempotency_key", Text, nullable=False, unique=True),
    Column("nutrition", JSONB),
)
FIELDS = [column for column in snapshots.c if column.name not in {"image", "idempotency_key"}]


def postgres_url(value=None):
    url = make_url(value or os.environ["DATABASE_URL"])
    if url.drivername in ("postgres", "postgresql"):
        url = url.set(drivername="postgresql+psycopg")
    if url.drivername != "postgresql+psycopg":
        raise ValueError("DATABASE_URL должен указывать на PostgreSQL через psycopg.")
    return url


@lru_cache(maxsize=1)
def default_store():
    return Store(postgres_url())


class Store:
    def __init__(self, url):
        self.engine = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 3})

    def ready(self):
        with self.engine.connect() as connection:
            connection.execute(select(snapshots.c.id).limit(0))

    def save(self, record):
        statement = (insert(snapshots).values(**record)
                     .on_conflict_do_nothing(index_elements=[snapshots.c.idempotency_key])
                     .returning(snapshots.c.id))
        with self.engine.begin() as connection:
            snapshot_id = connection.execute(statement).scalar_one_or_none()
            if snapshot_id is None:
                return connection.execute(select(snapshots.c.id).where(
                    snapshots.c.idempotency_key == record["idempotency_key"])).scalar_one()
            return snapshot_id

    def by_key(self, key):
        with self.engine.connect() as connection:
            return connection.execute(select(snapshots.c.id).where(
                snapshots.c.idempotency_key == key)).scalar_one_or_none()

    def get(self, snapshot_id):
        statement = select(*FIELDS).where(snapshots.c.id == snapshot_id)
        with self.engine.connect() as connection:
            return connection.execute(statement).mappings().one_or_none()

    def image(self, snapshot_id):
        statement = select(snapshots.c.image).where(snapshots.c.id == snapshot_id)
        with self.engine.connect() as connection:
            return connection.execute(statement).scalar_one_or_none()

    def history(self, full=False):
        columns = FIELDS if full else [snapshots.c.id, snapshots.c.captured_at, snapshots.c.source,
                                      snapshots.c.profile, snapshots.c.counts, snapshots.c.target]
        statement = select(*columns).order_by(snapshots.c.captured_at.desc(), snapshots.c.id.desc())
        if not full:
            statement = statement.limit(100)
        with self.engine.connect() as connection:
            return connection.execute(statement).mappings().all()

    def set_nutrition(self, snapshot_id, nutrition):
        with self.engine.begin() as connection:
            result = connection.execute(update(snapshots).where(snapshots.c.id == snapshot_id).values(nutrition=nutrition))
            return result.rowcount == 1

    def clear_history(self):
        with self.engine.begin() as connection:
            # Order the clear against saves, including the lookup after an idempotency conflict.
            connection.execute(text("LOCK TABLE snapshots IN SHARE ROW EXCLUSIVE MODE"))
            connection.execute(delete(snapshots))
