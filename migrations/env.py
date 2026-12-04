from alembic import context
from sqlalchemy import create_engine, pool

from fruitbasket.db import metadata, postgres_url

url = postgres_url(context.config.attributes.get("database_url"))
if context.is_offline_mode():
    context.configure(url=url, target_metadata=metadata, literal_binds=True,
                      dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(url, poolclass=pool.NullPool, connect_args={"connect_timeout": 3})
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=metadata)
        with context.begin_transaction():
            context.run_migrations()
