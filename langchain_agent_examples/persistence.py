"""
Factories for persistent checkpointers and stores (optional, used in production).

Checkpointers (same interface, pick by deployment):
  InMemorySaver                      dev / tests, lost on restart
  SqliteSaver / AsyncSqliteSaver     single node, file based      pip install langgraph-checkpoint-sqlite
  PostgresSaver / AsyncPostgresSaver production                   pip install langgraph-checkpoint-postgres "psycopg[binary,pool]"

Stores:
  InMemoryStore                      dev / tests
  PostgresStore / AsyncPostgresStore production, optional pgvector semantic search

All of the Postgres/SQLite objects are context managers: keep the `with` block open for as
long as the agent is used (for example for the lifetime of your FastAPI app via lifespan).
"""


def make_sqlite_checkpointer(path: str = "checkpoints.sqlite"):
    """
    with make_sqlite_checkpointer() as cp:
        agent = create_agent(..., checkpointer=cp)
    """
    from langgraph.checkpoint.sqlite import SqliteSaver

    return SqliteSaver.from_conn_string(path)


def make_postgres_checkpointer(db_uri: str):
    """
    with make_postgres_checkpointer("postgresql://user:pw@host:5432/db") as cp:
        cp.setup()          # creates tables; run once (idempotent)
        agent = create_agent(..., checkpointer=cp)
    Async variant: langgraph.checkpoint.postgres.aio.AsyncPostgresSaver (use `async with` + `await cp.setup()`).
    """
    from langgraph.checkpoint.postgres import PostgresSaver

    return PostgresSaver.from_conn_string(db_uri)


def make_postgres_store(db_uri: str, with_vectors: bool = False):
    """
    with make_postgres_store(URI, with_vectors=True) as store:
        store.setup()       # once; creates tables (+ pgvector index when `index` is set)
        agent = create_agent(..., store=store)
    """
    from langgraph.store.postgres import PostgresStore

    index = None
    if with_vectors:
        from langchain.embeddings import init_embeddings

        index = {"embed": init_embeddings("openai:text-embedding-3-small"), "dims": 1536}
    return PostgresStore.from_conn_string(db_uri, index=index)
