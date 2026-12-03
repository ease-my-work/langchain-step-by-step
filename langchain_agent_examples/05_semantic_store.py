"""
05 - Store with embeddings: search by meaning.

Configure the store with an `index`:
  embed   a langchain Embeddings object (or "provider:model" via init_embeddings)
  dims    embedding dimension
  fields  which JSON fields to embed (default: the whole value)

Then store.search(ns, query="outdoor hobbies") ranks items by semantic similarity and
each hit has a `.score`. Without an index the `query` argument is ignored.

Needs an embeddings provider key (OpenAI here). For production use PostgresStore with
pgvector (see persistence.make_postgres_store).

Run:  python 05_semantic_store.py
"""

from langchain.embeddings import init_embeddings
from langgraph.store.memory import InMemoryStore

if __name__ == "__main__":
    store = InMemoryStore(
        index={
            "embed": init_embeddings("openai:text-embedding-3-small"),
            "dims": 1536,
            "fields": ["text"],
        }
    )
    ns = ("memories", "u1")
    store.put(ns, "a", {"text": "I love hiking in the Himalayas"})
    store.put(ns, "b", {"text": "My cat is called Miso"})
    store.put(ns, "c", {"text": "I deploy with Docker Compose on GCP"})

    for query in ("outdoor hobbies", "pets", "infrastructure"):
        hit = store.search(ns, query=query, limit=1)[0]
        print(f"{query!r:20} -> {hit.value['text']!r} (score={hit.score:.3f})")
