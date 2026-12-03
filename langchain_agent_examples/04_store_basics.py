"""
04 - Long-term memory: the Store API on its own (no LLM, no API key needed).

A Store is a namespaced key/value database shared ACROSS threads:

  store.put(namespace: tuple[str, ...], key: str, value: dict)
  store.get(namespace, key)                         -> Item(value, key, namespace, created_at, updated_at)
  store.search(namespace_prefix, query=None, filter=None, limit=10, offset=0)
  store.delete(namespace, key)
  store.list_namespaces(prefix=..., max_depth=...)

The namespace is like a folder path, for example ("memories", user_id), which isolates each
user's data. search() takes a namespace PREFIX, so ("memories",) would search all users.

Run:  python 04_store_basics.py
"""

from langgraph.store.memory import InMemoryStore

if __name__ == "__main__":
    store = InMemoryStore()
    ns = ("memories", "u1")

    store.put(ns, "m1", {"text": "Prefers Python", "kind": "preference"})
    store.put(ns, "m2", {"text": "Works on the billing service", "kind": "project"})
    store.put(("memories", "u2"), "m1", {"text": "Another user's data"})

    print("get          :", store.get(ns, "m1").value)
    print("search all   :", [i.value for i in store.search(ns)])
    print("filter       :", [i.value for i in store.search(ns, filter={"kind": "project"})])
    print("namespaces   :", store.list_namespaces(prefix=("memories",)))

    store.delete(ns, "m2")
    print("after delete :", [i.key for i in store.search(ns)])
