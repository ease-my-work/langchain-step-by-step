"""
07 - Long-term memory injected automatically (no tool call needed).

Instead of letting the model decide to call a recall tool, middleware reads the Store before
every model call and puts the facts into the system prompt.

  @dynamic_prompt memory_aware_prompt (middleware_lib):
      request.runtime.store    -> the Store
      request.runtime.context  -> Ctx (user_id, role)

Trade-off: tools = model decides, costs a round trip, scales to large memories (use search).
Injection = always present, zero extra latency, but takes prompt tokens on every call, so
keep it to a small number of facts or use a semantic search with limit=N.

Run:  python 07_auto_memory_injection.py
"""

from langchain.agents import create_agent
from langgraph.store.memory import InMemoryStore

from common import MODEL_NAME, Ctx, say
from middleware_lib import memory_aware_prompt

if __name__ == "__main__":
    store = InMemoryStore()
    store.put(("memories", "u1"), "k1", {"text": "Prefers answers with code samples"})

    agent = create_agent(
        MODEL_NAME,
        tools=[],
        middleware=[memory_aware_prompt],
        store=store,
        context_schema=Ctx,
    )
    say(agent, "How do I reverse a list?", context=Ctx(user_id="u1", role="engineer"))
