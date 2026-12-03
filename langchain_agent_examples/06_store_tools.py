"""
06 - Long-term memory via tools: the agent decides when to save and recall.

How it works
------------
* store=store on create_agent exposes the store as runtime.store inside tools and middleware.
* save_memory / recall_memory (tools_lib) write and read ("memories", user_id).
* The user_id comes from Context, so every user gets a private namespace.
* There is NO checkpointer here: the second question runs in a brand-new conversation, yet
  the agent still knows the answer because it is in the Store.

Run:  python 06_store_tools.py
"""

from langchain.agents import create_agent
from langgraph.store.memory import InMemoryStore

from common import MODEL_NAME, Ctx, say
from tools_lib import recall_memory, save_memory

if __name__ == "__main__":
    store = InMemoryStore()
    agent = create_agent(
        MODEL_NAME,
        tools=[save_memory, recall_memory],
        store=store,
        context_schema=Ctx,
        system_prompt="You have long-term memory tools. Save lasting facts; recall before personal answers.",
    )
    ctx = Ctx(user_id="u1")

    say(agent, "Remember that I deploy everything with Docker Compose on GCP.", context=ctx)
    say(agent, "How do I usually deploy?", context=ctx)  # new run, memory still there

    print("\nraw store content:", [i.value for i in store.search(("memories", "u1"))])
