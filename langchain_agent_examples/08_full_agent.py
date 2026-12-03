"""
08 - Everything together: checkpointer + store + context + state + tools + middleware.

  checkpointer  -> this conversation (short-term)
  store         -> facts across conversations (long-term)
  context       -> who is calling (user_id, role)
  state_schema  -> custom State keys (user_name)
  middleware    -> memory injected into the prompt and history trimmed

The last call uses a NEW thread: short-term memory is empty, long-term memory is still there.

Run:  python 08_full_agent.py
"""

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from common import MODEL_NAME, AppState, Ctx, say, thread
from middleware_lib import memory_aware_prompt, trim_messages
from tools_lib import calculator, get_weather, recall_memory, save_memory, set_user_name, whoami

if __name__ == "__main__":
    agent = create_agent(
        model=MODEL_NAME,
        tools=[get_weather, calculator, set_user_name, whoami, save_memory, recall_memory],
        middleware=[memory_aware_prompt, trim_messages],
        state_schema=AppState,
        context_schema=Ctx,
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    ctx = Ctx(user_id="u1")

    t1 = thread()
    say(agent, "I'm Rani and I prefer metric units. Save that.", t1, context=ctx)
    say(agent, "What's 5 * 9?", t1, context=ctx)

    say(agent, "Which units do I prefer?", thread(), context=ctx)  # new thread, same user
