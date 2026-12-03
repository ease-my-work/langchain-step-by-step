"""
02 - Short-term memory with a checkpointer.

How it works
------------
Without a checkpointer every invoke() starts from an empty State.
With one, State is saved after every step under a `thread_id`. The next invoke() with
the same thread_id loads that State and appends your new message.

This file shows:
  * per-thread isolation (alice vs bob)
  * get_state          current snapshot (values, next nodes, config)
  * get_state_history  one snapshot per step, newest first
  * time travel        resume from an older checkpoint (creates a fork)
  * update_state       edit a thread's State from outside

For persistence across restarts swap InMemorySaver for SqliteSaver / PostgresSaver
(see persistence.py).

Run:  python 02_checkpointer.py
"""

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from common import MODEL_NAME, say, text_of, thread
from tools_lib import get_weather

if __name__ == "__main__":
    agent = create_agent(MODEL_NAME, tools=[get_weather], checkpointer=InMemorySaver())

    alice, bob = thread("alice"), thread("bob")
    say(agent, "Hi, my name is Alice.", alice)
    say(agent, "What is my name?", alice)  # remembers: same thread
    say(agent, "What is my name?", bob)    # does NOT: different thread

    # --- inspect saved state ---
    snap = agent.get_state(alice)
    print("\nmessages in thread alice:", len(snap.values["messages"]))
    print("next nodes to run:", snap.next, "(empty tuple = finished)")

    # --- history ---
    history = list(agent.get_state_history(alice))
    print("checkpoints:", len(history))

    # --- time travel: continue from an earlier checkpoint ---
    earlier = history[-3]
    forked = agent.invoke(None, earlier.config)  # None input = just continue from here
    print("forked reply:", text_of(forked["messages"][-1]))

    # --- edit state out-of-band (for example an admin correction) ---
    agent.update_state(alice, {"messages": [{"role": "user", "content": "(note: my name is actually Alicia)"}]})
    say(agent, "What is my name now?", alice)
