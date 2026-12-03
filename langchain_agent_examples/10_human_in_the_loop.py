"""
10 - Human-in-the-loop: pause before a risky tool call and wait for a decision.

How it works
------------
1. HumanInTheLoopMiddleware(interrupt_on={...}) watches tool calls.
2. When a matching call is proposed the graph PAUSES. The state is saved in the checkpointer,
   so a checkpointer is REQUIRED.
3. invoke() returns a dict containing "__interrupt__" with the pending action(s).
4. You resume with Command(resume={"decisions": [...]}) on the SAME thread_id.

Decision shapes:
  {"type": "approve"}
  {"type": "reject", "message": "Not allowed"}
  {"type": "edit", "edited_action": {"name": "delete_records", "args": {"table": "tmp"}}}

interrupt_on values: True (all decisions), False (no approval), or
{"allowed_decisions": [...]} to restrict what the reviewer can do.

Run:  python 10_human_in_the_loop.py
"""

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from common import MODEL_NAME, text_of, thread
from tools_lib import delete_records, get_weather

if __name__ == "__main__":
    agent = create_agent(
        MODEL_NAME,
        tools=[delete_records, get_weather],
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "delete_records": {"allowed_decisions": ["approve", "edit", "reject"]},
                    "get_weather": False,
                },
                description_prefix="Approval required",
            )
        ],
        checkpointer=InMemorySaver(),
    )
    cfg = thread("hitl")

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Delete all rows from the 'logs' table."}]}, cfg
    )

    if "__interrupt__" in result:
        print("PAUSED:", result["__interrupt__"][0].value)
        # In a real app this decision comes from a UI or API call, possibly hours later.
        result = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)

    print("AGENT:", text_of(result["messages"][-1]))
