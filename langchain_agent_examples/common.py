"""
Shared helpers, context and state types used by every example.

MENTAL MODEL (read this first)
--------------------------------------------------------------------------
create_agent(...) builds a LangGraph graph that loops:

  [before_agent] -> [before_model] -> MODEL -> [after_model] -> TOOLS -> MODEL ... -> [after_agent]
                      (wrap_model_call wraps MODEL; wrap_tool_call wraps each tool)

Four places hold data. Mixing them up is the most common source of confusion:

  | What         | Lifetime                  | Scope         | You pass it as                          |
  |--------------|---------------------------|---------------|-----------------------------------------|
  | State        | one thread (conversation) | per thread    | state_schema= / invoke({"messages": ..})|
  | Checkpointer | persists State            | per thread_id | checkpointer= + config thread_id        |
  | Store        | forever, across threads   | per namespace | store=                                  |
  | Context      | one invoke() call         | per call      | context_schema= + invoke(context=...)   |

  * Short-term memory = State + Checkpointer (message history of one thread_id)
  * Long-term memory  = Store (facts that outlive any one conversation)
  * Context           = read-only per-run info (user_id, tenant, role)
"""

import os
import uuid
from dataclasses import dataclass

from langchain.agents import AgentState

# "provider:model" string understood by init_chat_model / create_agent.
# Override with:  export MODEL_NAME="openai:gpt-4.1"
MODEL_NAME = os.environ.get("MODEL_NAME", "anthropic:claude-sonnet-5-5")


@dataclass
class Ctx:
    """Per-invoke, read-only context. Passed via agent.invoke(..., context=Ctx(...)).
    Tools and middleware read it from runtime.context. It is NOT saved in the checkpoint."""
    user_id: str
    role: str = "member"


class AppState(AgentState):
    """Custom State schema. `messages` comes from AgentState; add your own keys.
    Everything in State is saved by the checkpointer."""
    user_name: str


def thread(thread_id: str | None = None) -> dict:
    """The `config` that selects which conversation (checkpoint thread) to use."""
    return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}


def text_of(message) -> str:
    """Final text of an AIMessage (content may be a str or a list of content blocks)."""
    t = getattr(message, "text", None)
    if callable(t):  # older langchain-core exposes .text() as a method
        t = t()
    if isinstance(t, str) and t:
        return t
    c = message.content
    return c if isinstance(c, str) else "".join(b.get("text", "") for b in c if isinstance(b, dict))


def say(agent, text: str, config: dict | None = None, **kwargs) -> str:
    """Send one user message, print and return the assistant's final text."""
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config, **kwargs)
    reply = text_of(result["messages"][-1])
    print(f"\nUSER: {text}\nAGENT: {reply}")
    return reply
