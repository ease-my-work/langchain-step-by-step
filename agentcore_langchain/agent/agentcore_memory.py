"""
AgentCore Memory with LangChain.

Two integrations, two jobs (same split as checkpointer vs store in LangGraph):

  AgentCoreMemorySaver  checkpointer. Automatic, short-term. Saves the conversation State per
                        (actor_id, thread_id), so a follow-up in the same session has context.
  AgentCoreMemoryStore  store. Long-term. NOTHING is written to it automatically: our
                        `save_user_message` hook sends each user message to AgentCore Memory,
                        and the service extracts preferences/facts/summaries in the background
                        (asynchronously, so they are not searchable instantly).

Namespaces used when searching must match the `namespaceTemplates` chosen when the memory was
created (scripts/01_create_memory.py): "/preferences/{actorId}/" and "/facts/{actorId}/".

Required in the invoke config:  thread_id -> AgentCore session_id,  actor_id -> AgentCore actor_id.
"""

import uuid

from langchain.agents.middleware import before_agent
from langchain.messages import HumanMessage
from langchain.tools import ToolRuntime, tool
from langgraph.config import get_config
from langgraph_checkpoint_aws import AgentCoreMemorySaver, AgentCoreMemoryStore

import settings as S


def build_memory():
    """Return (checkpointer, store). Falls back to (None, None) when no memory is configured."""
    if not (S.ENABLE_MEMORY and S.MEMORY_ID):
        return None, None
    return (
        AgentCoreMemorySaver(S.MEMORY_ID, region_name=S.REGION),
        AgentCoreMemoryStore(S.MEMORY_ID, region_name=S.REGION),
    )


@before_agent  # once per invoke, so tool loops do not save the same message repeatedly
def save_user_message(state, runtime):
    """Send the newest user message to AgentCore Memory for background extraction."""
    store = runtime.store
    if store is None:
        return None
    cfg = get_config()["configurable"]
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            # Raw events are written under (actor_id, session_id).
            store.put((cfg["actor_id"], cfg["thread_id"]), str(uuid.uuid4()), {"message": msg})
            break
    return None  # no state change


@tool
def recall_memories(query: str, runtime: ToolRuntime) -> str:
    """Search long-term memory about the current user (preferences and facts from past sessions).
    Use it before answering questions about what the user likes, uses or said earlier."""
    actor_id = runtime.config["configurable"]["actor_id"]
    lines = []
    for kind in ("preferences", "facts"):
        for hit in runtime.store.search((kind, actor_id), query=query, limit=3):
            lines.append(f"[{kind}] {hit.value}")
    return "\n".join(lines) or "No long-term memories found."
