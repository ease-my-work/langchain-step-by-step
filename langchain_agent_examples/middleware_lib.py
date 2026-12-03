"""
Reusable middleware, one of each hook style.

Decorator hooks (function form):
  @before_agent / @after_agent   once per invoke
  @before_model / @after_model   every model call. Can return state updates, or
                                 {"jump_to": "end"} to stop early
  @wrap_model_call               around the model call: edit the request, retry, fall back, cache
  @wrap_tool_call                around each tool call: error handling, auth, logging
  @dynamic_prompt                sugar: return the system prompt string for each model call
Class form (subclass AgentMiddleware) is for reusable, configurable middleware.
Order matters: the first middleware in the list is the outermost wrapper.
"""

import os
from typing import Any, Callable

from langchain.agents import AgentState
from langchain.agents.middleware import (
    ModelRequest,
    ModelResponse,
    after_model,
    before_model,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain.chat_models import init_chat_model
from langchain.messages import RemoveMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime

from common import MODEL_NAME


# --- Short-term memory trimming -------------------------------------------------
@before_model
def trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """Before each model call keep only the first message + last few.
    RemoveMessage(REMOVE_ALL_MESSAGES) followed by a list REPLACES the stored history."""
    msgs = state["messages"]
    if len(msgs) <= 6:
        return None  # None = no change
    keep = [msgs[0]] + msgs[-4:]
    return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *keep]}


@after_model
def delete_old_messages(state: AgentState, runtime: Runtime) -> dict | None:
    """Permanently remove specific messages from State after a model call.
    Caution: never leave a ToolMessage without its parent AI tool call (or vice versa);
    providers reject orphaned tool messages."""
    msgs = state["messages"]
    if len(msgs) > 20:
        return {"messages": [RemoveMessage(id=m.id) for m in msgs[:2]]}
    return None


@after_model
def log_usage(state: AgentState, runtime: Runtime) -> None:
    last = state["messages"][-1]
    print(f"   [after_model] tool_calls={len(getattr(last, 'tool_calls', []) or [])}")


# --- Long-term memory injected into the system prompt ---------------------------
@dynamic_prompt
def memory_aware_prompt(request: ModelRequest) -> str:
    """Build the system prompt per model call from context + store.
    request.runtime exposes .context, .store (and .stream_writer)."""
    rt = request.runtime
    items = rt.store.search(("memories", rt.context.user_id), limit=10) if rt.store else []
    facts = "\n".join(f"- {i.value['text']}" for i in items) or "(none)"
    return (
        f"You are a concise assistant. The user's role is {rt.context.role}.\n"
        f"Known facts about the user:\n{facts}"
    )


# --- Tool wrapping ---------------------------------------------------------------
@wrap_tool_call
def tool_error_handler(request, handler):
    """Convert tool exceptions into a ToolMessage so the model can react instead of crashing."""
    try:
        return handler(request)
    except Exception as exc:  # noqa: BLE001
        return ToolMessage(
            content=f"Tool '{request.tool_call['name']}' failed: {exc}. Try different input or tell the user.",
            tool_call_id=request.tool_call["id"],
        )


# --- Model wrapping --------------------------------------------------------------
_models: dict[str, Any] = {}


def _model(name: str):
    """Create chat models lazily so importing this file needs no API key."""
    if name not in _models:
        _models[name] = init_chat_model(name)
    return _models[name]


@wrap_model_call
def route_model(request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
    """Pick the model per call: default for short chats, a larger one for long chats."""
    large = os.environ.get("LARGE_MODEL_NAME", MODEL_NAME)
    model = _model(large) if len(request.messages) > 12 else _model(MODEL_NAME)
    return handler(request.override(model=model))  # requests are immutable -> use override()


@wrap_model_call
def retry_once(request: ModelRequest, handler):
    """Simple retry. For real use prefer the built-in retry/fallback middleware if your version has it."""
    try:
        return handler(request)
    except Exception:  # noqa: BLE001
        return handler(request)
