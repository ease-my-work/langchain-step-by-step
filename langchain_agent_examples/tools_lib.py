"""
Every way to define a tool. Imported by the demo files.

A tool is a function the model may call. The model sees: the name, the docstring
(this IS the description, so write a good one) and the typed arguments.
"""

import ast
import operator
import uuid

from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command
from pydantic import BaseModel, Field

from common import AppState, Ctx


# 1. Simplest form: type hints + docstring -------------------------------------
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It is always sunny in {city}."  # fake data


# 2. Explicit pydantic schema: richer descriptions, validation, custom name -------
class CalcInput(BaseModel):
    expression: str = Field(description="Arithmetic expression such as '2 * (3 + 4)'")


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


@tool("calculator", args_schema=CalcInput)  # custom tool name + explicit schema
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression."""
    return str(_safe_eval(ast.parse(expression, mode="eval").body))


# 3. Async tool: use `async def`; call the agent with ainvoke / astream ----------
@tool
async def fetch_status(service: str) -> str:
    """Check the status of an internal service."""
    return f"{service}: healthy"


# 4. A tool that raises. By default the exception propagates and the run fails.
#    See middleware_lib.tool_error_handler to turn errors into model-visible messages.
@tool
def flaky_lookup(key: str) -> str:
    """Look something up (fails for key 'bad')."""
    if key == "bad":
        raise ValueError("backend unavailable")
    return f"value-for-{key}"


# 5. Tool that reads runtime info via ToolRuntime ---------------------------------
#    The `runtime` argument is injected by LangChain and HIDDEN from the model.
#      runtime.state          current graph State (read)
#      runtime.context        per-invoke immutable context
#      runtime.store          the long-term Store
#      runtime.config         RunnableConfig (thread_id etc.)
#      runtime.tool_call_id   id needed to build a ToolMessage
#      runtime.stream_writer  emit custom stream events
@tool
def whoami(runtime: ToolRuntime[Ctx, AppState]) -> str:
    """Return who the current user is."""
    name = runtime.state.get("user_name", "unknown")
    return f"user_id={runtime.context.user_id}, role={runtime.context.role}, name={name}"


# 6. Tool that WRITES State by returning Command(update=...) ----------------------
#    Include a ToolMessage for runtime.tool_call_id, or the model's tool call stays
#    unanswered and the next model call errors.
@tool
def set_user_name(name: str, runtime: ToolRuntime[Ctx, AppState]) -> Command:
    """Remember the user's name for the rest of this conversation."""
    return Command(update={
        "user_name": name,
        "messages": [ToolMessage(f"Name set to {name}", tool_call_id=runtime.tool_call_id)],
    })


# 7. Tools that use the long-term Store -------------------------------------------
@tool
def save_memory(fact: str, runtime: ToolRuntime[Ctx]) -> str:
    """Save a durable fact about the user (preferences, projects, personal details they shared)."""
    runtime.store.put(("memories", runtime.context.user_id), str(uuid.uuid4()), {"text": fact})
    return "Saved."


@tool
def recall_memory(query: str, runtime: ToolRuntime[Ctx]) -> str:
    """Search saved memories about the user. Use before answering personal questions."""
    hits = runtime.store.search(("memories", runtime.context.user_id), query=query, limit=5)
    return "\n".join(f"- {h.value['text']}" for h in hits) or "No memories found."


# 8. Dangerous tool, used by the human-in-the-loop demo ---------------------------
@tool
def delete_records(table: str) -> str:
    """Delete all records from a table (dangerous)."""
    return f"Deleted all rows from {table}"


# 9. Tool that streams custom progress events -------------------------------------
@tool
def slow_job(name: str, runtime: ToolRuntime) -> str:
    """Run a slow job and report progress."""
    for pct in (25, 50, 100):
        runtime.stream_writer({"job": name, "progress": pct})  # appears in stream_mode="custom"
    return f"{name} finished"
