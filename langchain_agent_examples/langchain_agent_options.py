"""
LangChain agent options cheat-sheet: tools, short-term memory (checkpointer),
long-term memory (store), state, context, middleware, structured output,
streaming and human-in-the-loop.

Written for the LangChain v1 API (`langchain.agents.create_agent`), which runs
on LangGraph underneath. Each numbered demo is self-contained and can be run
on its own:

    pip install -U langchain langgraph langchain-anthropic   # or langchain-openai
    export ANTHROPIC_API_KEY=...                              # key for your provider
    python langchain_agent_options.py 1        # run demo 1
    python langchain_agent_options.py all      # run every demo

Optional extras:
    pip install langgraph-checkpoint-sqlite langgraph-checkpoint-postgres "psycopg[binary,pool]"

Pick the model with MODEL_NAME ("provider:model" string), e.g.
    MODEL_NAME="anthropic:claude-sonnet-5-5"   (default)
    MODEL_NAME="openai:gpt-4.1"

MENTAL MODEL (read this first)
--------------------------------------------------------------------------
create_agent(...) builds a LangGraph graph that loops:

    [before_agent] -> [before_model] -> MODEL -> [after_model] -> TOOLS -> back to MODEL ... -> [after_agent]
                         (wrap_model_call wraps MODEL; wrap_tool_call wraps each tool)

Four different "places" hold data, and mixing them up is the #1 source of confusion:

  | What        | Lifetime                    | Scope        | You pass it as                      | Mutable by agent? |
  |-------------|-----------------------------|--------------|-------------------------------------|-------------------|
  | State       | one thread (conversation)   | per thread   | state_schema= / invoke({"messages"})| yes (reducers)    |
  | Checkpointer| persists State across calls | per thread   | checkpointer=  + config thread_id   | automatic         |
  | Store       | forever, across threads     | per namespace| store=                              | yes (put/get)     |
  | Context     | one invoke() call           | per call     | context_schema= + invoke(context=)  | no (read-only)    |

  * Short-term memory  = State + Checkpointer  (the message history of one thread_id)
  * Long-term memory   = Store                 (facts that outlive any one conversation)
  * Context            = static per-run info (user_id, tenant, role, feature flags)
"""

import ast
import operator
import os
import sys
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, Field

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelRequest,
    ModelResponse,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    after_model,
    before_model,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain.chat_models import init_chat_model
from langchain.messages import RemoveMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

MODEL_NAME = os.environ.get("MODEL_NAME", "openai:gpt-6.1-sol")


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def say(agent, text: str, config: dict | None = None, **kwargs) -> str:
    """Send one user message, print and return the assistant's final text."""
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config, **kwargs)
    reply = _text(result["messages"][-1])
    print(f"\n🧑 {text}\n🤖 {reply}")
    return reply


def _text(message) -> str:
    """Final text of an AIMessage (content may be a str or a list of blocks)."""
    t = getattr(message, "text", None)
    if callable(t):  # older langchain-core exposes .text() as a method
        t = t()
    if isinstance(t, str) and t:
        return t
    c = message.content
    return c if isinstance(c, str) else "".join(b.get("text", "") for b in c if isinstance(b, dict))


def thread(thread_id: str | None = None) -> dict:
    """The `config` that selects which conversation (checkpoint thread) to use."""
    return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}


# ============================================================================
# 1. TOOLS  - every way to define one
# ============================================================================
# A tool is a function the model may call. The model sees: name, docstring
# (the description!) and the typed arguments. So: write a good docstring.


# 1a. Simplest form: type hints + docstring.
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It is always sunny in {city}."  # fake data


# 1b. Explicit schema with pydantic: richer descriptions / validation / custom name.
class CalcInput(BaseModel):
    expression: str = Field(description="Arithmetic expression such as '2 * (3 + 4)'")


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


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


# 1c. Async tool: use `async def`; call the agent with ainvoke/astream.
@tool
async def fetch_status(service: str) -> str:
    """Check the status of an internal service."""
    return f"{service}: healthy"


# 1d. A tool that raises: by default the exception propagates. See demo 6
#     (wrap_tool_call) to turn errors into ToolMessages the model can recover from.
@tool
def flaky_lookup(key: str) -> str:
    """Look something up (fails for key 'bad')."""
    if key == "bad":
        raise ValueError("backend unavailable")
    return f"value-for-{key}"


# 1e. Tools that can see runtime information via `ToolRuntime`.
#     The `runtime` argument is injected by LangChain and HIDDEN from the model.
#       runtime.state          -> current graph State (read)
#       runtime.context        -> per-invoke immutable context
#       runtime.store          -> the long-term Store
#       runtime.config         -> RunnableConfig (thread_id etc.)
#       runtime.tool_call_id   -> id you need for ToolMessage
#       runtime.stream_writer  -> emit custom stream events
@dataclass
class Ctx:
    """Per-invoke, read-only context. Passed via invoke(..., context=Ctx(...))."""
    user_id: str
    role: str = "member"


class AppState(AgentState):
    """Custom State: `messages` comes from AgentState; add your own keys."""
    user_name: str


@tool
def whoami(runtime: ToolRuntime[Ctx, AppState]) -> str:
    """Return who the current user is."""
    name = runtime.state.get("user_name", "unknown")
    return f"user_id={runtime.context.user_id}, role={runtime.context.role}, name={name}"


# 1f. A tool that WRITES state by returning a Command(update=...).
#     You must include a ToolMessage for the tool_call_id, or the model's tool
#     call stays unanswered and the next model call errors.
@tool
def set_user_name(name: str, runtime: ToolRuntime[Ctx, AppState]) -> Command:
    """Remember the user's name for the rest of this conversation."""
    return Command(update={
        "user_name": name,
        "messages": [ToolMessage(f"Name set to {name}", tool_call_id=runtime.tool_call_id)],
    })


def demo_1_tools():
    """Plain tools + calculator + state-aware tools."""
    agent = create_agent(
        model=MODEL_NAME,
        tools=[get_weather, calculator, whoami, set_user_name],
        state_schema=AppState,         # lets tools read/write `user_name`
        context_schema=Ctx,            # lets tools read `user_id`
        system_prompt="You are a helpful assistant. Use tools when useful.",
        name="tools_demo",             # useful in LangSmith traces / multi-agent graphs
    )
    ctx = Ctx(user_id="u1", role="admin")
    say(agent, "What's the weather in Pune and what is 12 * (3 + 4)?", context=ctx)
    # Parallel tool calls in one model turn are supported automatically.
    r = agent.invoke({"messages": [{"role": "user", "content": "My name is Rani, store it, then tell me who I am."}]},
                     context=ctx)
    print("state key written by tool ->", r.get("user_name"))


# ============================================================================
# 2. SHORT-TERM MEMORY  = Checkpointer + thread_id
# ============================================================================
# Without a checkpointer every invoke() starts from scratch.
# With one, after each *step* the whole State is saved under a thread_id and the
# next invoke() with the same thread_id loads it and APPENDS your new message.
#
# Checkpointers (all implement the same interface):
#   InMemorySaver                      dev/tests, lost on restart
#   SqliteSaver / AsyncSqliteSaver     single-node, file based
#   PostgresSaver / AsyncPostgresSaver production (needs .setup() once)
#   (MongoDB, Redis, etc. exist as separate packages)
def demo_2_checkpointer():
    """Conversation memory per thread, state inspection, history and time travel."""
    agent = create_agent(MODEL_NAME, tools=[get_weather], checkpointer=InMemorySaver())

    a, b = thread("alice"), thread("bob")
    say(agent, "Hi, my name is Alice.", a)
    say(agent, "What is my name?", a)        # remembers: same thread
    say(agent, "What is my name?", b)        # does NOT: different thread

    # --- Inspect the saved state of a thread -------------------------------
    snap = agent.get_state(a)
    print("\nmessages in thread alice:", len(snap.values["messages"]))
    print("next nodes to run:", snap.next, "(empty tuple = finished)")

    # --- History: one snapshot per super-step, newest first ----------------
    history = list(agent.get_state_history(a))
    print("checkpoints:", len(history))

    # --- Time travel: resume from an older checkpoint (creates a fork) -----
    earlier = history[-3]                   # pick any past snapshot
    forked = agent.invoke(None, earlier.config)   # None input = "just continue from here"
    print("forked reply:", _text(forked["messages"][-1]))

    # --- Edit state out-of-band (e.g. admin correction) --------------------
    agent.update_state(a, {"messages": [{"role": "user", "content": "(note: my name is actually Alicia)"}]})
    say(agent, "What is my name now?", a)


def make_sqlite_checkpointer(path: str = "checkpoints.sqlite"):
    """Persist threads to disk. Usage:  with make_sqlite_checkpointer() as cp: create_agent(..., checkpointer=cp)"""
    from langgraph.checkpoint.sqlite import SqliteSaver
    return SqliteSaver.from_conn_string(path)


def make_postgres_checkpointer(db_uri: str):
    """Production. Usage:
        with make_postgres_checkpointer(URI) as cp:
            cp.setup()                       # creates tables; run once (idempotent)
            agent = create_agent(..., checkpointer=cp)
    Async variant: langgraph.checkpoint.postgres.aio.AsyncPostgresSaver (use `async with`).
    """
    from langgraph.checkpoint.postgres import PostgresSaver
    return PostgresSaver.from_conn_string(db_uri)


# ============================================================================
# 3. KEEPING SHORT-TERM MEMORY WITHIN THE CONTEXT WINDOW
# ============================================================================
# History grows forever. Three standard strategies, all implemented as middleware:

# 3a. TRIM: before each model call keep only the first + last few messages.
#     Returning RemoveMessage(REMOVE_ALL_MESSAGES) + new list REPLACES the stored history.
@before_model
def trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    msgs = state["messages"]
    if len(msgs) <= 6:
        return None                        # None = no change
    keep = [msgs[0]] + msgs[-4:]
    return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *keep]}


# 3b. DELETE: permanently remove specific messages after each model call.
@after_model
def delete_old_messages(state: AgentState, runtime: Runtime) -> dict | None:
    msgs = state["messages"]
    if len(msgs) > 20:
        return {"messages": [RemoveMessage(id=m.id) for m in msgs[:2]]}
    return None
    # Caution: never leave a ToolMessage without its parent AI tool-call (or vice versa);
    # providers reject orphaned tool messages.


# 3c. SUMMARIZE: built-in. When the history is too big, an LLM summarises old
#     messages and replaces them with one summary message.
def demo_3_context_management():
    agent = create_agent(
        MODEL_NAME,
        tools=[get_weather],
        middleware=[
            trim_messages,                              # pick ONE strategy normally;
            SummarizationMiddleware(                    # shown together for illustration
                model=MODEL_NAME,                       # cheaper model is fine here
                trigger=("tokens", 4000),               # also: ("messages", 50), ("fraction", 0.8)
                keep=("messages", 10),                  # how much recent history stays verbatim
            ),
        ],
        checkpointer=InMemorySaver(),
    )
    cfg = thread("long-chat")
    for i in range(8):
        say(agent, f"Fact #{i}: my favourite number is {i}. Acknowledge briefly.", cfg)
    say(agent, "What was my very first message about?", cfg)


# ============================================================================
# 4. LONG-TERM MEMORY = Store
# ============================================================================
# A Store is a namespaced key/value database that is SHARED ACROSS THREADS:
#     store.put(namespace: tuple[str, ...], key: str, value: dict)
#     store.get(namespace, key)              -> Item(value, key, namespace, created_at, updated_at)
#     store.search(namespace_prefix, query=None, filter=None, limit=10, offset=0)
#     store.delete(namespace, key)
#     store.list_namespaces(prefix=..., max_depth=...)
# Namespace = folder path, e.g. ("memories", user_id) isolates each user's data.
#
# Stores: InMemoryStore (dev) | PostgresStore (prod, pgvector for semantic search) | others.
def demo_4a_store_basics():
    """No LLM involved - just the Store API."""
    store = InMemoryStore()
    ns = ("memories", "u1")
    store.put(ns, "m1", {"text": "Prefers Python", "kind": "preference"})
    store.put(ns, "m2", {"text": "Works on the billing service", "kind": "project"})
    store.put(("memories", "u2"), "m1", {"text": "Other user's data"})

    print(store.get(ns, "m1").value)
    print([i.value for i in store.search(ns)])                              # all of u1
    print([i.value for i in store.search(ns, filter={"kind": "project"})])  # metadata filter
    print(store.list_namespaces(prefix=("memories",)))
    store.delete(ns, "m2")


def demo_4b_semantic_store():
    """Store with embeddings -> store.search(query=...) ranks by meaning.
    Needs an embeddings provider (here OpenAI; any langchain Embeddings object works)."""
    from langchain.embeddings import init_embeddings
    store = InMemoryStore(index={
        "embed": init_embeddings("openai:text-embedding-3-small"),
        "dims": 1536,
        "fields": ["text"],            # which JSON fields to embed (default: whole value)
    })
    ns = ("memories", "u1")
    store.put(ns, "a", {"text": "I love hiking in the Himalayas"})
    store.put(ns, "b", {"text": "My cat is called Miso"})
    for hit in store.search(ns, query="outdoor hobbies", limit=1):
        print(hit.score, hit.value)


def make_postgres_store(db_uri: str, with_vectors: bool = False):
    """Production store. Usage:
        with make_postgres_store(URI, with_vectors=True) as store:
            store.setup()                  # once; creates tables (+ pgvector index if configured)
            agent = create_agent(..., store=store)
    """
    from langgraph.store.postgres import PostgresStore
    index = None
    if with_vectors:
        from langchain.embeddings import init_embeddings
        index = {"embed": init_embeddings("openai:text-embedding-3-small"), "dims": 1536}
    return PostgresStore.from_conn_string(db_uri, index=index)


# --- Giving the agent tools that read/write the Store -----------------------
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


def demo_4c_store_tools():
    """Agent decides when to save / recall. Works across DIFFERENT threads."""
    store = InMemoryStore()
    agent = create_agent(
        MODEL_NAME,
        tools=[save_memory, recall_memory],
        store=store,                      # <- exposes runtime.store to tools & middleware
        context_schema=Ctx,
        system_prompt="You have long-term memory tools. Save lasting facts; recall before personal answers.",
    )
    ctx = Ctx(user_id="u1")
    say(agent, "Remember that I deploy everything with Docker Compose on GCP.", context=ctx)
    # Brand-new conversation (no checkpointer at all) - the knowledge still exists:
    say(agent, "How do I usually deploy?", context=ctx)
    print("raw store content:", [i.value for i in store.search(("memories", "u1"))])


# --- Automatic injection (no tool call needed): middleware reads the Store ----
@dynamic_prompt
def memory_aware_prompt(request: ModelRequest) -> str:
    """Build the system prompt per model call, using context + store."""
    rt = request.runtime
    items = rt.store.search(("memories", rt.context.user_id), limit=10) if rt.store else []
    facts = "\n".join(f"- {i.value['text']}" for i in items) or "(none)"
    return f"You are a concise assistant. The user's role is {rt.context.role}.\nKnown facts about the user:\n{facts}"


def demo_4d_auto_memory_injection():
    store = InMemoryStore()
    store.put(("memories", "u1"), "k1", {"text": "Prefers answers with code samples"})
    agent = create_agent(MODEL_NAME, tools=[], middleware=[memory_aware_prompt],
                         store=store, context_schema=Ctx)
    say(agent, "How do I reverse a list?", context=Ctx(user_id="u1", role="engineer"))


# ============================================================================
# 5. EVERYTHING TOGETHER: checkpointer + store + context + state + tools
# ============================================================================
def demo_5_full_agent():
    store = InMemoryStore()
    agent = create_agent(
        model=MODEL_NAME,
        tools=[get_weather, calculator, set_user_name, whoami, save_memory, recall_memory],
        middleware=[memory_aware_prompt, trim_messages],
        state_schema=AppState,
        context_schema=Ctx,
        checkpointer=InMemorySaver(),     # short-term: this conversation
        store=store,                      # long-term: across conversations
    )
    ctx = Ctx(user_id="u1")
    t1 = thread()
    say(agent, "I'm Rani and I prefer metric units. Save that.", t1, context=ctx)
    say(agent, "What's 5 * 9?", t1, context=ctx)
    # New thread: short-term memory is gone, long-term memory remains.
    say(agent, "Which units do I prefer?", thread(), context=ctx)


# ============================================================================
# 6. MIDDLEWARE: the hook system (all hook styles)
# ============================================================================
# Decorator hooks (function form) - each takes (state, runtime) except wrap_*:
#   @before_agent / @after_agent    once per invoke
#   @before_model / @after_model    every model call (can return state updates, or
#                                   {"jump_to": "end"} to stop early)
#   @wrap_model_call                around the model call: edit request, retry, fallback, cache
#   @wrap_tool_call                 around each tool call: error handling, auth, logging
#   @dynamic_prompt                 sugar: return the system prompt string per call
# Class form (AgentMiddleware subclass) is for reusable, configurable middleware.

# 6a. wrap_tool_call - convert tool errors into messages the model can react to.
@wrap_tool_call
def tool_error_handler(request, handler):
    try:
        return handler(request)
    except Exception as exc:  # noqa: BLE001
        return ToolMessage(
            content=f"Tool '{request.tool_call['name']}' failed: {exc}. Try different input or tell the user.",
            tool_call_id=request.tool_call["id"],
        )


# 6b. wrap_model_call - choose model dynamically (cheap for short chats, bigger later).
_small = init_chat_model(MODEL_NAME)
_large = init_chat_model(os.environ.get("LARGE_MODEL_NAME", MODEL_NAME))


@wrap_model_call
def route_model(request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
    model = _large if len(request.messages) > 12 else _small
    return handler(request.override(model=model))  # request objects are immutable -> override()


# 6c. wrap_model_call - simple retry/fallback.
@wrap_model_call
def retry_once(request: ModelRequest, handler):
    try:
        return handler(request)
    except Exception:  # noqa: BLE001
        return handler(request)


# 6d. before_model/after_model with logging and early exit.
@after_model
def log_usage(state: AgentState, runtime: Runtime) -> None:
    last = state["messages"][-1]
    print(f"   [after_model] tool_calls={len(getattr(last, 'tool_calls', []) or [])}")


def demo_6_middleware():
    agent = create_agent(
        MODEL_NAME,
        tools=[flaky_lookup, calculator],
        middleware=[
            tool_error_handler,
            route_model,
            retry_once,
            log_usage,
            # Built-in guards against runaway loops / cost:
            ModelCallLimitMiddleware(thread_limit=20, run_limit=6, exit_behavior="end"),
            ToolCallLimitMiddleware(tool_name="flaky_lookup", run_limit=3),
        ],
        checkpointer=InMemorySaver(),   # thread_limit counters need persistence across invokes
    )
    say(agent, "Look up the key 'bad' and then the key 'good'.", thread())


# ============================================================================
# 7. HUMAN-IN-THE-LOOP (pause for approval; REQUIRES a checkpointer)
# ============================================================================
@tool
def delete_records(table: str) -> str:
    """Delete all records from a table (dangerous)."""
    return f"Deleted all rows from {table}"


def demo_7_human_in_the_loop():
    agent = create_agent(
        MODEL_NAME,
        tools=[delete_records, get_weather],
        middleware=[HumanInTheLoopMiddleware(
            interrupt_on={
                "delete_records": {"allowed_decisions": ["approve", "edit", "reject"]},
                "get_weather": False,        # no approval needed
            },
            description_prefix="Approval required",
        )],
        checkpointer=InMemorySaver(),        # the paused graph is stored here
    )
    cfg = thread("hitl")
    result = agent.invoke({"messages": [{"role": "user", "content": "Delete all rows from the 'logs' table."}]}, cfg)

    if "__interrupt__" in result:            # graph is paused, state saved in checkpoint
        print("⏸  paused:", result["__interrupt__"][0].value)
        # Resume with a decision. Other shapes:
        #   {"type": "reject", "message": "Not allowed"}
        #   {"type": "edit", "edited_action": {"name": "delete_records", "args": {"table": "tmp"}}}
        result = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)
    print("🤖", _text(result["messages"][-1]))


# ============================================================================
# 8. STRUCTURED OUTPUT
# ============================================================================
class Ticket(BaseModel):
    title: str
    priority: str = Field(description="low | medium | high")
    tags: list[str]


def demo_8_structured_output():
    agent = create_agent(
        MODEL_NAME,
        tools=[],
        response_format=Ticket,   # or ToolStrategy(Ticket) / ProviderStrategy(Ticket) to force the mechanism
    )
    result = agent.invoke({"messages": [{"role": "user", "content": "Customer says login is broken for everyone, urgent!"}]})
    ticket: Ticket = result["structured_response"]     # validated pydantic object
    print(ticket)


# ============================================================================
# 9. STREAMING
# ============================================================================
#   stream_mode="values"    full State after each step
#   stream_mode="updates"   only what each node changed        (good for progress UIs)
#   stream_mode="messages"  (token, metadata) LLM tokens as they arrive
#   stream_mode="custom"    anything you emit with runtime.stream_writer / get_stream_writer
#   stream_mode=[...]       several at once -> yields (mode, chunk)
@tool
def slow_job(name: str, runtime: ToolRuntime) -> str:
    """Run a slow job and report progress."""
    for pct in (25, 50, 100):
        runtime.stream_writer({"job": name, "progress": pct})   # shows up in stream_mode="custom"
    return f"{name} finished"


def demo_9_streaming():
    agent = create_agent(MODEL_NAME, tools=[slow_job], checkpointer=InMemorySaver())
    cfg = thread()
    inp = {"messages": [{"role": "user", "content": "Run the job called 'backup'."}]}

    print("--- updates")
    for chunk in agent.stream(inp, cfg, stream_mode="updates"):
        for node, update in chunk.items():
            print(node, "->", list(update))

    print("--- tokens + custom")
    for mode, data in agent.stream(
        {"messages": [{"role": "user", "content": "Run the job called 'restore'."}]},
        cfg, stream_mode=["messages", "custom"],
    ):
        if mode == "custom":
            print("custom:", data)
        else:
            token, _meta = data
            print(token.content if isinstance(token.content, str) else "", end="", flush=True)
    print()


# ============================================================================
# 10. ASYNC
# ============================================================================
async def demo_10_async():
    """Same API with a/ prefix: ainvoke, astream, aget_state. Required for async tools & Async* savers."""
    agent = create_agent(MODEL_NAME, tools=[fetch_status], checkpointer=InMemorySaver())
    r = await agent.ainvoke({"messages": [{"role": "user", "content": "Is the billing service up?"}]}, thread())
    print(_text(r["messages"][-1]))


# ============================================================================
# Runner
# ============================================================================
DEMOS: dict[str, Callable[[], Any]] = {
    "1": demo_1_tools,
    "2": demo_2_checkpointer,
    "3": demo_3_context_management,
    "4a": demo_4a_store_basics,          # no API key needed
    "4b": demo_4b_semantic_store,
    "4c": demo_4c_store_tools,
    "4d": demo_4d_auto_memory_injection,
    "5": demo_5_full_agent,
    "6": demo_6_middleware,
    "7": demo_7_human_in_the_loop,
    "8": demo_8_structured_output,
    "9": demo_9_streaming,
    "10": demo_10_async,
}

if __name__ == "__main__":
    import asyncio

    which = sys.argv[1:] or ["4a"]
    if which == ["all"]:
        which = list(DEMOS)
    for key in which:
        print(f"\n{'=' * 20} demo {key} {'=' * 20}")
        fn = DEMOS[key]
        asyncio.run(fn()) if asyncio.iscoroutinefunction(fn) else fn()
