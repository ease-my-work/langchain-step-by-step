# LangChain agent options: examples

Written for the LangChain v1 API (`langchain.agents.create_agent`, built on LangGraph).

## Setup

```bash
pip install -U langchain langgraph langchain-anthropic      # or langchain-openai
export ANTHROPIC_API_KEY=...                                 # key for your provider
export MODEL_NAME="anthropic:claude-sonnet-5-5"              # optional, "provider:model"
python 01_tools.py
```

Optional: `langgraph-checkpoint-sqlite`, `langgraph-checkpoint-postgres`, `psycopg[binary,pool]`.
`04_store_basics.py` needs no API key. `05_semantic_store.py` needs an OpenAI key for embeddings.

## Files

| File | Topic |
|---|---|
| `common.py` | Mental model, `Ctx` (context), `AppState` (state), helpers |
| `tools_lib.py` | All tool styles: plain, pydantic schema, async, `ToolRuntime`, `Command`, store tools |
| `middleware_lib.py` | Reusable middleware: trim, delete, dynamic prompt, tool/model wrappers |
| `persistence.py` | SQLite / Postgres checkpointer and Postgres store factories |
| `01_tools.py` | Tools with state and context |
| `02_checkpointer.py` | Short-term memory: threads, state, history, time travel |
| `03_context_management.py` | Trim / delete / summarise history |
| `04_store_basics.py` | Long-term memory: Store API |
| `05_semantic_store.py` | Store with embeddings |
| `06_store_tools.py` | Agent saves and recalls memories through tools |
| `07_auto_memory_injection.py` | Memories injected into the prompt by middleware |
| `08_full_agent.py` | Checkpointer + store + context + state together |
| `09_middleware.py` | Error handling, model routing, call limits |
| `10_human_in_the_loop.py` | Pause and approve/edit/reject tool calls |
| `11_structured_output.py` | `response_format` |
| `12_streaming.py` | `updates`, `messages`, `custom` stream modes |
| `13_async.py` | `ainvoke` and async tools |

## Which memory to use

| Need | Use |
|---|---|
| Remember what was said earlier in this chat | checkpointer + `thread_id` |
| Remember facts about a user across chats | store, namespaced by `user_id` |
| Pass the caller's identity or permissions in | context |
| Keep a derived value for this chat only | custom state key |
| Survive restarts | Postgres or SQLite saver and store |
