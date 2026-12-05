"""
LangChain agent hosted on Amazon Bedrock AgentCore Runtime.

What this file wires together
-----------------------------
  Runtime        BedrockAgentCoreApp + @app.entrypoint  (POST /invocations on port 8080)
  Model          Bedrock Converse via init_chat_model(model_provider="bedrock_converse")
  Memory         AgentCoreMemorySaver (checkpointer) + AgentCoreMemoryStore (store)   agentcore_memory.py
  Built-in tools AgentCore Browser + Code Interpreter                                 builtin_tools.py
  Gateway tools  Lambda targets, managed Web Search target, ... via MCP               gateway_tools.py
  Observability  automatic on Runtime (ADOT); this is what AgentCore Evaluations reads

Request payload (JSON):  {"prompt": "...", "actor_id": "user-123", "session_id": "optional"}
Response:                {"response": "...", "session_id": "...", "actor_id": "..."}

Run locally:  python agent_app.py     then     curl -X POST localhost:8080/invocations \
                -H 'Content-Type: application/json' -d '{"prompt":"hello","actor_id":"me"}'
(local runs still call real AWS services, so you need AWS credentials and the resources created.)
"""

import logging
import uuid

from bedrock_agentcore import BedrockAgentCoreApp
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

import settings as S
from agentcore_memory import build_memory, recall_memories, save_user_message
from builtin_tools import agentcore_builtin_tools
from gateway_tools import load_gateway_tools

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("agent_app")

app = BedrockAgentCoreApp()

SYSTEM_PROMPT = """You are a capable assistant running on Amazon Bedrock AgentCore.
Tools you may have:
- browser tools: open web pages, click, extract text (use for pages you must actually visit)
- code interpreter: run Python for calculations, data work and verification
- gateway tools: company/internal tools and web search
- recall_memories: long-term memory about the user
Use tools when they help, prefer the code interpreter over mental arithmetic, and keep answers concise."""

_model = None
_checkpointer, _store = build_memory()
_fallback_checkpointer = InMemorySaver()  # only used when AgentCore Memory is not configured


def get_model():
    global _model
    if _model is None:
        _model = init_chat_model(S.MODEL_ID, model_provider="bedrock_converse", region_name=S.REGION)
    return _model


def final_text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


@app.entrypoint
async def invoke(payload, context=None):
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("payload.prompt must be a non-empty string")

    # Runtime session id (when the SDK passes a context) -> else payload -> else a fresh one.
    session_id = payload.get("session_id") or getattr(context, "session_id", None) or str(uuid.uuid4())
    actor_id = payload.get("actor_id") or "anonymous"
    # thread_id -> AgentCore session; actor_id -> AgentCore actor. Browser/code tools also key on thread_id.
    config = {"configurable": {"thread_id": session_id, "actor_id": actor_id}}

    async with agentcore_builtin_tools() as builtin_tools:
        gateway_tools = await load_gateway_tools()
        tools = [*builtin_tools, *gateway_tools]
        middleware = []
        if _store is not None:
            tools.append(recall_memories)
            middleware.append(save_user_message)

        agent = create_agent(
            get_model(),
            tools=tools,
            system_prompt=SYSTEM_PROMPT,
            middleware=middleware,
            checkpointer=_checkpointer or _fallback_checkpointer,
            store=_store,
            name="agentcore_langchain_agent",
        )
        log.info("session=%s actor=%s tools=%s", session_id, actor_id, [t.name for t in tools])
        result = await agent.ainvoke({"messages": [{"role": "user", "content": prompt}]}, config)

    return {"response": final_text(result["messages"][-1]), "session_id": session_id, "actor_id": actor_id}


if __name__ == "__main__":
    app.run()
