# LangChain agent on Amazon Bedrock AgentCore

One LangChain (`create_agent`) agent, hosted on **AgentCore Runtime**, using:

| AgentCore item (console) | What it does here | File |
|---|---|---|
| Agents (Runtime) | Hosts the agent, `BedrockAgentCoreApp` entrypoint | `agent/agent_app.py` |
| Memory | Short-term: `AgentCoreMemorySaver` checkpointer. Long-term: `AgentCoreMemoryStore` + `recall_memories` tool | `agent/agentcore_memory.py` |
| Browser | `create_browser_toolkit` tools | `agent/builtin_tools.py` |
| Code Interpreter | `create_code_interpreter_toolkit` tools | `agent/builtin_tools.py` |
| Gateways | MCP endpoint (Lambda target + managed Web Search target) via `langchain-mcp-adapters` | `agent/gateway_tools.py`, `scripts/02_create_gateway.py` |
| Web Search | Managed connector target on the gateway | `scripts/02_create_gateway.py` |
| Outbound Auth | OAuth credential provider; `@requires_access_token` gives the agent a gateway token without a secret | `agent/gateway_tools.py` |
| Evaluations | On-demand scoring and continuous online scoring of traces | `scripts/05_*.py`, `scripts/06_*.py` |
| Observability | Automatic on Runtime (ADOT); the data Evaluations reads | `agent/requirements.txt` |

**Not covered:** Knowledge Bases, Payments, Connections, Policy, Capacity providers, Optimizations. I could not find
documented APIs I could verify for them, so I did not write code for them. Gateway-routed tools (including Web Search)
are covered; others may be reachable the same way once you add them as gateway targets.

## Status of this code

Written against the AWS docs, the `langchain-aws`, `langchain-mcp-adapters` and `bedrock-agentcore` SDK docs and READMEs.
It has **not been run** (no AWS account was available), so expect to adjust small things such as SDK attribute names.
Places most likely to need a tweak are marked in comments (memory `namespaceTemplates` key, launch result attributes,
the Web Search target JSON, IAM actions).

## Setup order

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r scripts/requirements.txt
export AWS_REGION=us-east-1        # and AWS credentials with AgentCore, IAM, Cognito, Lambda, ECR/CodeBuild access
```

1. **Memory** `python scripts/01_create_memory.py` creates the memory with preference, fact and summary strategies.
2. **Gateway** `python scripts/02_create_gateway.py` creates Cognito auth, the gateway, a Lambda target and the Web Search target.
3. **Outbound Auth (manual, once):** in the console create an OAuth credential provider named `cognito-gateway-m2m` using the
   client info in `scripts/local_state.json`, then add `"credential_provider_name": "cognito-gateway-m2m"` to
   `agent/runtime_settings.json`. For local development only you can instead export `GATEWAY_CLIENT_INFO` (JSON) and install
   `bedrock-agentcore-starter-toolkit` in the agent environment.
4. **Deploy** `python scripts/03_deploy_runtime.py`. If the agent fails with `AccessDenied`, add the named action to the
   execution role (memory needs `CreateEvent`, `ListEvents`, `RetrieveMemories`; the gateway needs `InvokeGateway`).
5. **Try it** `python scripts/04_invoke_agent.py` runs code interpreter, browser, web search and memory scenarios.
6. **Evaluate** `python scripts/05_evaluate_on_demand.py` (CI gate) and `python scripts/06_create_online_eval.py` (production).

## How a request flows

```
client -> invoke_agent_runtime(prompt, session_id, actor_id)
  -> AgentCore Runtime -> agent_app.invoke()
       config = {thread_id: session_id, actor_id}                  # needed by the memory saver and the browser/code tools
       tools  = browser + code interpreter + gateway (MCP) + recall_memories
       create_agent(..., checkpointer=AgentCoreMemorySaver, store=AgentCoreMemoryStore, middleware=[save_user_message])
       agent.ainvoke(...)                                          # loop: model -> tools -> model
  <- {"response": ..., "session_id": ..., "actor_id": ...}
spans -> CloudWatch -> AgentCore Evaluations (on-demand sessions, online sampled traces)
```

## Things worth knowing

- **Session vs actor:** `session_id` is one conversation (short-term memory). `actor_id` is the user (long-term memory
  across sessions). Always pass a stable `actor_id` per user, and never trust one sent by an untrusted client.
- **Long-term memory is asynchronous:** extracted preferences and facts appear minutes after the conversation.
- **Browser and Code Interpreter sessions are created per request and cleaned up** in `builtin_tools.py`. Skipping cleanup leaves sessions running.
- **The screenshot tool is excluded** so base64 images do not bloat the saved checkpoints.
- **Secrets:** the gateway client secret stays in `scripts/local_state.json` (do not commit it). The agent package gets only
  non-secret values.
- **Cost and quotas:** Browser, Code Interpreter, Memory, Gateway and Evaluations are billed services. Delete the resources when done.
