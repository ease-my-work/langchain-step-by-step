"""
Step 1 - create the AgentCore Memory resource (console: Resources -> Memory).

Short-term memory needs no strategy: AgentCoreMemorySaver stores raw events.
Long-term memory needs strategies, which tell the service WHAT to extract in the background:

  userPreferenceMemoryStrategy  "prefers metric units", "likes Python"
  semanticMemoryStrategy        facts: "deploys with Docker Compose on GCP"
  summaryMemoryStrategy         one summary per session

`namespaceTemplates` decide where extracted records are stored. The agent searches
("preferences", actor_id) and ("facts", actor_id), which correspond to these templates, so keep
them in sync with agent/agentcore_memory.py.

Note: some SDK versions name the key `namespaces` instead of `namespaceTemplates`. If the call is
rejected, rename the key.

Run:  python scripts/01_create_memory.py
"""

from bedrock_agentcore.memory import MemoryClient

from _common import AGENT_SETTINGS, DEFAULT_REGION, load, update

if __name__ == "__main__":
    region = load(AGENT_SETTINGS).get("region", DEFAULT_REGION)
    client = MemoryClient(region_name=region)

    memory = client.create_memory_and_wait(
        name="LangChainAgentMemory",
        description="Memory for the LangChain agent on AgentCore Runtime",
        strategies=[
            {"userPreferenceMemoryStrategy": {
                "name": "PreferenceLearner", "namespaceTemplates": ["/preferences/{actorId}/"]}},
            {"semanticMemoryStrategy": {
                "name": "FactExtractor", "namespaceTemplates": ["/facts/{actorId}/"]}},
            {"summaryMemoryStrategy": {
                "name": "SessionSummarizer", "namespaceTemplates": ["/summaries/{actorId}/{sessionId}/"]}},
        ],
        event_expiry_days=30,  # how long raw events are kept
    )
    memory_id = memory.get("id") or memory.get("memoryId")
    update(AGENT_SETTINGS, region=region, memory_id=memory_id)
    print(f"Memory created: {memory_id}  (saved to agent/runtime_settings.json)")
    print("Make sure the agent's execution role allows bedrock-agentcore:CreateEvent, ListEvents, RetrieveMemories.")
