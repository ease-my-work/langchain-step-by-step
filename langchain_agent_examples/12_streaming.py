"""
12 - Streaming.

agent.stream(input, config, stream_mode=...):
  "values"    full State after each step
  "updates"   only what each node changed (good for progress UIs)
  "messages"  (token, metadata) LLM tokens as they arrive
  "custom"    anything emitted via runtime.stream_writer inside a tool
  [a, b]      several modes at once; yields (mode, chunk)

Run:  python 12_streaming.py
"""

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from common import MODEL_NAME, thread
from tools_lib import slow_job

if __name__ == "__main__":
    agent = create_agent(MODEL_NAME, tools=[slow_job], checkpointer=InMemorySaver())
    cfg = thread()

    print("--- updates (node by node)")
    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": "Run the job called 'backup'."}]},
        cfg,
        stream_mode="updates",
    ):
        for node, update in chunk.items():
            print(f"{node} -> {list(update)}")

    print("--- tokens + custom progress events")
    for mode, data in agent.stream(
        {"messages": [{"role": "user", "content": "Run the job called 'restore'."}]},
        cfg,
        stream_mode=["messages", "custom"],
    ):
        if mode == "custom":
            print("\ncustom event:", data)
        else:
            token, _metadata = data
            if isinstance(token.content, str):
                print(token.content, end="", flush=True)
    print()
