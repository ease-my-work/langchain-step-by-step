"""
13 - Async.

The same API with an `a` prefix: ainvoke, astream, aget_state, aget_state_history, aupdate_state.
Async tools (`async def`) run natively; with ainvoke they are awaited, and with invoke they
are not usable. Use the Async* savers/stores (AsyncPostgresSaver, AsyncPostgresStore) in async
apps such as FastAPI.

Run:  python 13_async.py
"""

import asyncio

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from common import MODEL_NAME, text_of, thread
from tools_lib import fetch_status


async def main() -> None:
    agent = create_agent(MODEL_NAME, tools=[fetch_status], checkpointer=InMemorySaver())
    cfg = thread()

    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "Is the billing service up?"}]}, cfg
    )
    print("AGENT:", text_of(result["messages"][-1]))

    state = await agent.aget_state(cfg)
    print("messages saved:", len(state.values["messages"]))


if __name__ == "__main__":
    asyncio.run(main())
