"""
03 - Keeping short-term memory inside the context window.

History grows forever, so you need a strategy. Three standard ones, all middleware:

  TRIM       trim_messages (middleware_lib): before each model call keep the first message
             and the last few. Replaces the stored history.
  DELETE     delete_old_messages (middleware_lib): permanently remove messages with
             RemoveMessage after a model call.
  SUMMARIZE  SummarizationMiddleware (built in): when the history gets too big an LLM
             summarises the old part and replaces it with a single summary message.

Normally pick ONE strategy. Both trim and summarise are listed here only to show the syntax.
Each of them requires a checkpointer to have any effect across invokes.

Run:  python 03_context_management.py
"""

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from common import MODEL_NAME, say, thread
from middleware_lib import trim_messages
from tools_lib import get_weather

if __name__ == "__main__":
    agent = create_agent(
        MODEL_NAME,
        tools=[get_weather],
        middleware=[
            trim_messages,
            SummarizationMiddleware(
                model=MODEL_NAME,            # a cheaper model is fine here
                trigger=("tokens", 4000),    # also: ("messages", 50), ("fraction", 0.8)
                keep=("messages", 10),       # how much recent history stays verbatim
            ),
        ],
        checkpointer=InMemorySaver(),
    )
    cfg = thread("long-chat")
    for i in range(8):
        say(agent, f"Fact #{i}: my favourite number is {i}. Acknowledge briefly.", cfg)
    say(agent, "What was my very first message about?", cfg)
