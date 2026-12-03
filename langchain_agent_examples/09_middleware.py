"""
09 - Middleware: error handling, dynamic model choice, retries and built-in limits.

  tool_error_handler            wrap_tool_call: tool exceptions become ToolMessages the model can react to
  route_model                   wrap_model_call: choose the model per call
  retry_once                    wrap_model_call: retry on failure
  log_usage                     after_model: logging
  ModelCallLimitMiddleware      thread_limit / run_limit caps on model calls (exit_behavior="end" or "error")
  ToolCallLimitMiddleware       caps on calls to one tool (or all tools)

The *_limit counters with thread_limit need a checkpointer so the count survives across invokes.

Run:  python 09_middleware.py
"""

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from common import MODEL_NAME, say, thread
from middleware_lib import log_usage, retry_once, route_model, tool_error_handler
from tools_lib import calculator, flaky_lookup

if __name__ == "__main__":
    agent = create_agent(
        MODEL_NAME,
        tools=[flaky_lookup, calculator],
        middleware=[
            tool_error_handler,
            route_model,
            retry_once,
            log_usage,
            ModelCallLimitMiddleware(thread_limit=20, run_limit=6, exit_behavior="end"),
            ToolCallLimitMiddleware(tool_name="flaky_lookup", run_limit=3),
        ],
        checkpointer=InMemorySaver(),
    )
    say(agent, "Look up the key 'bad' and then the key 'good'.", thread())
