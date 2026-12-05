"""
AgentCore built-in tools as LangChain tools: Browser and Code Interpreter.

`langchain_aws.tools` wraps each service as a toolkit:
  create_browser_toolkit(region=...)                -> (toolkit, tools)   sync
  await create_code_interpreter_toolkit(region=...) -> (toolkit, tools)   async

Rules from the langchain-aws docs:
  * every tool call needs `thread_id` in the config (it isolates the browser / interpreter
    session), which our entrypoint always sets;
  * call `await toolkit.cleanup()` when done, otherwise sessions stay open and keep billing.
That is what this async context manager does: tools are created per request and always cleaned up.
"""

import logging
from contextlib import asynccontextmanager

from langchain_aws.tools import create_browser_toolkit, create_code_interpreter_toolkit

import settings as S

log = logging.getLogger(__name__)

# The screenshot tool returns base64 images. With a checkpointer these would be stored in memory
# events on every step, which gets large quickly, so we drop it by default.
EXCLUDED_TOOLS = {"screenshot"}


@asynccontextmanager
async def agentcore_builtin_tools():
    toolkits, tools = [], []
    try:
        if S.ENABLE_BROWSER:
            toolkit, browser_tools = create_browser_toolkit(region=S.REGION)
            toolkits.append(toolkit)
            tools += browser_tools
        if S.ENABLE_CODE_INTERPRETER:
            toolkit, code_tools = await create_code_interpreter_toolkit(region=S.REGION)
            toolkits.append(toolkit)
            tools += code_tools
        yield [t for t in tools if t.name not in EXCLUDED_TOOLS]
    finally:
        for toolkit in toolkits:
            try:
                await toolkit.cleanup()
            except Exception:  # noqa: BLE001 - cleanup must never mask the real error
                log.exception("toolkit cleanup failed")
