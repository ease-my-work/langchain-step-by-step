"""
01 - Tools: plain tools, pydantic-schema tools, and tools that use state and context.

How it works
------------
1. create_agent sends the tool schemas (name, docstring, args) to the model.
2. The model replies with one or more tool calls (parallel calls are supported).
3. LangChain runs each tool and appends a ToolMessage with the result.
4. The loop calls the model again until it answers without tool calls.

`state_schema=AppState` lets tools read and write the custom key `user_name`.
`context_schema=Ctx` lets tools read the per-call `user_id` / `role`.

Run:  python 01_tools.py
"""

from langchain.agents import create_agent

from common import MODEL_NAME, AppState, Ctx, say
from tools_lib import calculator, get_weather, set_user_name, whoami

if __name__ == "__main__":
    agent = create_agent(
        model=MODEL_NAME,
        tools=[get_weather, calculator, whoami, set_user_name],
        state_schema=AppState,
        context_schema=Ctx,
        system_prompt="You are a helpful assistant. Use tools when useful.",
        name="tools_demo",  # shows up in LangSmith traces and multi-agent graphs
    )
    ctx = Ctx(user_id="u1", role="admin")

    say(agent, "What's the weather in Pune and what is 12 * (3 + 4)?", context=ctx)

    # Without a checkpointer the returned dict is still the full final State,
    # including the custom key written by set_user_name.
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "My name is Rani, store it, then tell me who I am."}]},
        context=ctx,
    )
    print("State key written by a tool ->", result.get("user_name"))
