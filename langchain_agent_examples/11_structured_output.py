"""
11 - Structured output with response_format.

response_format accepts:
  a schema type (pydantic / dataclass / TypedDict)  -> LangChain picks the best strategy
  ToolStrategy(Schema)      force structured output via an extra "tool call"
  ProviderStrategy(Schema)  force the provider's native structured-output mode
  None                      free text (default)

The validated object is returned under result["structured_response"], next to "messages".
Structured output also works together with tools: the agent calls tools first, then
produces the final structured answer.

Run:  python 11_structured_output.py
"""

from langchain.agents import create_agent
from pydantic import BaseModel, Field

from common import MODEL_NAME


class Ticket(BaseModel):
    title: str
    priority: str = Field(description="low | medium | high")
    tags: list[str]


if __name__ == "__main__":
    agent = create_agent(MODEL_NAME, tools=[], response_format=Ticket)

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Customer says login is broken for everyone, urgent!"}]}
    )
    ticket: Ticket = result["structured_response"]
    print(type(ticket).__name__, ticket)
