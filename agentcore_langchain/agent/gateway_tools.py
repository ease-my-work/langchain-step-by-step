"""
AgentCore Gateway as LangChain tools, over MCP.

A Gateway exposes many backends (Lambda functions, OpenAPI APIs, the managed Web Search target...)
as ONE MCP endpoint. We connect with langchain-mcp-adapters and get ordinary LangChain tools.

Authentication (inbound to the Gateway) uses a JWT from the gateway's authorizer (Cognito here).
Two ways to get that token inside the Runtime:

  1. RECOMMENDED - AgentCore Identity / "Outbound Auth": you create an OAuth credential provider
     (console: AgentCore -> Outbound Auth) holding the Cognito client id/secret. The
     @requires_access_token decorator exchanges the runtime's workload identity for a token, so the
     agent code and package never contain a secret. Set `credential_provider_name` in settings.

  2. DEV ONLY - client credentials with the starter toolkit helper, reading GATEWAY_CLIENT_INFO
     (JSON with the Cognito client_info) from an environment variable. Install
     bedrock-agentcore-starter-toolkit for this path.
"""

import asyncio
import json
import os
import time

from bedrock_agentcore.identity import requires_access_token
from langchain_mcp_adapters.client import MultiServerMCPClient

import settings as S

_CACHE: dict = {"tools": None, "expires": 0.0}
_TTL_SECONDS = 20 * 60  # refresh well before a typical 1h token expires


async def _token_from_identity() -> str:
    @requires_access_token(
        provider_name=S.CREDENTIAL_PROVIDER_NAME,
        scopes=S.GATEWAY_SCOPES,
        auth_flow="M2M",  # machine-to-machine / client credentials
    )
    async def _inner(*, access_token: str) -> str:
        return access_token  # injected by the decorator; never log it

    return await _inner()


async def _token_from_client_credentials() -> str:
    from bedrock_agentcore_starter_toolkit.operations.gateway.client import GatewayClient

    client_info = json.loads(os.environ["GATEWAY_CLIENT_INFO"])
    client = GatewayClient(region_name=S.REGION)
    return await asyncio.to_thread(client.get_access_token_for_cognito, client_info)


async def get_gateway_token() -> str:
    if S.CREDENTIAL_PROVIDER_NAME:
        return await _token_from_identity()
    if os.environ.get("GATEWAY_CLIENT_INFO"):
        return await _token_from_client_credentials()
    raise RuntimeError(
        "No gateway credentials: set credential_provider_name (Outbound Auth) or, for local dev, GATEWAY_CLIENT_INFO."
    )


async def load_gateway_tools() -> list:
    """All tools exposed by the Gateway (Lambda targets, Web Search target, ...) as LangChain tools."""
    if not (S.ENABLE_GATEWAY and S.GATEWAY_URL):
        return []
    if _CACHE["tools"] is not None and time.time() < _CACHE["expires"]:
        return _CACHE["tools"]

    token = await get_gateway_token()
    client = MultiServerMCPClient(
        {
            "agentcore-gateway": {
                "transport": "streamable_http",
                "url": S.GATEWAY_URL,
                "headers": {"Authorization": f"Bearer {token}"},
            }
        }
    )
    tools = await client.get_tools()
    _CACHE.update(tools=tools, expires=time.time() + _TTL_SECONDS)
    return tools
