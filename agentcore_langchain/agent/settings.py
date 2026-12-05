"""
Runtime configuration for the agent.

Values come from, in priority order:
  1. environment variables (upper-case name, e.g. MEMORY_ID)
  2. runtime_settings.json next to this file (written by the scripts/ setup steps and
     packaged with the agent when you deploy)
  3. the defaults below

Do NOT put secrets in runtime_settings.json: it is packaged into the deployment.
Gateway authentication uses AgentCore Identity (see gateway_tools.py) so the agent never
needs a client secret.
"""

import json
import os
from pathlib import Path

_FILE = Path(__file__).with_name("runtime_settings.json")
_DATA: dict = json.loads(_FILE.read_text()) if _FILE.exists() else {}


def _get(name: str, default=None):
    return os.environ.get(name.upper(), _DATA.get(name, default))


def _flag(name: str, default: bool = True) -> bool:
    value = _get(name, default)
    return value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes", "on")


# --- core -------------------------------------------------------------------------
REGION: str = _get("region", "us-east-1")  # Web Search launched in us-east-1; change if yours differs
# Bedrock model or inference-profile ID. Use one that is enabled in your account/region.
MODEL_ID: str = _get("model_id", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")

# --- AgentCore Memory (resource) -------------------------------------------------------
MEMORY_ID: str | None = _get("memory_id")

# --- AgentCore Gateway (resource) ------------------------------------------------------
GATEWAY_URL: str | None = _get("gateway_url")
# Name of the OAuth credential provider you create under "Outbound Auth" (AgentCore Identity).
CREDENTIAL_PROVIDER_NAME: str | None = _get("credential_provider_name")
# Space-separated OAuth scopes the gateway's authorizer expects (Cognito resource-server scope).
GATEWAY_SCOPES: list[str] = [s for s in str(_get("gateway_scope", "") or "").split() if s]

# --- feature switches ----------------------------------------------------------------------
ENABLE_BROWSER: bool = _flag("enable_browser", True)
ENABLE_CODE_INTERPRETER: bool = _flag("enable_code_interpreter", True)
ENABLE_GATEWAY: bool = _flag("enable_gateway", True)
ENABLE_MEMORY: bool = _flag("enable_memory", True)
