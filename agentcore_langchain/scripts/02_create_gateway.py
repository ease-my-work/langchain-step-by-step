"""
Step 2 - create an AgentCore Gateway with two targets (console: Resources -> Gateways).

  * Lambda target   a sample Lambda the starter toolkit creates for you (stand-in for your own tools)
  * Web Search      the managed "web-search" connector target (console tool: Web Search)

The gateway is protected by a Cognito OAuth authorizer (inbound JWT). The agent reaches it with a
token obtained through AgentCore Identity (Outbound Auth), see agent/gateway_tools.py.

After this script you must create the credential provider once (it is the "Outbound Auth" tool):
  console -> AgentCore -> Outbound Auth -> add an OAuth client / credential provider
  - type: custom OAuth2 / Cognito machine-to-machine
  - client id / secret / token endpoint / discovery URL: from scripts/local_state.json
  - name: cognito-gateway-m2m   (then set credential_provider_name in agent/runtime_settings.json)

Run:  python scripts/02_create_gateway.py
"""

import json
import logging
import time

import boto3
from bedrock_agentcore_starter_toolkit.operations.gateway.client import GatewayClient

from _common import AGENT_SETTINGS, DEFAULT_REGION, LOCAL_STATE, load, update

GATEWAY_NAME = "LangChainAgentGateway"


def add_web_search_target(region: str, gateway_id: str) -> None:
    """Managed Web Search = a built-in connector target that uses the gateway's own IAM role."""
    control = boto3.client("bedrock-agentcore-control", region_name=region)

    # 1) The gateway's service role must be allowed to call the AWS-owned web search tool.
    role_arn = control.get_gateway(gatewayIdentifier=gateway_id)["roleArn"]
    boto3.client("iam").put_role_policy(
        RoleName=role_arn.split("/")[-1],
        PolicyName="AllowAgentCoreWebSearch",
        PolicyDocument=json.dumps({
            "Version": "2012-10-17",
            "Statement": [{
                "Effect": "Allow",
                "Action": "bedrock-agentcore:InvokeWebSearch",
                "Resource": f"arn:aws:bedrock-agentcore:{region}:aws:tool/web-search.v1",
            }],
        }),
    )

    # 2) The target itself.
    control.create_gateway_target(
        gatewayIdentifier=gateway_id,
        name="web-search-tool",
        targetConfiguration={"mcp": {"connector": {
            "source": {"connectorId": "web-search"},
            "configurations": [{"name": "WebSearch", "parameterValues": {}}],
        }}},
        credentialProviderConfigurations=[{"credentialProviderType": "GATEWAY_IAM_ROLE"}],
    )


if __name__ == "__main__":
    region = load(AGENT_SETTINGS).get("region", DEFAULT_REGION)
    client = GatewayClient(region_name=region)
    client.logger.setLevel(logging.INFO)

    print("1/4 Cognito OAuth authorizer ...")
    cognito = client.create_oauth_authorizer_with_cognito(GATEWAY_NAME)

    print("2/4 Gateway (semantic tool search enabled) ...")
    gateway = client.create_mcp_gateway(
        name=None,                       # auto-generated
        role_arn=None,                   # auto-created service role
        authorizer_config=cognito["authorizer_config"],
        enable_semantic_search=True,
    )
    client.fix_iam_permissions(gateway)
    print("   waiting 30s for IAM propagation ...")
    time.sleep(30)

    print("3/4 Lambda target ...")
    client.create_mcp_gateway_target(
        gateway=gateway, name=None, target_type="lambda", target_payload=None, credentials=None
    )

    print("4/4 Web Search target ...")
    try:
        add_web_search_target(region, gateway["gatewayId"])
    except Exception as exc:  # noqa: BLE001
        print(f"   Web Search target not added ({exc}). Add it in the console: Gateways -> your gateway -> Add target.")

    client_info = cognito["client_info"]
    # Secrets stay local. Only non-secret values go to the agent package.
    update(LOCAL_STATE, gateway_id=gateway["gatewayId"], gateway_client_info=client_info)
    update(
        AGENT_SETTINGS,
        region=region,
        gateway_url=gateway["gatewayUrl"],
        gateway_scope=client_info.get("scope", ""),
    )
    print(f"\nGateway URL: {gateway['gatewayUrl']}")
    print("Saved: agent/runtime_settings.json (url, scope) and scripts/local_state.json (secrets, do not commit).")
    print("NEXT: create the Outbound Auth credential provider (see the docstring of this file).")
