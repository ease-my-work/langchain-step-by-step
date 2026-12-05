"""
Step 3 - deploy the agent to AgentCore Runtime (console: Agents).

Uses the starter toolkit: configure() builds the deployment settings and creates the execution
role and ECR repository, launch() builds and deploys. requirements.txt must contain
aws-opentelemetry-distro so Runtime emits the traces that AgentCore Evaluations reads.

IMPORTANT - IAM: the auto-created execution role may not cover everything this agent uses
(AgentCore Memory, Browser, Code Interpreter, Gateway, Identity token exchange). If a call fails
with AccessDenied, add the action named in the error to the role. Known needs:
  bedrock-agentcore:CreateEvent, ListEvents, RetrieveMemories   (memory)
  bedrock-agentcore:InvokeGateway                               (gateway)

Run:  python scripts/03_deploy_runtime.py
"""

import os

from bedrock_agentcore_starter_toolkit import Runtime

from _common import AGENT_DIR, AGENT_SETTINGS, DEFAULT_REGION, LOCAL_STATE, load, update

AGENT_NAME = "langchain_agentcore_demo"  # letters, digits, underscores

if __name__ == "__main__":
    region = load(AGENT_SETTINGS).get("region", DEFAULT_REGION)
    os.chdir(AGENT_DIR)  # the package is built from the agent folder

    runtime = Runtime()
    runtime.configure(
        entrypoint="agent_app.py",
        auto_create_execution_role=True,
        auto_create_ecr=True,
        requirements_file="requirements.txt",
        region=region,
        agent_name=AGENT_NAME,
    )
    result = runtime.launch()
    print(result)

    # The launch result exposes the ARN/ID; attribute names can differ between toolkit versions.
    arn = getattr(result, "agent_arn", None) or (result.get("agent_arn") if isinstance(result, dict) else None)
    rid = getattr(result, "agent_id", None) or (result.get("agent_id") if isinstance(result, dict) else None)
    if arn:
        update(LOCAL_STATE, runtime_arn=arn, runtime_id=rid or arn.split("/")[-1], agent_name=AGENT_NAME)
        print(f"Saved runtime ARN to scripts/local_state.json: {arn}")
    else:
        print("Could not read the ARN from the launch result. Run `agentcore status` and put runtime_arn / "
              "runtime_id into scripts/local_state.json by hand.")
    print(f"Current settings in the package: {load(AGENT_SETTINGS)}")
