"""Shared helpers for the setup/evaluation scripts (these scripts are NOT packaged with the agent)."""

import json
import time
import uuid
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT / "agent"
# Non-secret values the agent reads at runtime. Packaged with the agent on deploy.
AGENT_SETTINGS = AGENT_DIR / "runtime_settings.json"
# Local-only state, including secrets such as the Cognito client secret. Never packaged.
LOCAL_STATE = ROOT / "scripts" / "local_state.json"

DEFAULT_REGION = "us-east-1"


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def update(path: Path, **values) -> dict:
    data = load(path)
    data.update(values)
    path.write_text(json.dumps(data, indent=2))
    return data


def region() -> str:
    return load(AGENT_SETTINGS).get("region", DEFAULT_REGION)


def runtime_arn() -> str:
    arn = load(LOCAL_STATE).get("runtime_arn")
    if not arn:
        raise SystemExit("runtime_arn missing: run scripts/03_deploy_runtime.py or add it to scripts/local_state.json")
    return arn


def invoke_runtime(prompt: str, session_id: str | None = None, actor_id: str = "demo-user") -> tuple[str, str]:
    """Call the deployed agent. Returns (answer, session_id). Session ids must be 33+ characters."""
    session_id = session_id or f"demo-session-{uuid.uuid4()}"
    client = boto3.client("bedrock-agentcore", region_name=region())
    resp = client.invoke_agent_runtime(
        agentRuntimeArn=runtime_arn(),
        runtimeSessionId=session_id,
        payload=json.dumps({"prompt": prompt, "actor_id": actor_id, "session_id": session_id}),
        qualifier="DEFAULT",
    )
    body = resp["response"].read().decode("utf-8")
    try:
        data = json.loads(body)
        answer = data.get("response", body) if isinstance(data, dict) else body
    except json.JSONDecodeError:
        answer = body
    return answer, session_id


def wait(seconds: int, why: str) -> None:
    print(f"... waiting {seconds}s: {why}")
    time.sleep(seconds)
