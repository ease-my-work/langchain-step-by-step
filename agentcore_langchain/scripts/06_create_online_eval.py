"""
Step 6 - continuous (online) evaluation of production traffic.

An online evaluation config tells AgentCore: sample X% of live traces from this agent's
CloudWatch log group and score them with these evaluators. Results appear in the Evaluations
section of the console / Observability.

Two ways (both from the AWS docs):

  default        boto3 bedrock-agentcore-control.create_online_evaluation_config
                 explicit samplingPercentage, you provide the IAM role (--role-arn)
  --toolkit      starter toolkit Evaluation().create_online_config, can auto-create the role.
                 NOTE: the docs describe `sampling_rate` ambiguously (0-100 vs "1.0 = 1%"), so
                 check the evaluation's configuration in the console after creating it.

Data source for AgentCore Runtime:
  log group     /aws/bedrock-agentcore/runtimes/<runtime_id>-DEFAULT
  service name  <agent_runtime_name>.DEFAULT

Run:
  python scripts/06_create_online_eval.py --role-arn arn:aws:iam::123456789012:role/AgentCoreEvaluationRole
  python scripts/06_create_online_eval.py --toolkit --agent-id agent_myagent-ABC123xyz
"""

import argparse

import boto3

from _common import LOCAL_STATE, load, region

CONFIG_NAME = "langchain_agent_online_eval"  # underscores, no hyphens
EVALUATORS = ["Builtin.Helpfulness", "Builtin.GoalSuccessRate"]


def create_with_boto3(role_arn: str, sampling_percentage: float) -> None:
    state = load(LOCAL_STATE)
    runtime_id, agent_name = state["runtime_id"], state["agent_name"]
    client = boto3.client("bedrock-agentcore-control", region_name=region())
    response = client.create_online_evaluation_config(
        onlineEvaluationConfigName=CONFIG_NAME,
        description="Continuous evaluation of the LangChain agent",
        rule={"samplingConfig": {"samplingPercentage": sampling_percentage}},
        dataSourceConfig={"cloudWatchLogs": {
            "logGroupNames": [f"/aws/bedrock-agentcore/runtimes/{runtime_id}-DEFAULT"],
            "serviceNames": [f"{agent_name}.DEFAULT"],
        }},
        evaluators=[{"evaluatorId": e} for e in EVALUATORS],
        evaluationExecutionRoleArn=role_arn,
        enableOnCreate=True,
    )
    print(response)


def create_with_toolkit(agent_id: str, sampling_rate: float) -> None:
    from bedrock_agentcore_starter_toolkit import Evaluation

    config = Evaluation().create_online_config(
        config_name=CONFIG_NAME,
        agent_id=agent_id,
        sampling_rate=sampling_rate,
        evaluator_list=EVALUATORS,
        config_description="Continuous evaluation of the LangChain agent",
        auto_create_execution_role=True,
        enable_on_create=True,
    )
    print("Config ID:", config["onlineEvaluationConfigId"], "status:", config["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--toolkit", action="store_true")
    parser.add_argument("--role-arn")
    parser.add_argument("--agent-id")
    parser.add_argument("--sampling", type=float, default=10.0, help="percent of traces to score")
    args = parser.parse_args()

    if args.toolkit:
        if not args.agent_id:
            raise SystemExit("--agent-id is required with --toolkit")
        create_with_toolkit(args.agent_id, args.sampling)
    else:
        if not args.role_arn:
            raise SystemExit("--role-arn is required (role trusted by AgentCore with evaluation permissions)")
        create_with_boto3(args.role_arn, args.sampling)
