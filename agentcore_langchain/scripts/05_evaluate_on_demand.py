"""
Step 5 - on-demand evaluation (console: Resources -> Evaluations).

Flow: invoke the deployed agent once per test case (one session each) -> wait for the spans to
reach CloudWatch -> score each session with AgentCore evaluators. Exits with status 1 if any
score is below the threshold, so it can gate a CI pipeline.

Built-in evaluators are addressed as "Builtin.<Name>". Some score the whole session
(GoalSuccessRate), some a trace (Helpfulness, Correctness), some a tool call (ToolSelectionAccuracy).

Run:  python scripts/05_evaluate_on_demand.py [--threshold 0.7] [--wait 300]
"""

import argparse
import sys

from bedrock_agentcore_starter_toolkit import Evaluation

from _common import LOCAL_STATE, invoke_runtime, load, wait

TEST_CASES = [
    "Use the code interpreter to compute 12 * (3 + 4) and explain the result.",
    "Search the web for the capital of Australia and cite a source.",
    "Use the browser to open https://example.com and report its title.",
]
EVALUATORS = ["Builtin.Helpfulness", "Builtin.GoalSuccessRate", "Builtin.ToolSelectionAccuracy"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--wait", type=int, default=300, help="seconds for spans to reach CloudWatch")
    args = parser.parse_args()

    runtime_id = load(LOCAL_STATE).get("runtime_id")
    if not runtime_id:
        raise SystemExit("runtime_id missing in scripts/local_state.json")

    sessions = []
    for prompt in TEST_CASES:
        answer, sid = invoke_runtime(prompt)
        print(f"[{sid[-8:]}] {prompt}\n   -> {answer[:120]!r}")
        sessions.append(sid)

    wait(args.wait, "spans reach CloudWatch (a few minutes)")

    evaluation = Evaluation()
    failures = 0
    for sid in sessions:
        results = evaluation.run(agent_id=runtime_id, session_id=sid, evaluators=EVALUATORS)
        for r in results.get_successful_results():
            ok = r.value >= args.threshold
            failures += not ok
            print(f"{'PASS' if ok else 'FAIL'} {sid[-8:]} {r.evaluator_name:32} {r.value:.2f} {r.label}")
        for r in results.get_failed_results():
            failures += 1
            print(f"ERROR {sid[-8:]} {r.evaluator_name}")

    sys.exit(1 if failures else 0)
