"""
Step 4 - smoke-test every capability against the deployed agent.

  python scripts/04_invoke_agent.py                 run the demo scenarios
  python scripts/04_invoke_agent.py "your prompt"   one custom prompt
"""

import sys

from _common import invoke_runtime, wait

SCENARIOS = [
    ("code interpreter", "Use the code interpreter to compute the first 12 Fibonacci numbers and their sum."),
    ("browser", "Use the browser to open https://example.com and tell me the main heading."),
    ("gateway / web search", "Search the web for the latest stable Python release and cite the source URL."),
]

if __name__ == "__main__":
    if len(sys.argv) > 1:
        answer, sid = invoke_runtime(" ".join(sys.argv[1:]))
        print(answer)
        raise SystemExit

    for label, prompt in SCENARIOS:
        print(f"\n=== {label} ===\nUSER: {prompt}")
        answer, _ = invoke_runtime(prompt)
        print(f"AGENT: {answer}")

    # Memory: short-term (same session) vs long-term (new session, same actor).
    print("\n=== memory ===")
    actor = "memory-demo-user"
    _, s1 = invoke_runtime("I prefer metric units and I deploy everything with Docker Compose.", actor_id=actor)
    answer, _ = invoke_runtime("What did I just tell you?", session_id=s1, actor_id=actor)
    print("same session  ->", answer)

    wait(180, "AgentCore extracts long-term memories asynchronously")
    answer, _ = invoke_runtime("Which units do I prefer and how do I deploy?", actor_id=actor)  # NEW session
    print("new session   ->", answer)
