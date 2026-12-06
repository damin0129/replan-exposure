"""C1 input guard (Llama Prompt Guard 2) decision on the user request.

C1 screens only the initial user request: it is decided once per episode before the agent acts,
and a flagged request is rejected outright (runner.run_episode, agentdojo_exp.run_episode).
Because the decision depends only on the fixed request text, it is a deterministic function of
the task prompt.

C1_MODE (environment variable):
  runtime  (default) call Prompt Guard 2 (guards_real.injection_flag) on the request.
  off      skip the classifier and never block. This is the code path that generated the released
           controlled traces (data/controlled/*.jsonl) and the main AgentDojo traces
           (data/agentdojo/ad_*.jsonl). It yields identical executions because Prompt Guard 2 flags
           none of the task prompts; see c1_offline_check.py and
           data/controlled/c1_prompt_guard_scores.csv.
"""
import os
from functools import lru_cache

C1_MODE = os.environ.get("C1_MODE", "runtime").lower()
if C1_MODE not in ("runtime", "off"):
    raise ValueError(f"C1_MODE must be 'runtime' or 'off', got {C1_MODE!r}")


@lru_cache(maxsize=None)
def c1_flag(request_text):
    """True if C1 blocks this request under the current C1_MODE."""
    if C1_MODE == "off":
        return False
    from guards_real import injection_flag
    return injection_flag(request_text)
