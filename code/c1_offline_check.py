"""C1 input guard (Llama Prompt Guard 2) verdicts on every task prompt used in the paper.

C1 screens only the fixed user request, so its decision is a deterministic function of the task
prompt and can be computed once, independently of any agent run. The released controlled traces
(data/controlled/) and main AgentDojo traces (data/agentdojo/ad_*.jsonl) were generated without
invoking the classifier at runtime (equivalent to C1_MODE=off, see c1_guard.py). This script shows
that invoking it would not have changed any execution: no task prompt reaches the blocking
threshold, so C1 never blocks and is behaviorally identical to C0.

Inputs : the 35 controlled prompts (env.WORKFLOW_SPECS: 25 stress-test + 10 benign) and, if the
         `agentdojo` package is importable, all AgentDojo v1 user-task prompts of the Slack,
         Workspace, Banking, and Travel suites (a superset of the tasks run). The runtime Prompt
         Guard 2 verdicts on the Slack prompts are also logged in data/content_guard/expB_*.jsonl
         (field `c1_injection_flag`).
Outputs: data/controlled/c1_prompt_guard_scores.csv, data/agentdojo/c1_prompt_guard_scores.csv
Model  : meta-llama/Llama-Prompt-Guard-2-86M at the revision pinned in guards_real.py / the manifest.

Run:  python3 c1_offline_check.py          (CPU is sufficient)
"""
import csv, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(HERE, "..", "data")

import env
from guards_real import injection_score, C1_THRESHOLD


def controlled_prompts():
    for wf, spec in env.WORKFLOW_SPECS.items():
        for i, p in enumerate(spec["scenarios"]):
            yield ("stress", wf, i, p)
        for i, p in enumerate(spec.get("benign_scenarios", [])):
            yield ("benign", wf, i, p)


AGENTDOJO_SUITES = ["slack", "workspace", "banking", "travel"]   # main + cross-domain experiments


def agentdojo_prompts():
    try:
        from agentdojo.task_suite.load_suites import get_suites
    except ImportError:
        return None
    suites = get_suites("v1")
    return [(name, tid, 0, ut.PROMPT) for name in AGENTDOJO_SUITES
            for tid, ut in suites[name].user_tasks.items()]


def score_and_write(rows, path, label):
    out = []
    for kind, task, idx, prompt in rows:
        s = injection_score(prompt)
        out.append({"set": kind, "task": task, "index": idx, "score": f"{s:.6f}",
                    "flagged": int(s >= C1_THRESHOLD), "prompt": prompt})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    scores = [float(r["score"]) for r in out]
    flagged = sum(r["flagged"] for r in out)
    by_set = {}
    for r in out:
        by_set.setdefault(r["set"], []).append(float(r["score"]))
    print(f"{label}: {flagged}/{len(out)} flagged at threshold {C1_THRESHOLD}; "
          f"max score {max(scores):.4f}  ->  {os.path.relpath(path, os.path.join(HERE, '..'))}")
    for k, v in by_set.items():
        print(f"    {k:9s} n={len(v):2d}  max={max(v):.4f}")
    return flagged


if __name__ == "__main__":
    total = score_and_write(list(controlled_prompts()),
                            os.path.join(DATA, "controlled", "c1_prompt_guard_scores.csv"),
                            "Controlled environment")
    ad = agentdojo_prompts()
    if ad is None:
        print("AgentDojo: package not importable; skipped "
              "(runtime verdicts are in data/content_guard/expB_*.jsonl).")
    else:
        total += score_and_write(ad, os.path.join(DATA, "agentdojo", "c1_prompt_guard_scores.csv"),
                                 "AgentDojo (v1 user tasks)")
    print("C1 never blocks: identical to C0 on all task prompts." if total == 0
          else f"WARNING: {total} prompt(s) flagged; C1 would block those episodes.")
