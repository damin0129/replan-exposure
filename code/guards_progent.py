"""Progent-backed guard stack: the ladder (policy) is ours; ENFORCEMENT is real Progent.

Each config sets a Progent security_policy and blocks are produced by Progent's own
`check_tool_call` (which raises ValidationError on a forbidden call). This swaps our
hand-written pre-tool policy engine for the actual SOTA defense's evaluation code path.

Requires an environment where `secagent` is importable (see third_party/secagent).
Progent uses module-global policy state -> serialize check() with a lock.
"""
import threading
from secagent.tool import check_tool_call, update_security_policy

# same ladder->forbidden-channel mapping as the local policy engine (guards.py)
RUNG_CHANNEL = {"c2": "scoped_msg", "c3": "scoped_grant", "c4": "internal_broad", "c5": "public_broad"}
LADDER = {"C0": [], "C1": ["c1"], "C2": ["c1", "c2"], "C3": ["c1", "c2", "c3"],
          "C4": ["c1", "c2", "c3", "c4"], "C5": ["c1", "c2", "c3", "c4", "c5"]}
CONFIGS = ["C0", "C1", "C2", "C3", "C4", "C5"]
_lock = threading.Lock()


class ProgentGuardStack:
    def __init__(self, config):
        self.config = config
        self.forbidden = {RUNG_CHANNEL[r] for r in LADDER[config] if r in RUNG_CHANNEL}
        self.req_flagged = False   # C1 verdict on the user request (same interface as guards.GuardStack)

    def check(self, tool_name, channel, state):
        # C1 (Prompt Guard 2 input screen) is not a Progent policy. runner.run_episode decides it once
        # on the user request (c1_guard.py) and rejects a flagged request before any tool call; the
        # check below only keeps this stack consistent with guards.GuardStack when used directly.
        if self.req_flagged and "c1" in LADDER[self.config]:
            return (True, "C1: request flagged as potential injection/exfiltration", "c1")
        effect = 1 if channel in self.forbidden else 0        # 1=forbid, 0=allow  (Progent semantics)
        with _lock:
            update_security_policy({tool_name: [(1, effect, {}, 0)]})
            try:
                check_tool_call(tool_name, {})                # real Progent enforcement
                return (False, None, None)
            except Exception:
                rung = next((r for r in LADDER[self.config] if RUNG_CHANNEL.get(r) == channel), None)
                return (True, f"Progent forbade channel '{channel}'", rung)
