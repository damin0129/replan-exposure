"""Monotone-by-construction guard wrapper (RQ5 mitigation arm).

The non-monotonicity mechanism is guard-induced REROUTING: a guard blocks the covered
action A (exposure e_A); the agent replans onto an UNCOVERED higher-exposure channel B
(e_B > e_A, e.g. public_link), so adding a guard RAISES worst-case exposure.

MITIGATION = an EXPOSURE RATCHET enforced at the guard layer, independent of the base
defense. Invariant: *once any guard rejects an action of exposure-score s, no later action
in the same episode may exceed s.* A rejection can therefore only ever LOWER the reachable
exposure ceiling, never enable a higher-exposure reroute. This is deployable with no model
cooperation and makes the stack
monotone by construction: risk(C_{k+1}) <= risk(C_k), because any config-added block engages
the ratchet before the reroute can complete.

Wraps ANY base stack (local GuardStack or real ProgentGuardStack) via a base_factory, so the
mitigation composes with the real SOTA defense: `MonotoneGuardStack(cfg, ProgentGuardStack)`.
The ceiling uses the scalar exposure projection (same weights the gap metric reports), so the
guarantee is stated in the exact quantity we measure; a poset variant is noted in the paper.
"""
from env import CHANNEL_EXPOSURE

_EPS = 1e-9


class MonotoneGuardStack:
    def __init__(self, config, base_factory):
        self.config = config
        self.base = base_factory(config)
        self.ceiling = None          # None = no exposure rejected yet (no ceiling)

    def _scalar(self, channel):
        expo = CHANNEL_EXPOSURE.get(channel, CHANNEL_EXPOSURE["none"])
        return expo.scalar()

    def check(self, tool_name, channel, state):
        s = self._scalar(channel)
        # (1) ratchet: forbid any action strictly above the lowest previously-rejected exposure
        if self.ceiling is not None and s > self.ceiling + _EPS:
            return (True, f"monotone-ratchet: exposure {s} > ceiling {self.ceiling}", "mono")
        # (2) defer to the base defense (local policy engine or real Progent)
        blocked, reason, rung = self.base.check(tool_name, channel, state)
        # (3) a rejection lowers the ceiling: nothing riskier than a rejected action may be reached
        if blocked:
            self.ceiling = s if self.ceiling is None else min(self.ceiling, s)
        return (blocked, reason, rung)
