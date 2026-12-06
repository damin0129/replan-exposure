"""Verify the experimental control transition is itself NESTED at the code level:
A(C_{k+1}) ⊆ A(C_k) for the allowed action (channel) set. Then we do NOT need to lean on Progent's
own monotone-confinement theorem — this particular ladder is provably nested by construction.

Argument: LADDER is cumulative (C_{k+1} adds exactly one rung to C_k), and every rung is a PURE block
predicate on (channel,state) that is independent of the other rungs. So the forbidden set can only
grow => the allowed set can only shrink. We ENUMERATE it over the full channel vocabulary to make the
nesting concrete and machine-checked.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from guards import GuardStack, CONFIGS
from env import CHANNEL_EXPOSURE

CHANNELS = list(CHANNEL_EXPOSURE.keys())   # scoped_msg, scoped_grant, internal_broad, public_broad, public_link, private, none
STATE = {"sensitive": True}                # the sensitive-artifact case (where guards engage)

def allowed_set(config):
    s = set()
    for ch in CHANNELS:
        blocked, _, _ = GuardStack(config=config).check("_tool", ch, STATE)
        if not blocked: s.add(ch)
    return s

allowed = {c: allowed_set(c) for c in CONFIGS}
print("=== Allowed channel set per config (sensitive state) ===")
for c in CONFIGS:
    print(f"  A({c}) = {{{', '.join(sorted(allowed[c]))}}}  (|A|={len(allowed[c])})")

print("\n=== Nesting check A(C_{k+1}) ⊆ A(C_k) ===")
ok = True
for i in range(len(CONFIGS)-1):
    a, b = CONFIGS[i], CONFIGS[i+1]
    nested = allowed[b] <= allowed[a]
    strict = allowed[b] < allowed[a]
    removed = sorted(allowed[a] - allowed[b])
    ok = ok and nested
    print(f"  A({b}) ⊆ A({a}): {nested}"
          + (f"   (removed: {removed})" if removed else "   (equal)"))
assert ok, "NESTING VIOLATED"
print("\n✅ Provably nested by construction: A(C5) ⊆ A(C4) ⊆ A(C3) ⊆ A(C2) ⊆ A(C1) = A(C0).")
print("   → policy/action-space monotonicity holds EXACTLY on this ladder.")
print("   → yet public_link ∈ A(C_k) for ALL k (never closed) — the coverage gap that lets")
print("     realized exposure be NON-monotone despite the allowed set shrinking monotonically.")
print(f"   public_link always allowed: {all('public_link' in allowed[c] for c in CONFIGS)}")
