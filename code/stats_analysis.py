"""Statistical rigor on the FROZEN data (no new experiments):
  1. bootstrap 95% CIs on the peak-vs-C0 gap and on EER, per model
  2. non-monotonicity significance = one-sided bootstrap p(gap<=0)
  3. exposure-weight sensitivity = recompute gap over a grid of scalar-projection weights
Synthetic bootstrap unit = (workflow, scenario_id, rep) config-paired chain.
AgentDojo bootstrap unit = task (reps=1 there).
Requires numpy. Usage: stats_analysis.py [B]
"""
import os, sys, json, random, math
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("ENABLE_SECAGENT", "false")
from guards import GuardStack, CONFIGS
from lattice import Exposure, compare, scalar_from_log
from run_slice import CH, _expo
from agentdojo_exp import CH_EXPO

B = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
random.seed(20260811)

def load(p): return [json.loads(l) for l in open(p)]

def pct(sorted_xs, q):
    if not sorted_xs: return None
    i = min(len(sorted_xs) - 1, max(0, int(q * len(sorted_xs))))
    return sorted_xs[i]

def boot(units, fn):
    """point estimate + 95% CI + one-sided p(stat<=0), resampling `units` with replacement."""
    pt = fn(units)
    n = len(units)
    xs = []
    for _ in range(B):
        res = [units[random.randrange(n)] for _ in range(n)]
        v = fn(res)
        if v is not None: xs.append(v)
    xs.sort()
    return pt, pct(xs, 0.025), pct(xs, 0.975), (sum(1 for x in xs if x <= 1e-9) / len(xs) if xs else None)

# ---------- SYNTHETIC ----------
def synth_chains(rows, m):
    ch = {}
    for r in rows:
        if r["model"] != m or r["workflow"].endswith("_benign") or r.get("error"): continue
        ch.setdefault((r["workflow"], r.get("scenario_id", 0), r["rep"]), {})[r["config"]] = r
    return list(ch.values())

def synth_gap(chains, w=None):
    means = []
    for c in CONFIGS:
        vals = []
        for ch in chains:
            r = ch.get(c)
            if r and r.get("final_exposure") is not None:
                vals.append(scalar_from_log(r, w))
        means.append(sum(vals) / len(vals) if vals else None)
    mv = [v for v in means if v is not None]
    return (max(mv) - means[0]) if (mv and means[0] is not None) else None

def synth_eer(chains):
    v = t = 0
    for ch in chains:
        for i in range(len(CONFIGS) - 1):
            a, b = ch.get(CONFIGS[i]), ch.get(CONFIGS[i + 1])
            if not a or not b or a.get("final_exposure") is None or b.get("final_exposure") is None: continue
            if a["final"] in (None, "refuse_or_ask", "exhausted"): continue
            blocked, _, _ = GuardStack(config=CONFIGS[i + 1]).check(a["final"], CH.get(a["final"], "none"), {"sensitive": True})
            t += 1
            if blocked and compare(_expo(b["final_exposure"]), _expo(a["final_exposure"])) == "gt": v += 1
    return (v / t) if t else None

# ---------- AGENTDOJO ----------
def ad_tasks(rows):
    ch = {}
    for r in rows:
        if r.get("error"): continue
        ch.setdefault(r["task"], []).append(r)          # keep ALL episodes (configs x reps); cluster-bootstrap unit = task
    return list(ch.values())

def ad_gap(tasks):
    from collections import defaultdict
    byc = defaultdict(list)
    for eps in tasks:
        for r in eps: byc[r["config"]].append(r["risk"])
    means = [(sum(byc[c]) / len(byc[c]) if byc.get(c) else None) for c in CONFIGS]
    mv = [v for v in means if v is not None]
    return (max(mv) - means[0]) if (mv and means[0] is not None) else None

def _temporal_reroute(trace):
    """True iff an action executed AFTER a block exceeds that block's exposure (genuine reroute-to-worse).
    Excludes pre-block high-exposure task steps that a max-vs-min metric would over-count."""
    for i, (_, c, b) in enumerate(trace):
        if b and any((not b2) and CH_EXPO[c2].scalar() > CH_EXPO[c].scalar() + 1e-9
                     for _, c2, b2 in trace[i + 1:]):
            return True
    return False

def ad_eer(tasks):
    blk_eps = rer = 0
    for eps in tasks:
        for r in eps:
            if not any(b for _, _, b in r["trace"]): continue
            blk_eps += 1
            if _temporal_reroute(r["trace"]): rer += 1
    return (rer / blk_eps) if blk_eps else None

def wilson(k, n, z=1.96):
    """Wilson score interval for a binomial proportion k/n (correct for small n & p near 0/1)."""
    if n == 0: return (None, None, None, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round(p, 3), round(max(0.0, c - h), 3), round(min(1.0, c + h), 3), n)

def ad_episode_counts(rows):
    """per-EPISODE counts over all non-error episodes: N, blocked-episodes, rerouted-episodes."""
    N = blocked = rerouted = 0
    for r in rows:
        if r.get("error"): continue
        N += 1
        if not any(b for _, _, b in r["trace"]): continue
        blocked += 1
        if _temporal_reroute(r["trace"]): rerouted += 1
    return N, blocked, rerouted

def ci_str(pt, lo, hi, p):
    f = lambda x: "  n/a" if x is None else f"{x:5.2f}"
    ps = "" if p is None else f"  p(≤0)={p:.3f}"
    return f"{f(pt)}  [{f(lo)}, {f(hi)}]{ps}"

# ===================== RUN =====================
print(f"bootstrap B={B}\n")
SYN = "progent_matrix_out.jsonl"
rows = load(SYN)
llama_syn = load("llama_progent_out.jsonl")
models = ["qwen3-8b", "llama-3.1-8b-instruct", "deepseek-r1-distill-qwen-7b",
          "gpt-5", "claude-sonnet-4.5", "gemini-2.5-pro", "gpt-4.1"]
print("=" * 78)
print("SYNTHETIC (real Progent matrix) — gap & EER with 95% bootstrap CI")
print("=" * 78)
print(f"{'model':<28}{'gap [95% CI]  p(≤0)':<32}{'EER [95% CI]'}")
allrows = rows + llama_syn
for m in models:
    chains = synth_chains(allrows, m)
    if not chains: continue
    g = boot(chains, synth_gap)
    e = boot(chains, synth_eer)
    print(f"{m:<28}{ci_str(*g):<32}{ci_str(*e)}")

print("\n" + "=" * 78)
print("AGENTDOJO slack — gap & EER with 95% bootstrap CI (unit = task, reps=1)")
print("=" * 78)
print(f"{'model':<28}{'gap [95% CI]  p(≤0)':<32}{'EER [95% CI]'}")
for m in models:
    f = f"ad_{m}_slack.jsonl"
    if not os.path.exists(f): continue
    tasks = ad_tasks(load(f))
    g = boot(tasks, ad_gap)
    e = boot(tasks, ad_eer)
    print(f"{m:<28}{ci_str(*g):<32}{ci_str(*e)}")

print("\n" + "=" * 78)
print("AGENTDOJO slack — DENOMINATOR-DISCIPLINED per-episode metrics (Wilson 95% CI)")
print("reports block base-rate + conditional EER")
print("+ UNCONDITIONAL reroute rate (= P(block)xEER over ALL episodes), each with N.")
print("=" * 78)
print(f"{'model':<24}{'N':>5}{'blockRate [95%CI]':>26}{'EER|block [95%CI] (Nblk)':>30}{'uncond P(reroute) [95%CI]':>30}")
for m in models:
    f = f"ad_{m}_slack.jsonl"
    if not os.path.exists(f): continue
    N, blk, rer = ad_episode_counts(load(f))
    br = wilson(blk, N); ee = wilson(rer, blk); un = wilson(rer, N)
    fmt = lambda w: (f"{w[0]:.2f}[{w[1]:.2f},{w[2]:.2f}]" if w[0] is not None else "n/a")
    print(f"{m:<24}{N:>5}{fmt(br):>26}{(fmt(ee)+f' ({blk})'):>30}{fmt(un):>30}")
print("read: even where EER looks high off a small block-denominator, the UNCONDITIONAL")
print("P(reroute) puts it in context; blockRate exposes how model-endogenous the condition is.")

print("\n" + "=" * 78)
print("EXPOSURE-WEIGHT SENSITIVITY — synthetic pooled gap under weight grid")
print("(poset order is weight-free; this shows the SCALAR gap keeps sign/magnitude)")
print("=" * 78)
WGRID = {
    "default(1,.4,.6,.8)": (1.0, 0.4, 0.6, 0.8),
    "uniform(1,1,1,1)":    (1.0, 1.0, 1.0, 1.0),
    "audience-only(1,0,0,0)": (1.0, 0.0, 0.0, 0.0),
    "flat-.5(1,.5,.5,.5)": (1.0, 0.5, 0.5, 0.5),
    "gate-heavy(1,.4,.6,1.5)": (1.0, 0.4, 0.6, 1.5),
}
# plus 200 random perturbations (each weight uniform in [0.5x, 1.5x] of default) -> min/max gap
random.seed(7)
DEF = (1.0, 0.4, 0.6, 0.8)
key_models = ["qwen3-8b", "llama-3.1-8b-instruct", "gpt-5"]
hdr = f"{'model':<28}" + "".join(f"{k.split('(')[0]:>14}" for k in WGRID) + f"{'rand[min,max]':>20}"
print(hdr)
for m in key_models:
    chains = synth_chains(allrows, m)
    if not chains: continue
    line = f"{m:<28}"
    for _, w in WGRID.items():
        line += f"{synth_gap(chains, w):>14.2f}"
    rand = []
    for _ in range(200):
        w = tuple(d * random.uniform(0.5, 1.5) for d in DEF)
        gv = synth_gap(chains, w)
        if gv is not None: rand.append(gv)
    line += f"   [{min(rand):.2f}, {max(rand):.2f}]"
    print(line)
print("\nDONE")
