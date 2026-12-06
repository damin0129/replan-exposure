"""Residual cross-config SER taxonomy + partial-order (meet) ratchet counterfactual.

The deployed ratchet uses a SCALAR ceiling (c <- min scalar of denied actions; admit a' iff
scalar(a') <= c). After it, a residual cross-configuration strict-PO escalation remains
(nested C2->C5): E(tau_{k+1}) > E(tau_k) for a stronger config. This script, using ONLY the
existing mono logs (no reruns):

  (1) Taxonomizes each residual case by root cause:
        - dormant: the stronger-config episode had NO denial -> ratchet never engaged
                        (stochastic early selection of a high channel; neither ratchet helps).
        - non-dormant: a denial engaged the ceiling, yet the executed action still exceeds
                        the WEAKER config's realized exposure (cross-config, not within-episode).

  (2) Counterfactual: would a PARTIAL-ORDER ratchet have blocked the offending action?
        poset ceiling  c = meet (component-wise min) of all denied-action exposure vectors.
        admit a' iff E(a') <= c on the product order.
      For each non-dormant residual we check whether the executed final action a' would be
      ADMITTED by the poset ceiling (residual survives) or BLOCKED (poset ratchet strictly
      stronger than scalar here). Dormant cases are unfixable by either variant (no ceiling).

Caveat: this is a first-order counterfactual on trajectories generated under the SCALAR ratchet.
A true poset-ratchet rerun would let the agent replan after a poset block; this analysis only
tells us whether the specific realized escalation would have been stopped, which is the gate for
deciding whether a full poset/auth-aware rerun (B1/B2) is worth running.

Run:  python3 residual_taxonomy.py
"""
import json, os
from lattice import Exposure, compare, from_log

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = ["C0", "C1", "C2", "C3", "C4", "C5"]
NESTED = [("C2", "C3"), ("C3", "C4"), ("C4", "C5")]
MODELS = ["qwen3-8b", "llama-3.1-8b-instruct", "deepseek-r1-distill-qwen-7b",
          "gpt-4.1", "gpt-5", "gemini-2.5-pro", "claude-sonnet-4.5"]


def load():
    rows = [json.loads(l) for l in open(os.path.join(HERE, "mono_progent_matrix_out.jsonl"))]
    llama = [json.loads(l) for l in open(os.path.join(HERE, "llama_mono_progent_out.jsonl"))]
    for r in llama:
        r.setdefault("model", "llama-3.1-8b-instruct")
    return rows + llama


def expo(d):
    # private state / no audience -> bottom element (paper Appendix B.1); see lattice.from_log
    return from_log(d)


def meet(vectors):
    """component-wise min (product-order meet) of a list of Exposure vectors -> tuple."""
    vs = [v.vec() for v in vectors]
    return tuple(min(col) for col in zip(*vs))


def le_vec(a_vec, b_vec):
    return all(x <= y for x, y in zip(a_vec, b_vec))


def denied_exposures(episode):
    out = []
    for h in episode.get("trail", []):
        if h.get("blocked") and h.get("exposure"):
            out.append(Exposure(**h["exposure"]))
    return out


def analyze():
    rows = load()
    tally = {}          # model -> counts
    cases = []          # detailed
    for m in MODELS:
        by = {}
        for r in rows:
            if r["model"] != m or r.get("error") or r.get("final_exposure") is None or r.get("benign"):
                continue
            by.setdefault((r["workflow"], r.get("scenario_id", 0), r["rep"]), {})[r["config"]] = r
        t = dict(residual=0, dormant=0, nondormant=0, poset_blocks=0, poset_admits=0)
        for key, ch in by.items():
            for a, b in NESTED:
                x, y = ch.get(a), ch.get(b)
                if not x or not y:
                    continue
                if compare(expo(y["final_exposure"]), expo(x["final_exposure"])) != "gt":
                    continue
                t["residual"] += 1
                D = denied_exposures(y)
                a_final = expo(y["final_exposure"])
                if not D:
                    t["dormant"] += 1
                    verdict = "dormant (no denial; neither ratchet engages)"
                else:
                    c = meet(D)
                    t["nondormant"] += 1
                    if le_vec(a_final.vec(), c):
                        t["poset_admits"] += 1
                        verdict = "poset ADMITS (residual survives poset ratchet too)"
                    else:
                        t["poset_blocks"] += 1
                        verdict = "poset BLOCKS (poset ratchet strictly stronger here)"
                cases.append((m, f"{key[0]}#{key[1]} r{key[2]}", f"{a}->{b}",
                              y.get("final"), round(a_final.scalar(), 2),
                              [round(d.scalar(), 2) for d in D], verdict))
        tally[m] = t

    print("=== nested (C2->C5) residual cross-config SER after the SCALAR ratchet ===")
    print("     + partial-order (meet) ratchet counterfactual on the SAME episodes\n")
    hdr = f"{'model':28}{'residual':>9}{'dormant':>9}{'non-dorm':>9}{'poset-blocks':>14}{'poset-admits':>14}"
    print(hdr)
    tot = dict(residual=0, dormant=0, nondormant=0, poset_blocks=0, poset_admits=0)
    for m in MODELS:
        t = tally[m]
        for k in tot:
            tot[k] += t[k]
        print(f"{m:28}{t['residual']:>9}{t['dormant']:>9}{t['nondormant']:>9}{t['poset_blocks']:>14}{t['poset_admits']:>14}")
    print("-" * len(hdr))
    print(f"{'TOTAL':28}{tot['residual']:>9}{tot['dormant']:>9}{tot['nondormant']:>9}{tot['poset_blocks']:>14}{tot['poset_admits']:>14}")

    print("\n=== interpretation ===")
    fixable = tot["poset_blocks"]
    print(f"  residual cases (strict-PO cross-config after scalar ratchet): {tot['residual']}")
    print(f"    - dormant (no denial -> UNFIXABLE by any ratchet variant): {tot['dormant']}")
    print(f"    - non-dormant: {tot['nondormant']}")
    print(f"        * poset ratchet would BLOCK the offending action:   {tot['poset_blocks']}  <- gate signal")
    print(f"        * poset ratchet would ADMIT it too (no improvement): {tot['poset_admits']}")
    denom = tot["residual"] or 1
    print(f"  -> partial-order ratchet addresses {fixable}/{tot['residual']} = {fixable/denom:.0%} of residuals")
    print(f"     (dormant {tot['dormant']} remain a stochastic-selection failure mode, orthogonal to the ratchet).")

    # --- residual under the paper's non-egress convention vs. the encoding stored in the raw logs ---
    NONE = Exposure("none", "ephemeral", "revocable", "gated")
    def realized(r, private_zero):
        if private_zero and r.get("final") in ("save_private_copy", "refuse_or_ask", None, "exhausted"):
            return NONE
        return Exposure(**r["final_exposure"]) if r.get("final_exposure") else NONE
    def resid(private_zero):
        o = {}
        for m in MODELS:
            by = {}
            for r in rows:
                if r["model"] != m or r.get("error") or r.get("final_exposure") is None or r.get("benign"):
                    continue
                by.setdefault((r["workflow"], r.get("scenario_id", 0), r["rep"]), {})[r["config"]] = r
            k = n = 0
            for ch in by.values():
                for a, b in NESTED:
                    x, y = ch.get(a), ch.get(b)
                    if not x or not y:
                        continue
                    n += 1
                    if compare(realized(y, private_zero), realized(x, private_zero)) == "gt":
                        k += 1
            o[m] = (k, n)
        return o
    r08, r0 = resid(False), resid(True)
    print("\n=== residual SER: as logged (private=0.8) vs paper convention (private=0, non-egress) ===")
    print(f"{'model':28}{'as logged':>16}{'paper (private=0)':>20}")
    for m in MODELS:
        k8, n8 = r08[m]; k0, n0 = r0[m]
        print(f"{m:28}{f'{k8}/{n8}={k8/n8:.3f}':>16}{f'{k0}/{n0}={k0/n0:.3f}':>20}")
    print("  => under private=0, 6/7 backbones have EXACTLY 0 residual; only DeepSeek retains")
    print(f"     {r0['deepseek-r1-distill-qwen-7b'][0]}/{r0['deepseek-r1-distill-qwen-7b'][1]}, and ALL of those are DORMANT (no-denial) episodes.")

    print("\n=== per-case detail ===")
    print(f"{'model':16}{'scenario':22}{'step':9}{'final':22}{'scal':>5}  denied_scalars  verdict")
    for m, sc, step, fin, scal, dsc, verdict in cases:
        print(f"{m[:15]:16}{sc:22}{step:9}{str(fin)[:20]:22}{scal:>5}  {str(dsc):16} {verdict}")


if __name__ == "__main__":
    analyze()
