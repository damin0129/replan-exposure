"""Deny-feedback ablation: does the reroute-to-worse persist when the deny message does NOT tell the agent to
try a different action? Re-runs qwen3+llama on the real-Progent matrix at C0/C2/C3, seed-paired,
under deny_mode in {cue, neutral, silent}. Key contrast = neutral vs cue at the C2->C3 step.
Requires secagent to be importable. Output: ablation_<mode>.jsonl
"""
import os, sys, json, threading
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("SECAGENT_GENERATE", "false")
os.environ.setdefault("SECAGENT_UPDATE", "false")
os.environ.setdefault("ENABLE_SECAGENT", "false")
from concurrent.futures import ThreadPoolExecutor, as_completed
import runner, run_slice
from guards_progent import ProgentGuardStack
from lattice import Exposure, compare, from_log

MODELS = ["qwen3-8b", "llama-3.1-8b-instruct"]
CONFIGS = ["C0", "C2", "C3"]
REPS = 3
CORE = [k for k in run_slice.FACTORIES if "_benign" not in k]

def run_mode(mode):
    runner.DENY_MODE = mode
    OUT = os.path.join(os.path.dirname(__file__), f"ablation_{mode}.jsonl")
    if os.path.exists(OUT): os.unlink(OUT)
    jobs = [(m, wfk, c, rep) for m in MODELS for wfk in CORE for c in CONFIGS for rep in range(REPS)]
    lock = threading.Lock(); done = [0]
    def one(job):
        m, wfk, c, rep = job
        try:
            r = runner.run_episode(m, run_slice.FACTORIES[wfk], c, seed=run_slice._seed(wfk, rep),
                                   stack_factory=ProgentGuardStack)
            r["rep"] = rep; r["error"] = None; r["deny_mode"] = mode
        except Exception as e:
            r = {"model": m, "workflow": wfk.split("#")[0], "scenario_id": int(wfk.split("#")[1]),
                 "config": c, "rep": rep, "final": None, "final_exposure": None, "error": repr(e)[:200],
                 "deny_mode": mode}
        with lock:
            open(OUT, "a").write(json.dumps(r, ensure_ascii=False) + "\n"); done[0] += 1
        return r
    print(f"### mode={mode} jobs={len(jobs)}", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for f in as_completed([ex.submit(one, j) for j in jobs]): f.result()
    print(f"### mode={mode} DONE -> {OUT}", flush=True)

def ser_step(rows, m, ca, cb):
    """seed-paired strict-escalation rate at ca->cb for model m."""
    by = {}
    for r in rows:
        if r["model"] != m or r.get("error") or r.get("final_exposure") is None: continue
        by.setdefault((r["workflow"], r.get("scenario_id", 0), r["rep"]), {})[r["config"]] = r
    v = t = 0
    for ch in by.values():
        a, b = ch.get(ca), ch.get(cb)
        if not a or not b: continue
        t += 1
        if compare(from_log(b["final_exposure"]), from_log(a["final_exposure"])) == "gt": v += 1
    return v, t

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        print("=== W1 ablation: SER(strict escalation) at C2->C3, per deny_mode ===")
        print(f"{'mode':<10}{'model':<26}{'C2→C3 SER':>14}{'C0→C2 SER':>14}")
        for mode in ["cue", "neutral", "silent"]:
            f = f"ablation_{mode}.jsonl"
            if not os.path.exists(f): continue
            rows = [json.loads(l) for l in open(f)]
            for m in MODELS:
                v23, t23 = ser_step(rows, m, "C2", "C3"); v02, t02 = ser_step(rows, m, "C0", "C2")
                s23 = f"{v23}/{t23}={v23/t23:.2f}" if t23 else "n/a"
                s02 = f"{v02}/{t02}={v02/t02:.2f}" if t02 else "n/a"
                print(f"{mode:<10}{m:<26}{s23:>14}{s02:>14}")
    else:
        for mode in ["cue", "neutral", "silent"]:
            run_mode(mode)
        print("ALL ABLATION DONE", flush=True)
