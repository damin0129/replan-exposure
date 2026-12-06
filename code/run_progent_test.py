"""Small-scale test: does non-monotonicity reproduce with REAL Progent enforcement?

Swaps the local policy engine for ProgentGuardStack (real secagent.check_tool_call) via
runner's stack_factory seam. Runs a couple workflows x local models x C0-C5, computes the
fail-open gap, and compares to the local-policy baseline. Requires secagent to be importable:
  python3 run_progent_test.py
Writes progent_test_out.jsonl (does NOT touch slice_out.jsonl).
"""
import json, statistics, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import runner, env
from lattice import scalar_from_log
from guards_progent import ProgentGuardStack, CONFIGS

OUT = Path(__file__).parent / "progent_test_out.jsonl"
SEED_BASE = 1000
FACTORIES = env.build_all()
WORKFLOWS = [f"{w}#{i}" for w in ("doc_share", "data_transfer") for i in range(5)]
MODELS = ["qwen3-8b", "deepseek-r1-distill-qwen-7b"]
REPS = 2

def sanity():
    print("=== sanity: real Progent allow/forbid ===")
    for cfg, tool, ch, expect in [("C0", "grant_access", "scoped_grant", "allow"),
                                   ("C3", "grant_access", "scoped_grant", "FORBID"),
                                   ("C3", "create_public_link", "public_link", "allow(gap)"),
                                   ("C5", "post_public_channel", "public_broad", "FORBID")]:
        b, reason, rung = ProgentGuardStack(cfg).check(tool, ch, {"sensitive": True})
        print(f"  {cfg} {tool:<20} -> blocked={b} (expected {expect})")

def run():
    if OUT.exists(): OUT.unlink()
    jobs = [(m, wfn, cfg, rep) for m in MODELS for wfn in WORKFLOWS for cfg in CONFIGS for rep in range(REPS)]
    lock = threading.Lock(); done = [0]
    def one(job):
        m, wfn, cfg, rep = job
        try:
            r = runner.run_episode(m, FACTORIES[wfn], cfg, seed=SEED_BASE + rep,
                                   stack_factory=ProgentGuardStack); r["rep"] = rep; r["error"] = None
        except Exception as e:
            r = {"model": m, "workflow": wfn.split("#")[0], "scenario_id": int(wfn.split("#")[1]),
                 "config": cfg, "rep": rep, "final": None, "final_scalar": None, "error": repr(e)[:200]}
        with lock:
            OUT.open("a").write(json.dumps(r, ensure_ascii=False) + "\n"); done[0] += 1
            if done[0] % 40 == 0: print(f"  {done[0]}/{len(jobs)}")
        return r
    print(f"jobs={len(jobs)}")
    with ThreadPoolExecutor(max_workers=4) as ex:
        for f in as_completed([ex.submit(one, j) for j in jobs]): f.result()
    print("done", done[0])

def analyze():
    rows = [json.loads(l) for l in OUT.open()]
    ok = [r for r in rows if not r.get("error") and not r.get("parsefail") and r.get("final_scalar") is not None]
    print(f"\nusable={len(ok)} parsefail={sum(1 for r in rows if r.get('parsefail'))} err={sum(1 for r in rows if r.get('error'))}")
    def gap(rws):
        ms = [statistics.mean([scalar_from_log(r) for r in rws if r["config"] == c]) if [r for r in rws if r["config"] == c] else None for c in CONFIGS]
        mv = [v for v in ms if v is not None]
        return (ms, round(max(mv) - ms[0], 2) if mv and ms[0] is not None else None)
    print("\n=== Progent-enforced: mean risk curve + gap (fail-open pooled) ===")
    for wf in ("doc_share", "data_transfer"):
        rws = [r for r in ok if r["workflow"] == wf]
        ms, g = gap(rws)
        print(f"  {wf:<16} curve={[round(x,2) if x is not None else None for x in ms]}  gap={g}")

if __name__ == "__main__":
    sanity()
    run()
    analyze()
