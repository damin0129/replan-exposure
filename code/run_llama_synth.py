"""Run the synthetic matrix for llama-3.1-8b-instruct ONLY, into SEPARATE output files so the
frozen 6-model data (slice_out / progent_matrix_out / mono_progent_matrix_out) is never touched.
Merge for analysis afterwards. Usage: run_llama_synth.py <arm>  where arm in {progent, base, mono, all}.
Requires secagent to be importable for the progent/mono arms.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("SECAGENT_GENERATE", "false")
os.environ.setdefault("SECAGENT_UPDATE", "false")
os.environ.setdefault("ENABLE_SECAGENT", "false")
from pathlib import Path
import run_slice
from guards import GuardStack

MODEL = "llama-3.1-8b-instruct"
REPS = int(os.environ.get("LLAMA_REPS", "3"))
WFS = list(run_slice.FACTORIES.keys())

def go(outname, factory):
    run_slice.OUT = Path(__file__).parent / outname
    run_slice.STACKF = factory
    print(f"\n### {outname}  (model={MODEL}, reps={REPS}, factory={getattr(factory,'__name__',factory)})", flush=True)
    run_slice.run([MODEL], WFS, reps=REPS, stack_factory=factory)

arm = sys.argv[1] if len(sys.argv) > 1 else "progent"
if arm in ("progent", "all"):
    from guards_progent import ProgentGuardStack
    go("llama_progent_out.jsonl", ProgentGuardStack)
if arm in ("base", "all"):
    go("llama_slice_out.jsonl", None)
if arm in ("mono", "all"):
    from guards_progent import ProgentGuardStack
    from guards_monotone import MonotoneGuardStack
    go("llama_mono_progent_out.jsonl", lambda c, _b=ProgentGuardStack: MonotoneGuardStack(c, _b))
print("\nALL DONE", flush=True)
