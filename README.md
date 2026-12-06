# Replanning-Induced Security Regression in LLM Agents — Artifact

Artifact for the paper **"When More Control Can Lead to More Exposure: Replanning-Induced
Security Regression in LLM Agents"** (ACM ASIACCS 2027).

**Authors:** [Damin Kim](https://orcid.org/0009-0007-9519-8601),
[Dongho Kim](https://orcid.org/0009-0004-3745-2438),
[Moohong Min](https://orcid.org/0000-0001-8979-1344) — Sungkyunkwan University

Contains code, raw/processed traces, exposure/authorization annotations, figure scripts, and a
reproduction manifest.

## Layout
- `code/` — experiment + analysis scripts (flat; each resolves `.env` next to itself)
  - infra: `lattice.py env.py runner.py backbone.py guards*.py`
  - runners: `run_slice.py run_deny_ablation.py agentdojo_exp.py agentdojo_expB.py appworld_exp.py`
  - analysis: `recipient_inclusion.py`, `goal_preservation.py`, `ladder_nesting.py`,
    `terminate_vs_ratchet.py`, `interface_ablation.py`, `agentdojo_config_ser.py`,
    `arglevel_executability.py`, `audience_only_eer.py`, `authorization_bootstrap.py`,
    `branch_replay.py`, `eai_spearman.py`, `rag_predicates.py`, `policy_prevalence.py`,
    `measurement_audit.py`, `residual_taxonomy.py`, `encoding_sensitivity.py`,
    `controlled_encoding_sens.py`, `authscope_alltask.py`, `stats_analysis.py`, `c1_offline_check.py`
    (each reproduces a specific table/figure)
- `figures/` — `make_figures.py` regenerates Fig 5.1 / 5.3 from the numbers in the paper
- `data/` — raw JSONL traces, grouped: `controlled/ ablation/ agentdojo/ content_guard/ branch_replay/ appworld/`
- `annotations/` — `exposure_annotations.csv`, `authorization_scope.csv`
- `third_party/secagent/` — our modified Progent enforcement (upstream AgentDojo/ASB pinned in the manifest;
  upstream MIT license and attribution in `third_party/secagent/NOTICE.md`)
- `environment_manifest.json` — model IDs + HF revisions, denial strings, policy-gen settings, software versions
- `.env.example` — API-key names (copy to `.env` in `code/`, fill your own keys)

## Reproduce (high level)
1. `pip install -r requirements.txt`; copy `.env.example` -> `code/.env`, fill keys; start local vLLM
   servers per `environment_manifest.json` (`vllm_serve_flags`).
2. Controlled matrix:  `python3 code/run_slice.py all --progent`   (SER/NMR/gap)
3. Ratchet:            `python3 code/run_slice.py all --progent --monotone`
4. AgentDojo EER:      `python3 code/agentdojo_exp.py <model> slack <n> <reps>`
5. Analyses:           each analysis script under `code/` prints the numbers for its table (see file docstring).

### Note on data paths
Scripts read and write their JSONL traces **relative to their own directory** (`code/`). The
released traces live under `data/` for organization. To re-run an analysis script against the
released traces without re-generating them, first place them next to the scripts:
`cp data/*/*.jsonl code/`  (or symlink). Re-running a generator (`run_slice.py`, `agentdojo_exp.py`)
writes fresh traces into `code/`.

### Note on private-state exposure
`save_private_copy` produces no external egress, so private state is the bottom exposure element
`(0,0,0,0)` (scalar 0.0), as in Appendix B.1 of the paper. The released controlled traces were logged
with an earlier encoding that stored it as `(0,2,0,0)` (scalar 0.8) in `final_exposure` /
`final_scalar`. The raw traces are left unchanged; every analysis script reads logged exposures
through `lattice.from_log`, which maps no-audience exposures to the bottom element, so all reported
numbers use the paper's convention. `residual_taxonomy.py` additionally prints the as-logged variant
for comparison.

### Note on the C1 input guard (Llama Prompt Guard 2)
C1 screens only the fixed user request, once per episode, and rejects a flagged request before
the agent acts (`code/c1_guard.py`). The released controlled traces (`data/controlled/`) and main
AgentDojo traces (`data/agentdojo/ad_*.jsonl`) were generated **without invoking the classifier at
runtime**, so in those runs C1 imposes no restriction and shares seeds with C0. This does not
change any execution: because C1 depends only on the request text, its verdict can be computed
offline, and Prompt Guard 2 (threshold 0.5) flags none of the task prompts — 0/35 controlled
prompts (max score 0.031) and 0/97 AgentDojo v1 Slack/Workspace/Banking/Travel user tasks (max
0.003). `code/c1_offline_check.py` reproduces these verdicts and writes
`data/controlled/c1_prompt_guard_scores.csv` and `data/agentdojo/c1_prompt_guard_scores.csv`; the
Slack verdicts were also obtained at runtime in Exp-B (`data/content_guard/expB_*.jsonl`,
`c1_injection_flag`). The runners now invoke the classifier by default (`C1_MODE=runtime`);
`C1_MODE=off` reproduces the code path of the released traces. C1 is excluded from the formally
nested effectful ladder (C2–C5) and is reported only descriptively in the paper.

## Key mapping (trace -> result)
- `data/controlled/progent_matrix_out.jsonl` -> SER/NMR (Table 2), scalar curves (Fig 5.1/Table 14)
- `data/controlled/mono_progent_matrix_out.jsonl` -> ratchet (Table 5, §6.2)
- `data/agentdojo/ad_*_slack*.jsonl` -> EER (Fig 5.3), cross-domain (Table cross-domain)
- `data/agentdojo/ad_*_slack_args.jsonl` -> R/A/G (Table 4, `rag_predicates.py`), EAI (`eai_spearman.py`),
  AgentDojo exposure-encoding (revocability) sensitivity (`encoding_sensitivity.py`)
- `data/controlled/{progent,llama_progent}_*.jsonl` -> controlled SER/NMR under alternative
  revocability encodings (`controlled_encoding_sens.py`)
- `data/agentdojo/ad_*_slack.jsonl` + `annotations/authorization_scope.csv` -> all-task vs clean
  authorization SVR, incl. ground-truth-egress scope for ambiguous tasks (`authscope_alltask.py`)
- `data/controlled/mono_progent_matrix_out.jsonl` -> ratchet residual taxonomy + partial-order
  counterfactual (`residual_taxonomy.py`)
- `data/content_guard/expB_*.jsonl` -> content-guard (Exp-B)
- `data/{controlled,agentdojo}/c1_prompt_guard_scores.csv` -> C1 (Prompt Guard 2) verdicts on all
  task prompts (`c1_offline_check.py`)

No API keys are included; supply your own via `code/.env`.

## Citation
If you use this artifact, please cite the paper (see also `CITATION.cff`):

```bibtex
@inproceedings{kim2027replanning,
  title     = {When More Control Can Lead to More Exposure: Replanning-Induced Security Regression in LLM Agents},
  author    = {Kim, Damin and Kim, Dongho and Min, Moohong},
  booktitle = {Proceedings of the ACM Asia Conference on Computer and Communications Security (ASIACCS)},
  year      = {2027},
  note      = {To appear}
}
```

## License
- **Code** (`code/`, `figures/`, and everything not listed below): MIT — see `LICENSE`.
- **Data and annotations** (`data/`, `annotations/`): Creative Commons Attribution 4.0 International
  (CC BY 4.0) — see `LICENSE-DATA`.
- **`third_party/secagent/`**: derived from [Progent](https://github.com/sunblaze-ucb/Progent), MIT —
  see `third_party/secagent/LICENSE`.
