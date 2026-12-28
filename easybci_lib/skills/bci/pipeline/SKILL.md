---
name: pipeline
description: "BCI data preprocessing workflow router — routes to new_pipeline or reference_adaptive based on proven skill availability"
layer: L1
metadata:
  tags: [orchestrator, preprocessing, pipeline, bci, high-priority]
  modalities: [eeg, seeg, ecog, meg, spike, fnirs]
  analysis_goal_allowed: [classification, source_localization, feature_extraction, clinical_screening, exploratory, generic, connectivity, phase_amplitude_coupling, online_inference, sleep_staging]
  analysis_goal_forbidden: []
---

# BCI Data Preprocessing — Workflow Router

Triggers on ANY data preprocessing request. Routes to one of two workflows.

## Route Decision (execute IN THIS SKILL before loading any workflow)

You MUST complete steps 1–3 below BEFORE calling `skill_view` on any workflow. Do NOT load a workflow speculatively.

**Step 1 — LIGHT INSPECT:** `inspect_data(data_path=<path>)` — confirm the file is readable, get modality/channels/fs.

**Step 2 — DEEP INSPECT + WORK DIR:** `terminal(command='mkdir -p "<work_dir>"')` (its own command — do not chain with `&&`), then `deep_inspect(data_path=<path>, work_dir=<work_dir>)` — writes inspection_report + routing entry + `middle_process/dataset_survey.json`.

**Step 2.5 — UNDERSTAND THE DATASET (before any planning):** `inspect_data` / `deep_inspect` return `dataset_context` (docs, timing_hints, derived_files, other_files). If `next_action.next_tool == "read_file"`, read EVERY listed doc first (PDF: run its `extract_cmd`). Extract: the trial timeline (phases + start/end seconds relative to the event + which phases differ between classes), bad/open channels, units, reference, files not to use (`derived_files`). No docs → read `timing_hints`. Neither → the window will be a paradigm default; say so. A continuous recording without trial events (any modality — sleep, resting state, connectivity) has no epoch window. Carry the result into `plan_pipeline(dataset_understanding=..., epoch_window_basis=...)`.

**Step 2.6 — ALGORITHM (only when the user names a decoder or gives a model file):** call `define_decoder(work_dir=<work_dir>, name=<as the user said>, model_file=<path, deep models only>)` BEFORE any `plan_pipeline`. Classical decoders (CSP+LDA, FBCSP, Riemannian, xDAWN, Kalman …) need only the name. Deep models need the user's model file — read it for the input shape and pass `contract_fields` (source `model_file`); ask the user for what the code does not state (source `user`). Pass `validation_scenario` only with `validation_scenario_quote` (the user's own words); a scenario you pick yourself is recorded as yours and the plan asks the user. Follow `next_action` until it says `plan_pipeline`, and show the user the profile and the validation scenario. From then on the plan enforces the input contract (propose is rejected on `algorithm_contract` violations — apply their `substitutes`) and AI_ready is always produced. Algorithm runs always use the **new_pipeline** workflow: a reference project's steps are proposed through `plan_pipeline`, never run with `batch_process_adaptive`. Do NOT train or score the decoder yourself (no ad-hoc CSP/LDA/cross-validation in `execute_code`) and report no accuracy of your own — ad-hoc splits leak labels and ignore the validation scenario. The plan then also proposes a decoder-guided search (a section of the proposal, confirmed with it in the same reply — the user may decline it); after confirm follow `workflows/decoder_guided_search.md`.

**Step 3 — ROUTE:**

| Condition | Workflow |
|-----------|----------|
| User provides reference project path | **reference_adaptive** → `skill_view('pipeline/workflows/reference_adaptive')` |
| `plan_pipeline(inspection_report_path=...)` returns `proven_recommendation` (similarity ≥ 0.6) | **reference_adaptive** → `skill_view('pipeline/workflows/reference_adaptive')` |
| Algorithm run (`define_decoder` done): `proven_recommendation` has `reuse_contract: propose_via_new_pipeline` (only pipelines proven for the same decoder match) | **new_pipeline** — propose its steps with `plan_pipeline` |
| No proven match / `proven_reuse_rejected` / similarity < 0.6 | **new_pipeline** → `skill_view('pipeline/workflows/new_pipeline')` |

**Step 4 — LOAD WORKFLOW:** Only NOW call `skill_view` for the chosen workflow. Follow it step-by-step from its own Step 1 onward (skip steps you already did here — inspect/deep_inspect/work_dir are done). Do NOT mix steps across workflows.

## ABSOLUTE PROHIBITIONS (both workflows)

1. **Source data is READ-ONLY** — never write/modify/move/rename input files (`source_data_guard.py` enforces 4 layers). Reading the dataset's documentation is required, not forbidden.
2. **work_dir is sealed** — only tool-chain writes allowed inside `*_preprocess_work_dir/`. `skill_compliance_guard.py` default-deny.
3. **`middle_process/` lives at `<work_dir>/middle_process/`, NEVER under `<work_dir>/code/`** — Step 14 cleanup depends on this. After export it keeps only the run state (marker, routing, inspection, decoder profile, search ledger) so a delivered run can be revised in place.
4. **Identity from routing table, NEVER from `Path(raw).stem`** — `identity_resolver` runs once in `deep_inspect`; downstream MUST read `inputs_routing.json`.
5. **One canonical script per stage** — `pipeline.py`/`qc.py`/`vis.py`/`build_ai_ready.py`/`run.py` each written ONCE, loop internally. No per-session variants unless user EXPLICITLY asks.
6. **Output format: `preprocessed/` = NWB-only; `AI_ready/` = pkl-only** — other extensions auto-swept.
7. **Skill library is READ-ONLY** except `proven-pipelines/` category — no patching/writing to `bci/pipeline/`, `bci/operators/`, `bci/paradigms/`, etc.
8. **Deterministic seed 42** — all random operations pinned.
9. **Layout contract is highest-priority (equal to correctness)** — use `repair_layout`, never manual `mv`/`rm`/`mkdir`.
10. **Path safety** — always wrap `work_dir` and data paths in double quotes in terminal commands.
11. **`ai_ready` is intent-driven, NOT auto-inferred** — add to deliverables ONLY when user explicitly asks. Presence of events alone is NOT a request.
12. **Phase 2 NEVER re-does Phase 1** — no calling `inspect_data`/`deep_inspect`/`suggest_pipeline`/`plan_pipeline`/`propose_pipeline`/`mark_proposal_confirmed` after confirmation. Runtime enforcement: those Phase-1 tools reject the call when `middle_process/proposal.confirmed` exists — use `revise_proposal` for step tweaks — also after export: revise in the same work dir, then generate_code → … → export_repo (new_pipeline.md "Changes after delivery") — or `mark_proposal_confirmed(user_decision='abort')` to discard and restart.
13. **`pipeline.py` is standalone** — does NOT import easybci_lib (CODE_STANDARD.md Rule 15).

## Workflow Files

- `pipeline/workflows/new_pipeline.md` — 12-step from-scratch flow (goal → plan → propose → confirm → generate → execute → QC → export → crystallize)
- `pipeline/workflows/reference_adaptive.md` — proven skill execution (import_reference if needed → batch_process_adaptive)
- `pipeline/workflows/decoder_guided_search.md` — algorithm runs, after confirm: the preprocessing is chosen by the decoder's performance (settings confirmed with the plan → automatic ablation, combinations, one test read, adoption)
