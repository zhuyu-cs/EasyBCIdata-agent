---
name: pipeline/workflows/new_pipeline
description: "Build a new preprocessing pipeline from scratch — 10-step flow from goal inference to crystallization (router handles inspect)"
layer: L1
metadata:
  tags: [workflow, new-pipeline, preprocessing]
---

# New Pipeline Workflow

Use when **no proven-pipeline skill exists** for this data. After success (Step 9), crystallizes a proven skill → subsequent similar data auto-routes to `reference_adaptive`.

---

## Autonomy Contract

- **Steps 1–3: MUST NOT ask clarifying questions.** Call tools, infer goal, propose pipeline yourself.
- **Step 4: the ONLY human gate.** Present proposal, wait for user's decision.
- **Steps 5–10: fully automated.** No further user questions. Except: `recovery_exhausted=true` → return to Step 3.

### Narrow exception (router inspect only)
The router may ask ONE question ONLY when ALL hold:
1. INSPECT failed or returned "unknown" for an unrecoverable field
2. The missing field changes pipeline *structure* (not just a parameter)
3. You tried at least one fallback (custom loader, filename heuristic, domain-skill default)

---

## Phase 1: Planning & Proposal (Steps 1–4)

> **Note:** The router (SKILL.md) already completed: work_dir creation, `inspect_data`, `deep_inspect`, and `plan_pipeline` routing check. Start from Step 1 using the data you already have.

### Step 1 — INFER ANALYSIS GOAL + LOAD PARADIGM

- User stated downstream purpose → pick matching enum from `analysis_goals.REGISTRY`
- No purpose stated → `generic`
- Quote triggering phrase in `plan/reasoning.md`
- `scenario`: `research`(default) | `clinical` | `deployment` — infer from user's words
- `deliverables`: `["preprocessed"]` default. Add `ai_ready` ONLY when user explicitly asks — or when `define_decoder` recorded an algorithm (then AI_ready is added automatically).

**Load paradigm skill:** Once you know the paradigm, call `skill_view(name='<paradigm>')` (e.g. `sleep_staging`, `motor_imagery`). This gives domain context for parameter reasoning. If no specific paradigm applies, skip.

Pin critical values: `PINNED: modality=<X>, fs=<Y>Hz, n_channels=<N>, line_noise=<Z>Hz`

### Step 2 — VERIFY ROUTING TABLE (multi-input only)

If multiple inputs, verify `inputs_routing.json`:
```
terminal(command='cat "<work_dir>/middle_process/inputs_routing.json"')
```
Confirm every input has non-empty `(subject_id, session_id)`. If `identity_source="fallback"` AND `identity_confidence<0.5`, surface at Step 4.

### Step 3 — PROPOSE

Call `plan_pipeline(mode=suggest, ...)` first if not already done by the router. Then **immediately** call `propose_pipeline` — do NOT call `skill_view` on individual operators between suggest and propose.

`suggest_pipeline` returns `recommended_steps` with concrete operators and parameters derived from web evidence + inspection data + domain defaults + adaptive routing. Use them directly:

1. Map each recommended step to the evidence-driven `steps` form
2. Fill `param_evidence` from: inspection_report (measured values), paradigm skill (domain knowledge), web_evidence (research backing), or `empirical_default`
3. Call `propose_pipeline(data_path=..., analysis_goal=..., scenario=..., deliverables=..., steps=[...], rationale=[...], modality=..., paradigm=..., output_path=<work_dir>, inspection_report_path=<from router>, dataset_understanding=..., epoch_window=[tmin, tmax], epoch_window_basis={source, evidence})`

**Epoch window = a decision with a basis.** For event-locked classification the window covers the label-dependent phase(s) of `dataset_understanding.trial_timeline`; phases identical for all classes (fixation, cue, rest) stay out. `epoch_window_basis.source`: `dataset_doc` / `metadata` (cite file + key) / `paradigm_default` / `event_duration` / `user`. The return's `epoch_window_decision.warnings` (`no_data_basis`, `includes_label_independent_phase`) and `dataset_understanding_hint` / `unread_dataset_docs` MUST be shown to the user at Step 4; the `## Epoch window` section of `presentation_block` is part of what the user confirms. A continuous recording without trial events (any modality) gets `source: not_applicable` — omit `epoch_window`, no warning. To change the window after confirm use `revise_proposal(..., epoch_window=..., epoch_window_basis=...)`.

**`inspection_report_path` is REQUIRED.**

**Use the evidence-driven `steps` form (NEVER the legacy string form):**

```json
steps = [
  {
    "operator": "notch",
    "params": {"freq": 50},
    "param_evidence": {
      "freq": {"source": "inspection_report", "value": 50,
               "confidence": 0.95,
               "rationale": "PSD peak at 50 Hz, 12 dB above neighbours"}
    }
  },
  {
    "operator": "bandpass",
    "params": {"low": 1.0, "high": 40.0},
    "param_evidence": {
      "low":  {"source": "paradigm_skill", "value": 1.0, "confidence": 0.8, "rationale": "..."},
      "high": {"source": "paradigm_skill", "value": 40.0, "confidence": 0.8, "rationale": "..."}
    }
  }
]
```

**Do NOT call `skill_view` on individual L3 operators (bandpass, notch, resample, etc.) at planning time.** The suggest return + paradigm skill already contain all information needed. Operator skill docs are available during codegen (Step 5) if the code generator needs them.

**One exception — ocular artifacts.** When the suggest / propose return carries `ocular_artifact.must_present: true`, present the block to the user with the proposal: evidence, the recommended method (`ica:eog` / `regression_eog`) and its reason, and which proposed steps do not count as ocular removal (`clip`, `scale`, trial rejection). Either add the recommended step (after bandpass, before car) or record why ocular artifacts are left in. The block already carries the reasoning; load `skill_view(name='ocular_artifact')` only if you need the full decision table.

**Only operators in `runnable_operators` (suggest return) execute.** Many operators have a SKILL.md but no executor; `propose_pipeline` / `revise_proposal` reject them with `guard: non_runnable_steps` + per-step `substitutes`. Swap in a substitute, re-propose, and say in the rationale which step was replaced and why.

**One rationale per step, same order.** `rationale[i]` describes `steps[i]`; a step injected by the system (e.g. `drop_nondata_channels`) gets its own entry — check `rationale_warning` in the return.

**Rationale: 3+ complete sentences, 80+ words per step. MUST reference real numbers from inspection_report** — "Channel P7 variance 8× higher than median" beats "remove noisy channels".

**`propose_pipeline` does NOT write `plan/`.** It stages to `middle_process/proposal.staged.json`. `plan/` materializes only at Step 4 confirm. Iterative modify cycles (propose → user changes → propose again → confirm) never leave stale drafts.

**Memory footprint advisory.** If the `plan_pipeline` / `suggest_pipeline` / `propose_pipeline` return carries a `memory_footprint` field (peak native memory > 50% of budget), read its `recommendation` string. When it suggests `resample:<sfreq>`, include that step in your `propose_pipeline` steps list at the recommended target — this heads off the runtime `_gate_peak_mb` fallback that would silently decimate later. When it says "already at or below the goal's Nyquist floor", warn the user directly: this file cannot be processed on the current machine without excluding it or moving to a larger host. The advisory is transparent input, not a mandate — you may propose a different sfreq with reason stated in `rationale`.

**Algorithm runs (`define_decoder` was called):** the propose return carries `algorithm_contract`; `presentation_block` starts with the `## Algorithm` section (input contract, validation scenario, differences from the reference preprocessing). A rejected propose (`guard: algorithm_contract`) lists `violations` with `substitutes` — apply them and propose again. Explain each difference you keep from the reference preprocessing in that step's rationale.

### Step 4 — CONFIRM (the ONE human gate)

Present from `propose_pipeline` return value (`presentation_block` / `proposal` / `viz` / `web_evidence` / `reasoning_preview`). Do NOT read disk — `plan/` does not exist yet.

Required format:

> Based on inspection (modality=…, fs=…, n_bad=…, line_freq=…):
>
> 1. notch:50 — [rationale citing data evidence]
> 2. bandpass:1,40 — [rationale]
> ...
>
> **Scenario:** research · **Deliverables:** preprocessed (NWB)
>
> Confirm (y) / modify (m) / abort (n)?

Call: `mark_proposal_confirmed(work_dir=..., user_decision=..., proposal_summary=..., presented_steps=[...])`

**`presented_steps` REQUIRED on confirm** — must match staged proposal exactly.

When the plan returns `decoder_search_defaults`, its section is part of the proposal — the user's confirmation covers it (see `workflows/decoder_guided_search.md`).

---

## Phase 2: Execution (fully automated — no user gates)

**Phase 2 tool args are pass-through, not re-derivation.** Use exact values from the confirmed proposal. Do NOT recompose or rephrase rationale strings.

**Forbidden in Phase 2:** `inspect_data` / `deep_inspect` / `suggest_pipeline` / `plan_pipeline` / `propose_pipeline` / `mark_proposal_confirmed`.

**Autofix budget:** 3 attempts per stage (shared counter at `middle_process/autofix_state.json`). On 3rd failure → `recovery_exhausted=true` → STOP, return to Step 3.

### Step 5 — GENERATE CODE

`generate_code(work_dir=<work_dir>)`

The handler auto-loads `steps` from `plan/proposal.json`, reads `proposal.confirmed`, and locates `inspection_report.json` — you do NOT need to pass `steps`, `data_info`, or `inspection_report_path`. Only `work_dir` is required.

Writes: `code/[preprocessing/]pipeline.py + qc.py + vis.py + run.py + requirements.txt` (+ `build_ai_ready.py` iff `ai_ready ∈ deliverables`) — `code/preprocessing/` when a decoder-guided search was confirmed (then also `code/decoder_validation/`).

On `success=true`: proceed IMMEDIATELY to Step 6. Do NOT `read_file` on generated scripts.

**Multi-input:** call ONCE per work_dir. Scripts loop over routing table internally. `run_routing_safety_check` rejects stem-based derivation patterns.

**Vis script selection:** non-invasive → 5 figures (PSD/variance/amplitude/timeseries + before/after); invasive (sEEG/ECoG/iEEG/DBS/spike/unit) → 4 single-state figures only.

### Step 6 — EXECUTE PIPELINE

`preprocess_neural(data_path=<any_input>, steps=[...], modality=..., analysis_goal=..., output_path=<work_dir>)`

Call ONCE. On failure: patch `code/[preprocessing/]pipeline.py` via `write_file`, re-invoke with SAME args. Hard cap: 3 attempts.

**Multi-input:** pass any one input as `data_path` (dispatcher uses routing table internally). Do NOT loop the tool call per input.

### Step 7 — BUILD AI_READY (conditional)

Only if `code/[preprocessing/]build_ai_ready.py` exists (from Step 5). `save_processed(...)`.

When absent or `ai_ready ∉ deliverables`: `{success: false, skipped: true}` — treat as clean skip.

### Step 8 — QC + VISUALIZATION

`quality_check(data_path=<raw>, modality=..., output_path=<work_dir>)`

Runs `qc.py` (→ `QC_out/`) then chains `vis.py` (→ `figures/`). Separate autofix counters.

On vis-only failure: repair `code/[preprocessing/]vis.py`, re-invoke `quality_check`.

**Multi-input:** call ONCE — scripts loop over routing table.

**Must present when returned:** `trial_rejection` (kept / rejected trials per
session + reasons; any `warnings`) and, for subjects with ≥ 2 sessions,
`session_consistency` (status, flagged session/channel). On `WARN` explain the
likely cause and let the user decide — never drop a session yourself.

### Step 9 — EXPORT MINI-REPO

1. `repair_layout(work_dir=<work_dir>, dry_run=false)` — if `unrepairable` non-empty, surface and STOP.
2. `export_repo(output_dir=<work_dir>, steps=..., data_info=..., pipeline_record=..., input_path=..., modality=..., paradigm=..., reasoning=..., step_states=...)`

**`reasoning` and `step_states` are MANDATORY** — pass through verbatim from earlier steps. Without them, `reasoning.md` falls back to boilerplate.

### Step 10 — CRYSTALLIZE (automatic)

`export_repo` saves the run as a proven-pipeline skill and reports it as
`proven_skill` (`crystallized`, `name`, or the `reason` it was skipped:
non-eligible goal, QC grade, missing rationale or data profile, already
exists). Tell the user the outcome in one line. Do not call
`skill_manage(action="create", category="proven-pipelines")` yourself.

---

## Cleanup

Automatic. `export_repo` removes `middle_process/` on clean completion. Preserve with `EASYBCI_KEEP_MIDDLE_PROCESS=1`.

---

## Error Recovery

| Failure | Recovery |
|---------|----------|
| `degraded=true` (from router) | Proceed — still valid |
| Phase 2 stage failed (under cap) | Patch code + re-invoke same tool with SAME args |
| `recovery_exhausted=true` | STOP. Return to Step 3. Present failure + traceback to user. |
| QC FAIL (not exhausted) | Report grade + figures; if user retries → Step 3 |

## Multi-Input Routing Table Contract

When multiple inputs exist, **`<work_dir>/middle_process/inputs_routing.json`** governs all routing:

1. **Identity from routing table, never file stem** — `identity_resolver` runs in `deep_inspect`; codegen safety check rejects stem-based patterns.
2. **One canonical script per stage** — loop internally over routing table. No per-session variants unless user explicitly asks.
3. **Output buckets: `sub-{subject_id}/ses-{session_id}/{stem_safe}_*`** — spaces in filenames = hard failure.
4. **Call each Phase 2 tool ONCE** (not per-input) — scripts iterate internally.

## Output Path Convention

Default: `{data_parent_parent}/{data_parent_name}_preprocess_work_dir/`.

User specifies location → pass as `output_base_dir` to `deep_inspect` in the router (only once; Phase 2 reuses work_dir on disk).
