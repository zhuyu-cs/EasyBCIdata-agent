---
name: pipeline/workflows/decoder_guided_search
description: "Choose the preprocessing by how well the user's frozen decoder performs — settings confirmed with the plan, then the search trains every candidate on the earlier trials, scores it on the latest ones and adopts the best by itself"
layer: L1
metadata:
  tags: [workflow, decoder, search, ablation, algorithm]
---

# Workflow — decoder-guided search

Use when the user wants the preprocessing chosen by how well their decoder
performs ("which preprocessing is best for my EEGNet / CSP+LDA?").

Requires: `define_decoder` before planning; deep decoders need the user's
model, train and eval scripts.

Validation scenarios (the plan shows them; the user confirms one). Every one
is a plain train / test split with the test last on the timeline, as new data
comes — no validation set, no folds:
`pooled` (default) — one model on all subjects and sessions, trained on the
earliest 70% of every session's trials and tested on the latest 30% of every
session; `within_session` — the same 7:3 split, one model per session;
`cross_session` trains on each subject's earlier sessions and tests on its last;
`cross_subject` tests on the last 30% of the subjects. Pass the user's words as
`validation_scenario_quote`.

1. **Confirm once.** The plan returns `decoder_search_defaults` and a
   "Decoder-guided search" section before the steps: the part of the plan it
   will change (each step left out, swapped for another method of the same job,
   or one of its parameters moved to a neighbouring value; a class of step the
   plan lacks; the epoch window), the parts it leaves alone with the reason, the
   sessions it runs on and the budget. Show it with the proposal. The user's
   single reply confirms both; pass what they changed as
   `mark_proposal_confirmed(..., decoder_search={mode?, budget?, dimensions?,
   sessions_per_subject?})`, or `decoder_search={enabled: false}` if they do not
   want a search. `dimensions` restricts the search: a full name, a step
   (`car@6`), an operator (`bandpass`) or a class (`reference` / `ocular` /
   `line_noise` / `window`). Do not ask about mode or budget separately. When the section says there is no
   search (and why), there is nothing to ask — except a deep decoder without
   train and eval scripts: ask the user for them in the same message, then
   `define_decoder` with `train_script` / `eval_script` and plan again.
2. **Run.** `optimize_pipeline_for_decoder(work_dir)`; while it returns
   `in_progress`, call it again and give the user one progress line. It runs
   the ablation, combines the changes that helped, rechecks the best and adopts
   the winner itself. Every candidate trains on the training trials and is
   scored on the test trials; the highest test score wins when it is above the
   baseline's (a tie keeps the baseline). It runs on at most
   `decoder_search.sessions_per_subject` sessions of each subject (default 2:
   the first and the last) — say so when `search_summary.data.subset` is set:
   the scores cover only those sessions. `sessions_per_subject=0` uses all of
   them.
   - Classical decoders not in the catalog: the first call fails with
     `no_recipe` — build a recipe from the listed blocks, show it, pass `recipe=[...]`.
   - Deep scripts that fail the interface check (`deep_interface_mismatch`):
     write `middle_process/search/adapter.py` that only converts arguments and
     data formats, show it to the user, pass `adapter=<path>`.
   - `trial_labels_required`: read the dataset documentation, then
     `revise_proposal(..., trial_labels={...})`; ask the user if it does not say.
   - Only when the user asks to steer the search step by step: `manual=true`
     (estimate → `confirm=true` → `evaluate_candidates` → `finalize_search`).
3. **Report.** When `finalized`, show the report: first the **delivered
   pipeline's** test score (`delivered`, in the report's metric (accuracy),
   with mean ± std over seeds in full mode, next to balanced accuracy, the
   majority-class accuracy and chance), then the baseline's test score and the
   gain, the split (training / test trials), the best candidate (say it is not
   delivered when the plan was kept) and the red-line audit. With `no_signal`
   in `warnings` say the decoder found no signal on this data, so the search
   could not tell the options apart — never "the preprocessing does not matter"
   or "the pipeline is insensitive". Each row's `label` says the change in words
   (`bandpass step 3 hi: 30 → 60`, `car@6 → laplacian_ref`, `remove notch`);
   `dimension` is the key `evaluate_candidates` and `finalize_search` take. When
   the winner was adopted, say it is the best of `n_candidates` on the test
   trials. Ablation rows with `screened_low` only had
   the cheap run and were not promoted — that is no evidence the change is not
   better, so never cite them as support for the baseline's choice. Candidates
   in `ineligible` (`collapsed` / `at_chance`) cannot win whatever their score;
   name them with the `candidates_without_signal` warning. Do not ask whether to adopt — it is done.
   Continue with `generate_code` and the normal delivery.
4. **Deliver.** `export_repo` runs `code/decoder_validation/validate.py` once
   and returns `decoder_reproduced` and `search_comparison`; the final answer
   must show the before → after table (test score, metric, mean ± std over
   seeds, balanced accuracy, changed steps, mode / seeds) — even when the search kept the plan —
   and say that `python code/decoder_validation/validate.py` reproduces the
   delivered score in one command (it runs the preprocessing first when the
   outputs are missing). When `decoder_reproduced.ok` is false, say so with its
   reason; do not present the score as final. The README gets the same table.

The delivered code has two parts: `code/preprocessing/` (data preparation) and
`code/decoder_validation/` (re-scores the result; `validate.py`). The proven
skill is saved by the system after `export_repo` (see `proven_skill` in its
result) — do not write one with `skill_manage`. It is not saved when the
decoder found no signal (`reason: decoder_no_signal`) or the score did not
reproduce (`decoder_score_not_reproduced`).

Never train, fit or score a decoder yourself (`execute_code`, ad-hoc CSP /
LDA / cross-validation); never report scores other than those in the search
report; never write scores into the README or proven skills yourself.
