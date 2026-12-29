---
name: unit_qc
description: "Post-sort extracellular unit quality control (ISI violation rate, presence ratio, amplitude cutoff)"
layer: L3
group: spike
metadata:
  tags: [operator, spike, unit_qc, isi, presence_ratio, amplitude_cutoff, neuropixels, post_sort]
  modalities: [spike]
  step_string: "unit_qc"
  analysis_goal_allowed: [classification, feature_extraction, exploratory, generic]
  analysis_goal_forbidden: [source_localization, online_inference]
---
# Post-Sort Unit Quality Control (`unit_qc`)

## Function

Computes community-standard post-sort quality metrics on sorted extracellular units (`spike_times`, plus optional `spike_amplitudes`) and either marks units (`action=mark`) or filters out noise units (`action=filter`). Results are stored in `meta["unit_qc"]` and written as custom columns on the NWB `Units` table (`isi_violation_rate`, `presence_ratio`, `amplitude_cutoff`, `qc_label`).

**Governance boundary**: `unit_qc` evaluates already-sorted units produced by an external spike sorter (e.g. Kilosort / SpikeInterface). It does **not** perform spike sorting; when `spike_times` is absent, the operator leaves the data unchanged with `status: not_applied` and an actionable `fix_hint`.

## Metrics Computed

| Metric | Definition | Default Threshold |
|---|---|---|
| `isi_violation_rate` | Fraction of inter-spike intervals shorter than `refractory_ms` | `<= 0.05` (at `1.5 ms`) |
| `presence_ratio` | Fraction of `n_bins` uniform time bins across the recording containing >= 1 spike | `>= 0.5` (`n_bins=100`) |
| `amplitude_cutoff` | Tail-symmetry estimate of missed spikes below detection threshold (skipped explicitly if `spike_amplitudes` absent) | `<= 0.1` |

## Parameter Format & Defaults

`unit_qc[:key=value,...]` — e.g. `unit_qc`, `unit_qc:max_isi_viol=0.02,min_presence=0.7,action=filter`

| Parameter | Default | Description |
|---|---|---|
| `refractory_ms` | `1.5` | Refractory period in milliseconds for ISI violation rate. |
| `max_isi_viol` | `0.05` | Maximum allowed ISI violation fraction in `(0, 1)`. |
| `min_presence` | `0.5` | Minimum required presence ratio in `[0, 1]`. |
| `n_bins` | `100` | Number of uniform time bins for presence ratio. |
| `max_amp_cutoff` | `0.1` | Maximum allowed amplitude cutoff fraction in `(0, 1)` (applied when `spike_amplitudes` present). |
| `action` | `mark` | `mark` (annotate all units in `meta["unit_qc"]`) \| `filter` (keep only `good` units in `spike_times`). |
