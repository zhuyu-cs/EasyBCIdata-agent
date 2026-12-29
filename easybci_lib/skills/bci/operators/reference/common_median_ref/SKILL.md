---
name: common_median_ref
description: "Common Median Reference (CMR) — outlier-robust spatial median re-referencing (global or per-shank)"
layer: L3
group: reference
metadata:
  tags: [operator, reference, cmr, common_median_ref, spike, neuropixels, seeg, ecog, robust]
  modalities: [spike, seeg, ecog, eeg]
  step_string: "common_median_ref"
  analysis_goal_allowed: [classification, feature_extraction, clinical_screening, exploratory, generic, connectivity, phase_amplitude_coupling, online_inference]
  analysis_goal_forbidden: [source_localization]
---
# Common Median Reference (CMR)

## Function

Subtracts the per-sample spatial median across channels (globally or per probe shank) to remove common-mode amplifier noise, motion transients, and shared reference fluctuations without letting large local spikes or noisy outlier contacts corrupt the reference signal (unlike Common Average Reference).

Input / Output: `(n_channels, n_times)` → `(n_channels, n_times)`. Never mutates input array; records structural rank reduction via `note_rank_reducer`.

## Parameter Format & Defaults

`common_median_ref[:mode]` — e.g. `common_median_ref`, `common_median_ref:global`, `common_median_ref:shank`, `common_median_ref:mode=shank`

| Parameter | Default | Description |
|---|---|---|
| `mode` | `global` | `global` (median across all data channels) \| `shank` (per-shank median using shared channel name prefix with >=3 contacts; falls back to `global` if <2 groups found). |

## When to Use / NOT to Use

- **Use** on high-density extracellular probes (Neuropixels, Utah arrays, flexible microelectrode arrays) prior to external spike sorting or MUA detection, and on invasive ECoG/sEEG arrays with large focal discharges.
- **Don't use** when fewer than 2 data channels exist, or for scalp EEG source localization (which requires average reference).
