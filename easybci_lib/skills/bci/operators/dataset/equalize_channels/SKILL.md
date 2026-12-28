---
name: equalize_channels
description: "Channel-set equalisation"
layer: L3
group: dataset
metadata:
  tags: [operator, dataset, equalize_channels]
  modalities: [eeg, seeg, ecog, meg]
  step_string: "equalize_channels"
  analysis_goal_allowed: [classification, source_localization, feature_extraction, clinical_screening, exploratory, generic, connectivity]
  analysis_goal_forbidden: []
---
# Channel-set equalisation

## Function

Select and order every file's channels to the dataset channel set decided by
`scan_dataset_quality`, so all AI_ready outputs share one channel list. You do not
write this step yourself: when the confirmed plan carries `dataset_quality.final_channels`
it is appended automatically as the last continuous-signal step.

## Parameter Format

`equalize_channels:<ch1>,<ch2>,...` — the final channel set, in output order.

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| channel list | names | required | final channel set from `dataset_quality.final_channels` |

## Behaviour

- Channels not in the list are dropped; the list order becomes the output order.
- A listed channel missing from a file is an **error** (never a zero row): the file
  dropped a channel the dataset keeps. Plan `interpolate_bads` (positions needed) or
  re-run `scan_dataset_quality` so the channel leaves the set.
- Invasive recordings (ECoG / sEEG / spike) have no shared set; the step is not added.

## Ordering

- Apply AFTER: `drop_bads`, `interpolate_bads`, `drop_nondata_channels`
- Apply BEFORE: trial-stage steps (`reject_epochs`, `baseline_correct`)

## Relationship to Existing Operators

**Nearest:** `channel/pick_channels` — a fixed list chosen by hand; `equalize_channels`
takes the dataset-level set and fails loudly when a file cannot provide it.
