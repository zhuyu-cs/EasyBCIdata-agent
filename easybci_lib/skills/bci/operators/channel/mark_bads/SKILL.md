---
name: mark_bads
description: "Bad-channel marking (non-destructive)"
layer: L3
group: channel
metadata:
  tags: [operator, channels, mark_bads]
  modalities: [eeg, seeg, ecog, meg]
  step_string: "mark_bads"
  analysis_goal_allowed: [classification, source_localization, feature_extraction, clinical_screening, exploratory, generic, connectivity, phase_amplitude_coupling, online_inference]
  analysis_goal_forbidden: []
---
# Bad-channel marking (non-destructive)

## Function

Write an explicit, externally supplied channel list into bad-channel metadata — or merge several such lists — without removing or altering any data.

## Parameter Format & Defaults

`mark_bads:{ch1},{ch2}` — e.g. `mark_bads:Cz`

| Parameter | Default | Description |
|---|---|---|
| `channels` | required | Channel names (case-insensitive). |

Names not in the recording are reported as `unmatched`. Follow with `interpolate_bads` or `drop_bads`.

Positional values fill the parameters in table order; any parameter may also be given as `key=value`. Unknown keys are ignored with a warning in `pipeline_warnings`. The decision lands in `meta["mark_bads"]` and the QC report ("Pipeline notes"); when a precondition is missing the step leaves the data unchanged and reports `status: not_applied` with a `fix_hint`.

## When to Use

Refer to the reference pipelines that use this operator — it fills a gap that no existing registry operator covers.

## Ordering

- Apply BEFORE: `drop_bads`, `interpolate_bads`, `ica`, `car`

## Relationship to Existing Operators

**Nearest:** `channel/drop_bads`

drop_bads permanently removes channels and interpolate_bads overwrites them with a spline reconstruction; both destroy exactly what a marking step is supposed to preserve. References that only record known-bad sensors in the derivative keep the samples on disk.

## Reference Code

```python
def mark_bads(d, bads, action="mark", **_):
    old = set(d.get("meta", {}).get("bad_channels", [])); new = set(bads) if action == "mark" else old | set(bads)
    return _out(d, step="mark_bads", bad_channels=sorted(new), bad_channel_detection="manual/external")
```
