---
name: detect_bads
description: "Automatic bad-channel detection"
layer: L3
group: channel
metadata:
  tags: [operator, channels, detect_bads]
  modalities: [eeg, seeg, ecog, meg]
  step_string: "detect_bads"
  analysis_goal_allowed: [classification, source_localization, feature_extraction, clinical_screening, exploratory, generic, connectivity, phase_amplitude_coupling, online_inference]
  analysis_goal_forbidden: []
---
# Automatic bad-channel detection

## Function

Score every channel against one or more statistical criteria (flatness, extreme amplitude, low neighbour correlation, RANSAC predictability, high-frequency noise, kurtosis, non-1/f PSD shape, robust ESD outlier, MEG noisy/flat) and write the resulting list to bad-channel metadata.

## Parameter Format & Defaults

`detect_bads:auto` — e.g. `detect_bads:auto`

| Parameter | Default | Description |
|---|---|---|
| `k` | 10 | Channel std outside [1/k, k] x the median of its channel type is bad; NaN-heavy or flat channels always are. |

Marks only: channels join `meta["bad_channels"]`; follow with `interpolate_bads` (repair) or `drop_bads` (remove).

Positional values fill the parameters in table order; any parameter may also be given as `key=value`. Unknown keys are ignored with a warning in `pipeline_warnings`. The decision lands in `meta["detect_bads"]` and the QC report ("Pipeline notes"); when a precondition is missing the step leaves the data unchanged and reports `status: not_applied` with a `fix_hint`.

## When to Use

Refer to the reference pipelines that use this operator — it fills a gap that no existing registry operator covers.

## Ordering

- Apply BEFORE: `drop_bads`, `interpolate_bads`, `ica`, `car`

## Relationship to Existing Operators

**Nearest:** `channel/drop_bads`

drop_bads and interpolate_bads both consume data_dict['meta']['bad_channels'], but no operator in the registry ever populates it — the detection half of the contract is missing, so those two operators are unreachable in an automated pipeline.

## Reference Code

```python
def detect_bads(d, criteria=None, thresholds=None, action="merge", **_):
    x = np.asarray(d["data"]); names = _names(d, x.shape[0]); criteria = criteria or ["flat", "amplitude"] ; thresholds = thresholds or {}; bad = set(d.get("meta", {}).get("bad_channels", []))
    for i, ch in enumerate(names):
        z = x[i];
        if "flat" in criteria and np.std(z) <= thresholds.get("flat", 1e-12): bad.add(ch)
        if "amplitude" in criteria and np.max(np.abs(z)) > thresholds.get("amplitude", np.inf): bad.add(ch)
        if "kurtosis" in criteria:
            from scipy.stats import kurtosis
            if abs(kurtosis(z, fisher=False)) > thresholds.get("kurtosis", 10): bad.add(ch)
    if action == "set": bad = set(names) & bad
    return _out(d, step="detect_bads", bad_channels=sorted(bad), bad_channel_scores={})
```
