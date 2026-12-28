---
name: minmax_scale
description: "Min-max feature normalisation"
layer: L3
group: channel
metadata:
  tags: [operator, channels, minmax_scale]
  modalities: [eeg, seeg, ecog, meg]
  step_string: "minmax_scale"
  analysis_goal_allowed: [classification, feature_extraction, online_inference]
  analysis_goal_forbidden: []
---
# Min-max feature normalisation

## Function

Rescale values to a fixed range (typically 0-1), with a selectable axis including across-channels-within-window.

## Parameter Format & Defaults

`minmax_scale:{lo},{hi}` — e.g. `minmax_scale:0,1`

| Parameter | Default | Description |
|---|---|---|
| `lo` | 0 | Lower bound. |
| `hi` | 1 | Upper bound. |

Per signal channel over the whole recording; constant channels are set to `lo`.

Positional values fill the parameters in table order; any parameter may also be given as `key=value`. Unknown keys are ignored with a warning in `pipeline_warnings`. The decision lands in `meta["minmax_scale"]` and the QC report ("Pipeline notes"); when a precondition is missing the step leaves the data unchanged and reports `status: not_applied` with a `fix_hint`.

## When to Use

Refer to the reference pipelines that use this operator — it fills a gap that no existing registry operator covers.

## Ordering

- Apply AFTER: `bandpass`, `epoch`, `baseline_correct`

## Relationship to Existing Operators

**Nearest:** `channel/scale`

scale offers only robust, standard and a numeric factor — no min-max — and its documentation states that scaling is applied per channel, fit across the time dimension, which is the opposite axis from normalising across electrodes inside one time window.

## Reference Code

```python
def minmax_scale(d, feature_range=(0, 1), axis="global", clip=False, method="minmax", **_):
    x = np.asarray(d["data"], dtype=float); lo, hi = feature_range
    ax = -1 if axis == "across_time" else (1 if axis == "across_channels_within_window" and x.ndim == 3 else None)
    mn = x.min(axis=ax, keepdims=True) if ax is not None else x.min(); mx = x.max(axis=ax, keepdims=True) if ax is not None else x.max()
    y = lo + (x - mn) * (hi - lo) / (mx - mn + 1e-12); y = np.clip(y, lo, hi) if clip else y
    return _out(d, y.astype(np.asarray(d["data"]).dtype, copy=False), "minmax_scale", scale_axis=axis)
```
