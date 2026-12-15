---
name: reref_channels
description: "Reference to named channels"
layer: L3
group: reference
metadata:
  tags: [operator, reference, reref_channels]
  modalities: [eeg, seeg, ecog]
  step_string: "reref_channels"
  analysis_goal_allowed: [classification, source_localization, feature_extraction, clinical_screening, exploratory, generic, connectivity, phase_amplitude_coupling, online_inference]
  analysis_goal_forbidden: []
---
# Reference to named channels

## Function

Re-reference to one named electrode or to the average of an arbitrary named set (vertex, nose, a white-matter depth contact, external EXG pair), optionally restoring the old reference as a data channel.

## Parameter Format & Defaults

`reref_channels:{channels}` — e.g. `reref_channels:Cz`

| Parameter | Default | Description |
|---|---|---|
| `channels` | required | Reference channel name(s) (their mean is subtracted) or `average`. |

Missing reference channels -> not applied. Lowers the data rank by one.

Positional values fill the parameters in table order; any parameter may also be given as `key=value`. Unknown keys are ignored with a warning in `pipeline_warnings`. The decision lands in `meta["reref_channels"]` and the QC report ("Pipeline notes"); when a precondition is missing the step leaves the data unchanged and reports `status: not_applied` with a `fix_hint`.

## When to Use

Refer to the reference pipelines that use this operator — it fills a gap that no existing registry operator covers.

## Ordering

- Apply AFTER: `drop_bads`, `interpolate_bads`
- Apply BEFORE: `ica`, `epoch`

## Relationship to Existing Operators

**Nearest:** `reference/mastoid_reference`

The reference group covers only fixed schemes: car (all channels), laplacian_ref, rest_reference, bipolar_ref (adjacent contacts) and mastoid_reference, whose a1_ch/a2_ch substrings are documented as the A1/A2 mastoid pair for AASM staging. Referencing to Cz, to a nose electrode or to a white-matter depth contact has no home, and no operator can add the recording reference back as a channel.

## Reference Code

```python
def reref_channels(d, channels, mode="average_of", restore_channel=None, drop_reference=False, applies_to=None, **_):
    x = np.asarray(d["data"]); cn = _names(d, x.shape[0]); idx = [cn.index(c) for c in channels]; ref = x[idx[0]] if mode == "single" else x[idx].mean(axis=0); y = x - ref
    if restore_channel: y = np.concatenate([y, ref[None]], axis=0); cn.append(restore_channel)
    if drop_reference:
        keep = [i for i,n in enumerate(cn) if n not in channels]; y, cn = y[keep], [cn[i] for i in keep]
    return _out(d, y, "reref_channels", ch_names=cn, reference_channels=list(channels))
```
