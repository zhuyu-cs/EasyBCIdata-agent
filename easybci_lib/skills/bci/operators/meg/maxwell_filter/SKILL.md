---
name: maxwell_filter
description: "Maxwell filtering (SSS / tSSS)"
layer: L3
group: meg
metadata:
  tags: [operator, meg, maxwell_filter]
  modalities: [meg]
  step_string: "maxwell_filter"
  analysis_goal_allowed: [classification, source_localization, feature_extraction, clinical_screening, exploratory, generic, connectivity, phase_amplitude_coupling]
  analysis_goal_forbidden: [online_inference]
---
# Maxwell filtering (SSS / tSSS)

## Function

Signal-space separation for MEG: project onto the internal multipole basis, optionally with temporal extension, cross-talk correction, fine calibration, movement compensation and alignment to a destination head position.

## Parameter Format & Defaults

`maxwell_filter:{st}` — e.g. `maxwell_filter`

| Parameter | Default | Description |
|---|---|---|
| `st` | 0 | tSSS buffer (s); 0 = plain SSS. |
| `calibration` | - | Fine-calibration file (relative to the recording). |
| `cross_talk` | - | Cross-talk file (relative to the recording). |
| `origin` | auto | Expansion origin. |

Only FIF MEG with digitisation; otherwise not applied. The SSS dimension caps the data rank.

Positional values fill the parameters in table order; any parameter may also be given as `key=value`. Unknown keys are ignored with a warning in `pipeline_warnings`. The decision lands in `meta["maxwell_filter"]` and the QC report ("Pipeline notes"); when a precondition is missing the step leaves the data unchanged and reports `status: not_applied` with a `fix_hint`.

## When to Use

Refer to the reference pipelines that use this operator — it fills a gap that no existing registry operator covers.

## Ordering

- Apply AFTER: `detect_bads`, `mark_bads`
- Apply BEFORE: `bandpass`, `ica`, `epoch`

## Relationship to Existing Operators

**Nearest:** `spatial/ssp_eog`

SSS is the standard first step of every Elekta/MEGIN pipeline and the registry has no MEG hardware-denoising operator at all. The SSP operators project out one physiological artefact each from a measured reference channel; they share neither the multipole basis, the movement compensation, nor the bad-channel reconstruction that SSS provides.

## Reference Code

```python
def maxwell_filter(d, **kwargs): return _mne_raw_op(d,"maxwell_filter",**kwargs)
```
