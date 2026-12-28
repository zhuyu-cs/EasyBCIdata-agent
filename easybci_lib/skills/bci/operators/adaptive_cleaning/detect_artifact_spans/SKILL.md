---
name: detect_artifact_spans
description: "Artefact-span annotation"
layer: L3
group: adaptive_cleaning
metadata:
  tags: [operator, artifact, detect_artifact_spans]
  modalities: [eeg, seeg, ecog, meg]
  step_string: "detect_artifact_spans"
  analysis_goal_allowed: [classification, source_localization, feature_extraction, clinical_screening, exploratory, generic, connectivity, phase_amplitude_coupling]
  analysis_goal_forbidden: [online_inference]
---
# Artefact-span annotation

## Function

Mark contaminated time spans without changing the data: blink events from an EOG channel, muscle bursts by high-frequency z-score, high-amplitude transients by robust amplitude statistics, EMG contamination from a monitor channel envelope.

## Parameter Format & Defaults

`detect_artifact_spans:{method},{band},{threshold}` — e.g. `detect_artifact_spans:amplitude_iqr`

| Parameter | Default | Description |
|---|---|---|
| `method` | amplitude_iqr | `amplitude_iqr` \| `muscle_zscore` \| `eog_events` \| `emg_envelope`. |
| `band` | per method | `lo~hi` Hz; muscle / EMG default `110~140` (capped at 0.45 x fs), blinks `1~10`. |
| `threshold` | per method | IQR multiple (6) / muscle score (4, MNE `annotate_muscle_zscore`: per-channel z of the band envelope, summed / sqrt(n_ch), 4 Hz low-pass) / robust z of blinks (3). Marking more than 10 % of the recording raises a warning. |

Only marks: spans join `meta["bad_spans"]` (overlapping trials are rejected, spans go to NWB `invalid_times`). `eog_events` needs an EOG or frontal-pole channel; `emg_envelope` needs EMG-typed channels.

Positional values fill the parameters in table order; any parameter may also be given as `key=value`. Unknown keys are ignored with a warning in `pipeline_warnings`. The decision lands in `meta["detect_artifact_spans"]` and the QC report ("Pipeline notes"); when a precondition is missing the step leaves the data unchanged and reports `status: not_applied` with a `fix_hint`.

## When to Use

Refer to the reference pipelines that use this operator — it fills a gap that no existing registry operator covers.

## Ordering

- Apply AFTER: `bandpass`
- Apply BEFORE: `ica`, `reject_bad_segments`, `interpolate_artifact`

## Relationship to Existing Operators

**Nearest:** `adaptive_cleaning/asr`

asr reconstructs contaminated segments in a PCA subspace and autoreject drops epochs; neither produces annotations, and both alter the data. References that annotate first and only later decide whether to omit those spans from an ICA fit or from epoching need the detection to be a separate, non-destructive step.

## Reference Code

```python
def detect_artifact_spans(d, method="amplitude_iqr", band=None, threshold=6.0, window_s=0.5, step_s=0.1, duration_s=None, monitor_channels=None, dilate_s=0.0, **_):
    x=np.asarray(d["data"]); sf=_sfreq(d); cn=_names(d,x.shape[0]); cis=[cn.index(c) for c in monitor_channels] if monitor_channels else range(x.shape[0]); z=x[list(cis)].mean(axis=0); spans=[]; w=max(1,int(window_s*sf)); h=max(1,int(step_s*sf))
    if method in ("muscle_zscore","emg_envelope"):
        from scipy.signal import butter,sosfiltfilt
        lo,hi=band or (110,140); sos=butter(4,[lo/(sf/2),hi/(sf/2)],btype="band",output="sos"); z=np.abs(sosfiltfilt(sos,z))
    med=np.median(z); scale=np.median(np.abs(z-med))+1e-12
    for a in range(0,len(z)-w+1,h):
        score=np.max(np.abs(z[a:a+w]-med))/scale
        if score > threshold: spans.append((max(0,a/sf-dilate_s), min(len(z)/sf,(a+w)/sf+dilate_s)))
    return _out(d, step="detect_artifact_spans", artifact_spans=spans, annotations=[{"onset":a,"duration":b-a,"description":"BAD_artifact"} for a,b in spans])
```
