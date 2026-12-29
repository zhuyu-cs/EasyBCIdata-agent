---
name: psg
layer: L2
group: modality
metadata:
  analysis_goal_allowed:
  - sleep_staging
  - clinical_screening
  - feature_extraction
  - exploratory
  - generic
  analysis_goal_forbidden:
  - online_inference
  - source_localization
tags:
- psg
- polysomnography
- sleep
- staging
- eeg
- eog
- emg
- ecg
- respiratory
- spo2
- hypnogram
- aasm
modality: psg
---
# PSG — Polysomnography (Multi-Signal Sleep Recording)

## Signal Characteristics

| Property | Typical Value |
|----------|--------------|
| Signal types | EEG, EOG, chin/limb EMG, ECG, airflow/effort, SpO2, body position |
| Native sampling rates | 200–512 Hz (EEG/EOG/EMG/ECG), 10–50 Hz (respiratory), 1 Hz (SpO2) |
| Epoch duration | 30 s (AASM sleep staging standard) |
| Common resample target | 100 Hz (EEG/EOG/EMG) |
| Formats | EDF/EDF+, Compumedics `.SLP` directory bundles |

## Channel Routing & Preservation Rules

PSG combines heterogeneous physiological modalities in a single recording.
**EOG, EMG, ECG, and respiratory channels are primary analytical signals — NOT artifacts to remove.**

| Channel Type | Route Token | Recommended Bandpass | Line Noise | Notes |
|--------------|-------------|----------------------|------------|-------|
| EEG | `eeg` | `0.3–35 Hz` | 50/60 Hz | Preserves slow waves (0.5–2 Hz) and sleep spindles (11–16 Hz). Never high-pass above 0.5 Hz. |
| EOG | `eog` | `0.3–10 Hz` | Optional | Captures slow & rapid eye movements (N1 / REM). Never run ICA to strip EOG. |
| EMG | `emg` | `10–100 Hz` | 50/60 Hz | Isolates chin/limb muscle tone (REM atonia & arousals). |
| ECG | `ecg` | `0.5–40 Hz` | Optional | Heart rate / HRV & autonomic arousal context. |

## Recommended Executable Pipeline

Use the unified EasyBCI kernel with per-channel-type routed filtering and `markers_only` cleanup so EOG / EMG / ECG channels are preserved:

```yaml
pipeline:
  - drop_nondata_channels:markers_only   # Strip trigger/status only; keep EOG/EMG/ECG/Resp
  - drop_bads:auto                       # Remove flat / railed channels per channel type
  - notch:auto                           # 50/60 Hz line noise removal
  - bandpass:0.3,35,eeg                  # EEG sleep passband (delta through beta/spindles)
  - bandpass:0.3,10,eog                  # EOG slow & rapid eye movement passband
  - bandpass:10,100,emg                  # Chin/limb EMG tone passband
  - resample:100                         # AASM standard common sampling rate
```

### Epoching & Deliverables
- Use `analysis_goal: sleep_staging` (or `clinical_screening` / `feature_extraction`) with **30 s epochs** (`segment_duration: 30, stride: 30` when hypnogram events are absent, or 30 s event-locked epochs when stage annotations are present).
- Always request `ai_ready` only when downstream staging/decoding models need epoched tensors; continuous NWB is always produced.

## Constraints & Execution Boundary

- **Preserve EOG / EMG / ECG**: never use `drop_nondata_channels:data_only` or ocular ICA on PSG; routed `bandpass:...,eog` / `bandpass:...,emg` plus `drop_nondata_channels:markers_only` keeps physiological channels intact.
- **No aggressive high-pass on EEG**: > 0.5 Hz attenuates N3 slow-wave delta activity.
- **Doc-only clinical event operators**: `respiratory_events`, `plm_detect`, `epoch_qc_sleep`, and `sleep_stager` are reference/downstream specifications (non-runnable in `pipeline.py`); execute them as downstream analysis on the preprocessed NWB output.
