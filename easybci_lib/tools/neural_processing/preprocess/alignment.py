"""Multi-stream alignment step configuration helper."""

from typing import Any, Dict, Optional


def build_alignment_step_config(
    inspect_result: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Build configuration for an ALIGN step to insert into the pipeline.

    Returns step config dict if multi-stream detected, None otherwise.
    Used by the orchestrator to insert Step 1.5 ALIGN.
    """
    data_type = inspect_result.get("data_type", "")
    if data_type != "multi-stream":
        return None

    streams_info = inspect_result.get("streams", [])
    if len(streams_info) < 2:
        return None

    # Select master by stream type priority
    master_name = ""
    type_priority = ["eeg", "seeg", "ecog", "meg", "neural", "emg", "eog"]
    for priority_type in type_priority:
        for stream in streams_info:
            stream_type = str(stream.get("type", stream.get("stream_type", ""))).lower()
            if priority_type in stream_type:
                master_name = stream.get("name", stream.get("stream_name", ""))
                break
        if master_name:
            break

    if not master_name and streams_info:
        # Fallback: pick stream with highest frequency
        streams_with_freq = [
            (s.get("frequency", s.get("nominal_srate", 0)), s.get("name", f"stream_{i}"))
            for i, s in enumerate(streams_info)
        ]
        streams_with_freq.sort(reverse=True)
        master_name = streams_with_freq[0][1]

    return {
        "step": "align",
        "master_stream": master_name,
        "method": "auto",
        "n_streams": len(streams_info),
        "streams": [
            {
                "name": s.get("name", s.get("stream_name", f"stream_{i}")),
                "type": s.get("type", s.get("stream_type", "unknown")),
                "frequency": s.get("frequency", s.get("nominal_srate", 0)),
            }
            for i, s in enumerate(streams_info)
        ],
        "reason": (
            f"Multi-stream data detected ({len(streams_info)} streams). "
            f"Auto-inserting alignment step with master='{master_name}'. "
            f"Streams will be synchronized to master timebase before preprocessing."
        ),
    }
