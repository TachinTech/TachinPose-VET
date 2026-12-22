"""Fixed-history targets without periodically exporting cold-start predictions."""

from collections import OrderedDict, deque
from dataclasses import fields, replace
import math


def rolling_windows(rows, *, length=8, max_gap_seconds=0.2):
    """Yield each real target once, with at most length-1 prior observations.

    Windows never cross a physical track, explicit reset or time gap. Missing
    observations remain missing; this routine does not repair detection boxes.
    """
    if not 1 <= length <= 8 or not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
        raise ValueError("Rolling inference requires length 1..8 and a positive time gap")
    history = deque(maxlen=length)
    previous_time = None
    previous_track = None
    for row in rows:
        time = float(row["time_seconds"])
        if not math.isfinite(time):
            raise ValueError("Nonfinite target timestamp")
        track = (row["session"], row["side"])
        if track == previous_track and previous_time is not None and time <= previous_time:
            raise ValueError("Track timestamps must be strictly increasing")
        if (
            track != previous_track
            or bool(row.get("reset_memory", False))
            or (previous_time is not None and time - previous_time > max_gap_seconds)
        ):
            history.clear()
        history.append(row)
        yield list(history)
        previous_time, previous_track = time, track


def rolling_predictions(rows, tracker, *, device, batch_size=8, amp=False, vision_only=False):
    """Yield each target row and its physical-camera prediction in time order."""
    import torch
    from .batching import collate_frames, collate_windows
    from .camera_frames import restore_source_prediction
    from .inference import inference_inputs

    if batch_size < 1:
        raise ValueError("Rolling batch size must be positive")
    model = tracker.model
    device_type = torch.device(device).type
    features = OrderedDict()

    def key(row):
        return row["session"], row["side"], row["stem"]

    @torch.inference_mode()
    def predict_batch(windows):
        unique = {key(row): row for window in windows for row in window}
        missing = [(k, row) for k, row in unique.items() if k not in features]
        for start in range(0, len(missing), batch_size):
            block = missing[start : start + batch_size]
            inputs = collate_frames([row for _, row in block], device)
            with torch.autocast(device_type, dtype=torch.bfloat16, enabled=amp):
                encoded = model.encode_visual(inputs)
            for (k, _), value in zip(block, encoded):
                features[k] = value
        frames = collate_windows(
            [
                [{**row, "visual_features": features[key(row)]} for row in window]
                for window in windows
            ],
            device,
        )
        with torch.autocast(device_type, dtype=torch.bfloat16, enabled=amp):
            # Bypass the whole conditioning path, including the temporal tactile encoder.
            if not vision_only:
                frames = model.prepare_window(frames)
            step_options = {"vision_only": True} if vision_only else {}
            state = None
            for i, frame in enumerate(frames):
                head, state = model.step(
                    frame, state, predict_2d=i == len(frames) - 1, **step_options
                )
        reference = {
            **frame,
            "K_fullimg": frame["K_views"][:, 0],
            "bbx_xys": frame["bbox_views"][:, 0],
        }
        with torch.autocast(device_type, enabled=False):
            prediction = tracker.predictor._decode_prediction(head, reference)
        prediction = restore_source_prediction(
            prediction, frame["R_source_crop"], tracker.predictor.geometry
        )
        if not torch.isfinite(prediction.joints_camera).all():
            raise FloatingPointError("Nonfinite rolling output")
        for k in unique:
            features.move_to_end(k)
        # Only the last seven frames can be reused by a later T8 batch.
        while len(features) > 7:
            features.popitem(last=False)
        return prediction

    def emit(windows):
        prediction = predict_batch(windows)
        for i, window in enumerate(windows):
            updates = {}
            for field in fields(prediction):
                value = getattr(prediction, field.name)
                if isinstance(value, torch.Tensor) and value.ndim and len(value) == len(windows):
                    updates[field.name] = value[i : i + 1]
                elif isinstance(value, dict):
                    updates[field.name] = {
                        k: v[i : i + 1] if isinstance(v, torch.Tensor) else v
                        for k, v in value.items()
                    }
            yield window[-1], replace(prediction, **updates)

    pending = []
    windows = rolling_windows(
        map(inference_inputs, rows), max_gap_seconds=model.config.max_gap_seconds
    )
    for window in windows:
        if pending and len(window) != len(pending[0]):
            yield from emit(pending)
            pending.clear()
        pending.append(window)
        if len(pending) == batch_size:
            yield from emit(pending)
            pending.clear()
    if pending:
        yield from emit(pending)
