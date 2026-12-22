"""Collate causal windows while preserving per-row missing-modality masks."""

import torch


def collate_frames(rows, device="cpu"):
    result = {}
    for name in set.intersection(*(set(row) for row in rows)) - {"sensors"}:
        values = [row[name] for row in rows]
        result[name] = (
            torch.stack(values).to(device) if isinstance(values[0], torch.Tensor) else values
        )
    sensors = {}
    for modality in set.union(*(set(row.get("sensors", {})) for row in rows)):
        reference = next(
            row["sensors"][modality] for row in rows if modality in row.get("sensors", {})
        )
        count = max(
            row.get("sensors", {}).get(modality, reference)["values"].shape[0] for row in rows
        )
        fields = {}
        for name, template in reference.items():
            batch = template.new_zeros(len(rows), count, *template.shape[1:])
            for index, row in enumerate(rows):
                source = row.get("sensors", {}).get(modality)
                if source is not None and name in source:
                    batch[index, : len(source[name])] = source[name]
            fields[name] = batch.to(device)
        sensors[modality] = fields
    result["sensors"] = sensors
    return result


def collate_windows(windows, device="cpu"):
    if not windows or len({len(window) for window in windows}) != 1:
        raise ValueError("Batch requires nonempty windows with equal sequence lengths")
    return [
        collate_frames([window[i] for window in windows], device) for i in range(len(windows[0]))
    ]
