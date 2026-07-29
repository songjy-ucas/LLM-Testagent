"""Deterministic multi-GPU scheduling helpers for scenario-based NCU runs."""

from __future__ import annotations

from typing import Any


def assign_scenarios_by_batch(
    scenarios: list[dict[str, Any]],
    gpu_ids: list[int],
) -> list[tuple[int, list[dict[str, Any]]]]:
    """Assign complete BS groups round-robin, with one serial queue per GPU.

    Scenarios sharing a batch size stay on the same physical GPU.  Workers for
    different GPUs may run concurrently, while every worker processes its own
    queue serially so that two NCU processes never contend for one GPU.
    """

    if not gpu_ids:
        raise ValueError("至少需要一张 GPU")
    if len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError("GPU ID 不能重复")

    by_batch: dict[int, list[dict[str, Any]]] = {}
    for current in scenarios:
        batch_size = int(current["batch_size"])
        by_batch.setdefault(batch_size, []).append(current)

    queues: dict[int, list[dict[str, Any]]] = {gpu: [] for gpu in gpu_ids}
    for index, batch_size in enumerate(sorted(by_batch)):
        gpu = gpu_ids[index % len(gpu_ids)]
        queues[gpu].extend(by_batch[batch_size])
    return [(gpu, queues[gpu]) for gpu in gpu_ids if queues[gpu]]


def assignment_records(
    assignments: list[tuple[int, list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """Return a manifest-friendly view of the deterministic assignment."""

    records: list[dict[str, Any]] = []
    for gpu, scenarios in assignments:
        for current in scenarios:
            records.append({
                "gpu": gpu,
                "phase": str(current["phase"]),
                "batch_size": int(current["batch_size"]),
                "context_len": int(current["context_len"]),
                "prior_decode_tokens": int(current["prior_decode_tokens"]),
            })
    return records
