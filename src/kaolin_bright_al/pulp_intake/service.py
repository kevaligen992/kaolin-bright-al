from __future__ import annotations

import math
from typing import Iterable, Sequence

from .contracts import CanisterMicroBatch, ExcitationWindowSpec, IntakeError, IntakeReceipt, PulpFeedRecord


class PulpIntakeService:
    """Ingests multi-canister pulp records, clips excitation windows, and builds canonical micro-batches."""

    def __init__(self, default_batch_size: int = 8) -> None:
        if default_batch_size <= 0:
            raise IntakeError("default_batch_size must be a positive integer")
        self._default_batch_size = default_batch_size

    def is_slot_active(self, record: PulpFeedRecord) -> bool:
        if record.is_padding or not record.feed_id.strip() or not record.canister_id.strip():
            return False
        return math.isfinite(record.sample_weight) and record.sample_weight > 0.0

    def ingest_and_slice(
        self,
        records: Iterable[PulpFeedRecord],
        window: ExcitationWindowSpec | None = None,
        batch_size: int | None = None,
        retain_padding_slots: bool = True,
    ) -> IntakeReceipt:
        effective_batch = self._default_batch_size if batch_size is None else batch_size
        if effective_batch <= 0:
            raise IntakeError("batch_size must be a positive integer")

        raw_list = list(records)
        window_clipped = dedup_dropped = padded_masked = accepted_active = 0
        seen_keys: set[tuple[str, str, int, str]] = set()
        active_items: list[PulpFeedRecord] = []
        padded_items: list[PulpFeedRecord] = []
        canister_counts: dict[str, int] = {}

        for rec in raw_list:
            if window is not None and not window.contains(rec.timestamp_ms):
                window_clipped += 1
                continue
            if self.is_slot_active(rec):
                key = rec.canonical_key()
                if key in seen_keys:
                    dedup_dropped += 1
                    continue
                seen_keys.add(key)
                accepted_active += 1
                canister_counts[rec.canister_id] = canister_counts.get(rec.canister_id, 0) + 1
                active_items.append(rec)
            else:
                padded_masked += 1
                if retain_padding_slots:
                    padded_items.append(rec)

        active_sorted = sorted(active_items, key=lambda item: item.canonical_key())
        padded_sorted = sorted(padded_items, key=lambda item: item.canonical_key())
        batches: list[CanisterMicroBatch] = []

        if active_sorted:
            for idx in range(0, len(active_sorted), effective_batch):
                chunk = active_sorted[idx : idx + effective_batch]
                mask = [True] * len(chunk)
                if idx + effective_batch >= len(active_sorted) and padded_sorted:
                    chunk = chunk + padded_sorted
                    mask.extend([False] * len(padded_sorted))
                canisters = tuple(sorted({item.canister_id for item, ok in zip(chunk, mask) if ok}))
                batches.append(CanisterMicroBatch(len(batches), tuple(chunk), tuple(mask), canisters))
        elif padded_sorted:
            batches.append(CanisterMicroBatch(0, tuple(padded_sorted), tuple(False for _ in padded_sorted), ()))

        return IntakeReceipt(
            total_received=len(raw_list),
            accepted_active=accepted_active,
            padded_masked=padded_masked,
            window_clipped=window_clipped,
            duplicate_feeds_dropped=dedup_dropped,
            batches=tuple(batches),
            canister_distribution=dict(sorted(canister_counts.items())),
        )

    def partition_adjacent_windows(
        self,
        records: Sequence[PulpFeedRecord],
        windows: Sequence[ExcitationWindowSpec],
        batch_size: int | None = None,
    ) -> list[tuple[ExcitationWindowSpec, IntakeReceipt]]:
        ordered = sorted(windows, key=lambda spec: (spec.window_start_ms, spec.window_end_ms))
        for prev, curr in zip(ordered, ordered[1:]):
            if curr.window_start_ms < prev.window_end_ms:
                raise IntakeError(f"Overlapping excitation windows: {prev.window_end_ms} > {curr.window_start_ms}")
        return [
            (spec, self.ingest_and_slice(records, window=spec, batch_size=batch_size, retain_padding_slots=False))
            for spec in ordered
        ]

    def shard_by_canister(
        self,
        records: Iterable[PulpFeedRecord],
        window: ExcitationWindowSpec | None = None,
    ) -> dict[str, tuple[PulpFeedRecord, ...]]:
        receipt = self.ingest_and_slice(records, window=window, batch_size=10_000, retain_padding_slots=False)
        grouped: dict[str, list[PulpFeedRecord]] = {}
        for batch in receipt.batches:
            for rec in batch.active_records():
                grouped.setdefault(rec.canister_id, []).append(rec)
        return {cid: tuple(sorted(items, key=lambda r: r.canonical_key())) for cid, items in sorted(grouped.items())}
