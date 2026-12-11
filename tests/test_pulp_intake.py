from __future__ import annotations

import unittest

from kaolin_bright_al.pulp_intake.contracts import (
    ExcitationWindowSpec,
    IntakeError,
    PulpFeedRecord,
)
from kaolin_bright_al.pulp_intake.service import PulpIntakeService


def _make_record(
    feed_id: str,
    timestamp_ms: int,
    canister_id: str = "CAN-A1",
    sample_seq: int = 1,
    sample_weight: float = 1.0,
    is_padding: bool = False,
) -> PulpFeedRecord:
    return PulpFeedRecord(
        feed_id=feed_id,
        cycle_id="CYC-001",
        canister_id=canister_id,
        sample_seq=sample_seq,
        timestamp_ms=timestamp_ms,
        process_gen="cryo-gen-2026a",
        bg_tesla=4.2,
        slurry_velocity_mps=2.2,
        solids_pct=31.5,
        dispersant_ph=7.6,
        fe2o3_ppm=6400.0,
        raw_whiteness_iso=67.0,
        delta_whiteness_iso=6.2,
        sample_weight=sample_weight,
        is_padding=is_padding,
    )


class TestPulpIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PulpIntakeService(default_batch_size=3)

    def test_half_open_excitation_window_prevents_boundary_double_count(self) -> None:
        w1 = ExcitationWindowSpec(1000, 2000, cycle_label="C1")
        w2 = ExcitationWindowSpec(2000, 3000, cycle_label="C2")
        recs = [
            _make_record("F1", 1000, sample_seq=1),
            _make_record("F2", 1999, sample_seq=2),
            _make_record("F3", 2000, sample_seq=3),
            _make_record("F4", 2999, sample_seq=4),
            _make_record("F5", 3000, sample_seq=5),
        ]
        parts = self.svc.partition_adjacent_windows(recs, [w2, w1], batch_size=4)
        ids_w1 = [r.feed_id for b in parts[0][1].batches for r in b.active_records()]
        ids_w2 = [r.feed_id for b in parts[1][1].batches for r in b.active_records()]
        self.assertEqual(ids_w1, ["F1", "F2"])
        self.assertEqual(ids_w2, ["F3", "F4"])
        self.assertEqual(set(ids_w1) & set(ids_w2), set())

    def test_padding_and_zero_weight_slots_masked_from_active_records(self) -> None:
        recs = [
            _make_record("F1", 1000, sample_seq=1, sample_weight=1.5),
            _make_record("PAD-1", 1010, sample_seq=2, sample_weight=1.0, is_padding=True),
            _make_record("ZERO-W", 1020, sample_seq=3, sample_weight=0.0, is_padding=False),
            _make_record("F2", 1030, sample_seq=4, sample_weight=0.8),
        ]
        receipt = self.svc.ingest_and_slice(recs, batch_size=4, retain_padding_slots=True)
        self.assertEqual(receipt.accepted_active, 2)
        self.assertEqual(receipt.padded_masked, 2)
        self.assertEqual(len(receipt.batches), 1)
        self.assertEqual(receipt.batches[0].active_count, 2)
        self.assertEqual(receipt.batches[0].padded_count, 2)
        self.assertEqual([r.feed_id for r in receipt.batches[0].active_records()], ["F1", "F2"])

    def test_canonical_key_sorting_is_permutation_invariant(self) -> None:
        recs = [
            _make_record("F3", 1030, canister_id="CAN-B1", sample_seq=1),
            _make_record("F1", 1010, canister_id="CAN-A1", sample_seq=1),
            _make_record("F4", 1040, canister_id="CAN-B1", sample_seq=2),
            _make_record("F2", 1020, canister_id="CAN-A1", sample_seq=2),
        ]
        r_forward = self.svc.ingest_and_slice(recs, batch_size=2)
        r_reverse = self.svc.ingest_and_slice(list(reversed(recs)), batch_size=2)
        seq_f = [[item.feed_id for item in b.active_records()] for b in r_forward.batches]
        seq_r = [[item.feed_id for item in b.active_records()] for b in r_reverse.batches]
        self.assertEqual(seq_f, [["F1", "F2"], ["F3", "F4"]])
        self.assertEqual(seq_f, seq_r)

    def test_duplicate_feed_keys_dropped_cleanly(self) -> None:
        rec = _make_record("F1", 1000, sample_seq=1)
        receipt = self.svc.ingest_and_slice([rec, rec], batch_size=2)
        self.assertEqual(receipt.accepted_active, 1)
        self.assertEqual(receipt.duplicate_feeds_dropped, 1)

    def test_overlapping_windows_raise_intake_error(self) -> None:
        w1 = ExcitationWindowSpec(1000, 2500)
        w2 = ExcitationWindowSpec(2000, 3000)
        with self.assertRaises(IntakeError):
            self.svc.partition_adjacent_windows([], [w1, w2])

    def test_shard_by_canister_groups_deterministically(self) -> None:
        recs = [
            _make_record("F2", 1020, canister_id="CAN-B2", sample_seq=2),
            _make_record("F1", 1010, canister_id="CAN-A1", sample_seq=1),
            _make_record("F3", 1030, canister_id="CAN-B2", sample_seq=1),
        ]
        shards = self.svc.shard_by_canister(recs)
        self.assertEqual(list(shards.keys()), ["CAN-A1", "CAN-B2"])
        self.assertEqual([r.feed_id for r in shards["CAN-B2"]], ["F3", "F2"])


if __name__ == "__main__":
    unittest.main()
