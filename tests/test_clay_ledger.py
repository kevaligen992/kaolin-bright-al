from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kaolin_bright_al.canister_fold.service import CanisterFoldService
from kaolin_bright_al.clay_ledger.contracts import LedgerConflictError
from kaolin_bright_al.clay_ledger.service import ClayLedgerService
from kaolin_bright_al.cryo_scale.contracts import ScaledPulpSample
from kaolin_bright_al.whiteness_acc.contracts import AccumulatorConfig
from kaolin_bright_al.whiteness_acc.service import WhitenessAccumulatorService


def _shard_fold(seed_offset: int, gen: str = "cryo-gen-2026a"):
    samples = []
    for i in range(1, 5):
        idx = seed_offset + i
        x = (0.15 * i - 0.3, -0.2 * i + 0.4, 0.1 * (i % 3))
        y = 5.0 + 1.4 * x[0] - 0.8 * x[1] + 0.5 * x[2]
        samples.append(
            ScaledPulpSample(
                feed_id=f"L-{idx:03d}",
                cycle_id="CYC-01",
                canister_id=f"CAN-{seed_offset}",
                sample_seq=idx,
                process_gen=gen,
                profile_version="scale-v2026.1",
                scaled_features=x,
                feature_mask=(True, True, True),
                raw_features={},
                raw_whiteness_iso=66.0,
                delta_whiteness_iso=y,
                base_weight=1.0 + 0.2 * i,
                quench_flag=False,
                is_active=True,
            )
        )
    return CanisterFoldService().fold_samples(samples, gen, dim=3).state


class TestClayLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.acc = WhitenessAccumulatorService("cryo-gen-2026a", config=AccumulatorConfig(dim=3, ridge_alpha=0.05))
        self.recompute = lambda st: self.acc.solve_ridge_from_fold(st, step_count=st.active_count)

    def test_wal_mode_enabled_on_file_backed_sqlite_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "ledger.sqlite3")
            with ClayLedgerService(db_path) as ledger:
                self.assertEqual(ledger.journal_mode(), "wal")
                row = ledger.register_process_version("cryo-gen-2026a", "scale-v2026.1")
                self.assertEqual(row.process_gen, "cryo-gen-2026a")

    def test_idempotent_batch_replay_prevents_double_counting(self) -> None:
        with ClayLedgerService(":memory:") as ledger:
            fold_a = _shard_fold(10)
            p_hash = ClayLedgerService.compute_payload_hash({"batch": "A"})
            r1, ck1 = ledger.commit_batch("B-001", "cryo-gen-2026a", "CAN-10", p_hash, fold_a, self.recompute)
            r2, ck2 = ledger.commit_batch("B-001", "cryo-gen-2026a", "CAN-10", p_hash, fold_a, self.recompute)
            self.assertFalse(r1.idempotent_replay)
            self.assertTrue(r2.idempotent_replay)
            self.assertEqual(ck1.revision, ck2.revision)
            self.assertEqual(ck2.fold_state.active_count, 4)

    def test_same_batch_key_with_conflicting_payload_hash_raises_conflict(self) -> None:
        with ClayLedgerService(":memory:") as ledger:
            fold_a = _shard_fold(10)
            h1 = ClayLedgerService.compute_payload_hash({"v": 1})
            h2 = ClayLedgerService.compute_payload_hash({"v": 2})
            ledger.commit_batch("B-001", "cryo-gen-2026a", "CAN-10", h1, fold_a, self.recompute)
            with self.assertRaises(LedgerConflictError):
                ledger.commit_batch("B-001", "cryo-gen-2026a", "CAN-10", h2, fold_a, self.recompute)

    def test_optimistic_lock_rejects_stale_expected_revision(self) -> None:
        with ClayLedgerService(":memory:") as ledger:
            f1 = _shard_fold(10)
            f2 = _shard_fold(20)
            ledger.commit_batch("B-1", "cryo-gen-2026a", "CAN-10", "h1", f1, self.recompute, expected_revision=0)
            with self.assertRaises(LedgerConflictError):
                ledger.commit_batch("B-2", "cryo-gen-2026a", "CAN-20", "h2", f2, self.recompute, expected_revision=0)
            _, ck = ledger.commit_batch("B-2", "cryo-gen-2026a", "CAN-20", "h2", f2, self.recompute, expected_revision=1)
            self.assertEqual(ck.revision, 2)

    def test_late_shard_retraction_rolls_back_weights_and_fold_state_exactly(self) -> None:
        with ClayLedgerService(":memory:") as ledger:
            f1 = _shard_fold(10)
            f2 = _shard_fold(20)
            _, ck1 = ledger.commit_batch("B-1", "cryo-gen-2026a", "CAN-10", "h1", f1, self.recompute)
            ledger.commit_batch("B-2", "cryo-gen-2026a", "CAN-20", "h2", f2, self.recompute)
            retracted = ledger.retract_shard("B-2", "lab_whiteness_check_failed", self.recompute, dim=3)
            self.assertEqual(retracted.remaining_active_batches, 1)
            self.assertEqual(retracted.checkpoint.weights.coefficients, ck1.weights.coefficients)
            self.assertEqual(retracted.checkpoint.weights.intercept, ck1.weights.intercept)
            self.assertTrue(
                CanisterFoldService().compare_states(ck1.fold_state, retracted.checkpoint.fold_state).exact_match
            )

    def test_rule_updates_persist_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "rules.sqlite3")
            with ClayLedgerService(db_path) as ledger:
                ledger.save_rule_update({"quench_z_threshold": 6.2, "refractory_min_weight": 0.45}, updated_by="qa")
            with ClayLedgerService(db_path) as reopened:
                loaded = reopened.load_latest_rules()
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertEqual(loaded["quench_z_threshold"], 6.2)
                self.assertEqual(loaded["refractory_min_weight"], 0.45)


if __name__ == "__main__":
    unittest.main()
