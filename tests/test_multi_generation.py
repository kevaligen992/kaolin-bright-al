from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from kaolin_bright_al.clay_ledger.contracts import LedgerConflictError
from kaolin_bright_al.iron_verify.service import IronVerifyService
from kaolin_bright_al.pipeline import KaolinAlignmentPipeline
from kaolin_bright_al.pulp_intake.contracts import PulpFeedRecord


GEN_A = "cryo-gen-2026a"
GEN_B = "cryo-gen-2027b"
GEN_C = "cryo-gen-2028c"


def _records(seed: int, count: int, gen: str) -> list[PulpFeedRecord]:
    verifier = IronVerifyService()
    return [
        PulpFeedRecord.from_dict({**r.to_dict(), "process_gen": gen})
        for r in verifier.generate_synthetic_pulps(count, seed=seed)
    ]


class TestMultiGenerationLedger(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmp.name) / "ledger.sqlite3")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _pipeline(self) -> KaolinAlignmentPipeline:
        return KaolinAlignmentPipeline(self.db_path)

    def test_new_generation_goes_live_without_waiting_for_old_back_reports(self) -> None:
        with self._pipeline() as pipeline:
            pipeline.align_pulp_batch("A-1", _records(1, 6, GEN_A), process_gen=GEN_A)
            res_b = pipeline.align_pulp_batch("B-1", _records(2, 5, GEN_B), process_gen=GEN_B)
            self.assertTrue(res_b["checkpoint_is_active"])
            self.assertEqual(pipeline.ledger_status()["active_process_gen"], GEN_B)

    def test_late_old_generation_batch_is_bookkept_without_stealing_live_slot(self) -> None:
        with self._pipeline() as pipeline:
            pipeline.align_pulp_batch("A-1", _records(11, 6, GEN_A), process_gen=GEN_A)
            live_b = pipeline.align_pulp_batch("B-1", _records(12, 5, GEN_B), process_gen=GEN_B)
            live_weights = live_b["checkpoint"]["weights"]

            late_a = pipeline.align_pulp_batch("A-2", _records(13, 4, GEN_A), process_gen=GEN_A)

            self.assertFalse(late_a["checkpoint_is_active"])
            self.assertEqual(late_a["active_process_gen"], GEN_B)
            # Old-generation late pulp is counted in its own ledger chain (6 + 4 samples)...
            self.assertEqual(late_a["checkpoint"]["active_samples"], 10)
            # ...while the live generation's weights and fold stay byte-identical.
            self.assertEqual(late_a["active_checkpoint"]["weights"], live_weights)
            self.assertEqual(late_a["active_checkpoint"]["active_samples"], 5)

    def test_retracting_late_old_batch_keeps_old_generation_as_superseded(self) -> None:
        with self._pipeline() as pipeline:
            pipeline.align_pulp_batch("A-1", _records(21, 6, GEN_A), process_gen=GEN_A)
            pipeline.align_pulp_batch("B-1", _records(22, 5, GEN_B), process_gen=GEN_B)
            pipeline.align_pulp_batch("A-2", _records(23, 4, GEN_A), process_gen=GEN_A)

            result = pipeline.retract_shard("A-2", "late_lab_recheck_failed")

            self.assertEqual(result["process_gen"], GEN_A)
            self.assertEqual(result["active_process_gen"], GEN_B)
            # Old generation rolls back exactly to its pre-late-batch fold.
            self.assertEqual(result["checkpoint"]["active_samples"], 6)
            status = pipeline.ledger_status()
            self.assertEqual(status["active_process_gen"], GEN_B)
            versions = {row["process_gen"]: row["status"] for row in status["process_versions"]}
            self.assertEqual(versions[GEN_A], "SUPERSEDED")
            self.assertEqual(versions[GEN_B], "ACTIVE")

    def test_late_old_batch_updates_old_whiteness_weights_only(self) -> None:
        with self._pipeline() as pipeline:
            a_first = pipeline.align_pulp_batch("A-1", _records(31, 5, GEN_A), process_gen=GEN_A)
            pipeline.align_pulp_batch("B-1", _records(32, 5, GEN_B), process_gen=GEN_B)
            live_b_before = pipeline.ledger_status()["latest_checkpoint"]

            late = pipeline.align_pulp_batch("A-2", _records(33, 3, GEN_A), process_gen=GEN_A)

            self.assertNotEqual(late["checkpoint"]["weights"], a_first["checkpoint"]["weights"])
            self.assertEqual(late["checkpoint"]["active_samples"], 8)
            self.assertEqual(pipeline.ledger_status()["latest_checkpoint"], live_b_before)

    def test_restart_resumes_from_confirmed_generation_not_config_default(self) -> None:
        pipeline = self._pipeline()
        pipeline.align_pulp_batch("A-1", _records(41, 6, GEN_A), process_gen=GEN_A)
        live_b = pipeline.align_pulp_batch("B-1", _records(42, 5, GEN_B), process_gen=GEN_B)
        pipeline.close()

        reopened = self._pipeline()
        try:
            status = reopened.ledger_status()
            self.assertEqual(status["active_process_gen"], GEN_B)
            self.assertIsNotNone(status["latest_checkpoint"])
            self.assertEqual(status["latest_checkpoint"]["weights"], live_b["checkpoint"]["weights"])
        finally:
            reopened.close()

    def test_failed_concurrent_switch_keeps_previous_version_and_checkpoints(self) -> None:
        with self._pipeline() as pipeline:
            pipeline.align_pulp_batch("B-1", _records(51, 5, GEN_B), process_gen=GEN_B)
            before = pipeline.ledger_status()

            with self.assertRaises(LedgerConflictError):
                pipeline.align_pulp_batch(
                    "C-1", _records(52, 4, GEN_C), process_gen=GEN_C, expected_active_gen=GEN_A
                )

            after = pipeline.ledger_status()
            self.assertEqual(after["active_process_gen"], GEN_B)
            self.assertEqual(after["latest_checkpoint"], before["latest_checkpoint"])
            self.assertNotIn(GEN_C, {row["process_gen"] for row in after["process_versions"]})

    def test_concurrent_switch_with_correct_expectation_succeeds(self) -> None:
        with self._pipeline() as pipeline:
            pipeline.align_pulp_batch("B-1", _records(61, 5, GEN_B), process_gen=GEN_B)
            res = pipeline.align_pulp_batch(
                "C-1", _records(62, 4, GEN_C), process_gen=GEN_C, expected_active_gen=GEN_B
            )
            self.assertTrue(res["checkpoint_is_active"])
            self.assertEqual(pipeline.ledger_status()["active_process_gen"], GEN_C)

    def test_interleaved_generations_match_single_generation_fold_exactly(self) -> None:
        interleaved = KaolinAlignmentPipeline(":memory:")
        solo = KaolinAlignmentPipeline(":memory:")
        try:
            for i in range(4):
                interleaved.align_pulp_batch(f"A-{i}", _records(70 + i, 3, GEN_A), process_gen=GEN_A)
                interleaved.align_pulp_batch(f"B-{i}", _records(80 + i, 3, GEN_B), process_gen=GEN_B)
                solo.align_pulp_batch(f"B-{i}", _records(80 + i, 3, GEN_B), process_gen=GEN_B)
            self.assertEqual(interleaved.ledger_status()["active_process_gen"], GEN_B)
            self.assertEqual(
                interleaved.ledger_status()["latest_checkpoint"]["weights"],
                solo.ledger_status()["latest_checkpoint"]["weights"],
            )
            self.assertEqual(
                interleaved.ledger_status()["latest_checkpoint"]["active_samples"], 12
            )
        finally:
            interleaved.close()
            solo.close()

    def test_same_generation_out_of_order_batches_match_whole_batch(self) -> None:
        records = _records(91, 24, GEN_A)
        chunks = [records[0:6], records[6:11], records[11:18], records[18:24]]

        whole = KaolinAlignmentPipeline(":memory:")
        whole.align_pulp_batch("W", records, process_gen=GEN_A)

        out_of_order = KaolinAlignmentPipeline(":memory:")
        order = list(range(len(chunks)))
        random.Random(17).shuffle(order)
        for pos in order:
            out_of_order.align_pulp_batch(f"O-{pos}", chunks[pos], process_gen=GEN_A)

        self.assertEqual(
            whole.ledger_status()["latest_checkpoint"]["weights"],
            out_of_order.ledger_status()["latest_checkpoint"]["weights"],
        )
        whole.close()
        out_of_order.close()


if __name__ == "__main__":
    unittest.main()
