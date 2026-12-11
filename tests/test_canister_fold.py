from __future__ import annotations

import random
import unittest

from kaolin_bright_al.canister_fold.contracts import CanisterFoldState, FoldInvariantError
from kaolin_bright_al.canister_fold.service import CanisterFoldService
from kaolin_bright_al.cryo_scale.contracts import ScaledPulpSample


def _scaled_sample(
    idx: int,
    canister_id: str,
    feats: tuple[float, ...],
    delta_iso: float,
    weight: float = 1.0,
    is_active: bool = True,
    process_gen: str = "cryo-gen-2026a",
) -> ScaledPulpSample:
    return ScaledPulpSample(
        feed_id=f"FEED-{idx:03d}",
        cycle_id="CYC-01",
        canister_id=canister_id,
        sample_seq=idx,
        process_gen=process_gen,
        profile_version="scale-v2026.1",
        scaled_features=feats,
        feature_mask=tuple(True for _ in feats),
        raw_features={},
        raw_whiteness_iso=67.0,
        delta_whiteness_iso=delta_iso,
        base_weight=weight,
        quench_flag=False,
        is_active=is_active,
    )


class TestCanisterFold(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CanisterFoldService()
        self.samples = [
            _scaled_sample(1, "CAN-A1", (0.2, -0.5, 0.1), 5.1, weight=1.25),
            _scaled_sample(2, "CAN-A1", (0.7, 0.4, -0.3), 6.4, weight=0.75),
            _scaled_sample(3, "CAN-B1", (-0.4, 0.9, 0.6), 4.8, weight=2.10),
            _scaled_sample(4, "CAN-B2", (1.1, -0.2, 0.5), 7.3, weight=1.40),
            _scaled_sample(5, "CAN-B2", (-0.8, 0.1, -0.9), 3.9, weight=0.90),
        ]

    def test_large_offset_moments_resist_catastrophic_cancellation(self) -> None:
        # Exact binary64 deltas around 1e9: naive sum(x^2)/n - mean^2 cancels to 0.0,
        # whereas anchor-shifted rational reduction preserves exact variance 5/16384.
        vals = [1e9 + 0.015625, 1e9 + 0.03125, 1e9 + 0.046875, 1e9 + 0.0625]
        mean_v, var_v = self.svc.anchored_offset_moments(vals)
        self.assertAlmostEqual(mean_v, 1e9 + 0.0390625, places=6)
        self.assertAlmostEqual(var_v, 5.0 / 16384.0, places=12)

    def test_single_micro_full_shuffled_sharded_folds_are_bit_identical(self) -> None:
        full = self.svc.fold_samples(self.samples, "cryo-gen-2026a", dim=3).state

        single_states = [
            self.svc.fold_samples([s], "cryo-gen-2026a", dim=3).state for s in self.samples
        ]
        merged_single = self.svc.merge_states(single_states)

        micro_states = [
            self.svc.fold_samples(self.samples[:2], "cryo-gen-2026a", dim=3).state,
            self.svc.fold_samples(self.samples[2:], "cryo-gen-2026a", dim=3).state,
        ]
        merged_micro = self.svc.merge_states(micro_states)

        shuffled = list(self.samples)
        random.Random(7).shuffle(shuffled)
        folded_shuffled = self.svc.fold_samples(shuffled, "cryo-gen-2026a", dim=3).state

        by_canister = {}
        for s in self.samples:
            by_canister.setdefault(s.canister_id, []).append(s)
        merged_sharded = self.svc.merge_states(
            [self.svc.fold_samples(v, "cryo-gen-2026a", dim=3, shard_id=k).state for k, v in by_canister.items()]
        )

        for other in (merged_single, merged_micro, folded_shuffled, merged_sharded):
            cmp_res = self.svc.compare_states(full, other)
            self.assertTrue(cmp_res.exact_match)
            self.assertEqual(cmp_res.max_xtx_diff, 0.0)
            self.assertEqual(cmp_res.max_xty_diff, 0.0)

    def test_padding_and_zero_override_weights_do_not_pollute_fold(self) -> None:
        padded = _scaled_sample(99, "CAN-A1", (999.0, 999.0, 999.0), 999.0, weight=10.0, is_active=False)
        clean = self.svc.fold_samples(self.samples, "cryo-gen-2026a", dim=3).state
        with_pad = self.svc.fold_samples(self.samples + [padded], "cryo-gen-2026a", dim=3)
        self.assertEqual(with_pad.ignored_count, 1)
        self.assertTrue(self.svc.compare_states(clean, with_pad.state).exact_match)

    def test_subtract_state_reverses_shard_contribution_exactly(self) -> None:
        part_a = self.svc.fold_samples(self.samples[:3], "cryo-gen-2026a", dim=3).state
        part_b = self.svc.fold_samples(self.samples[3:], "cryo-gen-2026a", dim=3).state
        merged = self.svc.merge_states([part_a, part_b])
        reverted = self.svc.subtract_state(merged, part_b)
        self.assertTrue(self.svc.compare_states(part_a, reverted).exact_match)

    def test_serialization_roundtrip_preserves_exact_rationals(self) -> None:
        state = self.svc.fold_samples(self.samples, "cryo-gen-2026a", dim=3).state
        restored = CanisterFoldState.from_dict(state.to_dict())
        self.assertTrue(self.svc.compare_states(state, restored).exact_match)

    def test_mixed_process_generation_rejected_in_fold_and_merge(self) -> None:
        foreign = _scaled_sample(8, "CAN-C1", (0.1, 0.2, 0.3), 5.0, process_gen="cryo-gen-2026b")
        with self.assertRaises(FoldInvariantError):
            self.svc.fold_samples([foreign], "cryo-gen-2026a", dim=3)
        st_a = self.svc.fold_samples(self.samples[:2], "cryo-gen-2026a", dim=3).state
        st_b = self.svc.fold_samples([foreign], "cryo-gen-2026b", dim=3).state
        with self.assertRaises(FoldInvariantError):
            self.svc.merge_states([st_a, st_b])


if __name__ == "__main__":
    unittest.main()
