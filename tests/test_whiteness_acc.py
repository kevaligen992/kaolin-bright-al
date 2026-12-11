from __future__ import annotations

import math
import unittest

from kaolin_bright_al.canister_fold.service import CanisterFoldService
from kaolin_bright_al.cryo_scale.contracts import ScaledPulpSample
from kaolin_bright_al.whiteness_acc.contracts import (
    AccumulatorConfig,
    GenerationMismatchError,
    RidgeWeights,
)
from kaolin_bright_al.whiteness_acc.service import WhitenessAccumulatorService


def _mk(idx: int, feats: tuple[float, float, float], y: float, w: float = 1.0, gen: str = "cryo-gen-2026a") -> ScaledPulpSample:
    return ScaledPulpSample(
        feed_id=f"ACC-{idx:03d}",
        cycle_id="CYC-01",
        canister_id="CAN-A1",
        sample_seq=idx,
        process_gen=gen,
        profile_version="scale-v2026.1",
        scaled_features=feats,
        feature_mask=(True, True, True),
        raw_features={},
        raw_whiteness_iso=67.0,
        delta_whiteness_iso=y,
        base_weight=w,
        quench_flag=False,
        is_active=True,
    )


class TestWhitenessAcc(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = AccumulatorConfig(dim=3, ridge_alpha=0.1, learning_rate=0.15, max_grad_norm=5.0)
        self.samples = [
            _mk(1, (0.5, -0.2, 0.3), 5.8, w=1.2),
            _mk(2, (-0.4, 0.7, -0.1), 4.1, w=0.8),
            _mk(3, (1.1, 0.3, 0.5), 7.9, w=2.5),
            _mk(4, (-0.9, -0.6, 0.2), 2.7, w=0.6),
            _mk(5, (0.2, 0.8, -0.7), 4.9, w=1.9),
            _mk(6, (0.8, -0.5, 0.4), 6.6, w=1.1),
            _mk(7, (-0.2, 0.1, 0.9), 5.3, w=0.4),
        ]

    def test_uneven_micro_batch_accumulation_matches_full_batch_exactly(self) -> None:
        acc_full = WhitenessAccumulatorService("cryo-gen-2026a", config=self.cfg)
        acc_full.accumulate_samples(self.samples)
        step_full = acc_full.finalize_step()

        # Uneven micro-batches of sizes 5 and 2 (mean-of-means would diverge badly).
        acc_micro = WhitenessAccumulatorService("cryo-gen-2026a", config=self.cfg)
        acc_micro.accumulate_samples(self.samples[:5])
        acc_micro.accumulate_samples(self.samples[5:])
        step_micro = acc_micro.finalize_step()

        for a, b in zip(step_full.updated_weights.coefficients, step_micro.updated_weights.coefficients):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(step_full.updated_weights.intercept, step_micro.updated_weights.intercept, places=12)

    def test_generation_mismatch_rejected_and_reset_clears_pending_buffer(self) -> None:
        acc = WhitenessAccumulatorService("cryo-gen-2026a", config=self.cfg)
        acc.accumulate_samples(self.samples[:3])
        self.assertEqual(acc.state_snapshot().pending_samples, 3)

        foreign = [_mk(10, (0.1, 0.2, 0.3), 5.0, gen="cryo-gen-2026b")]
        with self.assertRaises(GenerationMismatchError):
            acc.accumulate_samples(foreign)

        snap = acc.reset_for_generation("cryo-gen-2026b", reset_weights=True)
        self.assertEqual(snap.pending_samples, 0)
        self.assertEqual(snap.pending_batches, 0)
        self.assertEqual(snap.current_weights.coefficients, (0.0, 0.0, 0.0))
        acc.accumulate_samples(foreign)
        step = acc.finalize_step()
        self.assertEqual(step.accumulated_samples, 1)

    def test_gradient_clipping_bounds_norm_without_overflow_on_huge_gradients(self) -> None:
        acc = WhitenessAccumulatorService("cryo-gen-2026a", config=self.cfg)
        clipped_w, clipped_b, raw_norm, clipped_norm, was_clipped = acc.clip_gradient(
            (1e150, -1e150, 0.0), 1e150
        )
        self.assertTrue(was_clipped)
        self.assertTrue(math.isfinite(raw_norm))
        self.assertAlmostEqual(clipped_norm, self.cfg.max_grad_norm, places=9)
        self.assertTrue(all(math.isfinite(v) for v in clipped_w))
        self.assertTrue(math.isfinite(clipped_b))

    def test_exact_ridge_solver_recovers_linear_whiteness_response(self) -> None:
        true_w = (2.0, -1.5, 0.8)
        true_b = 5.2
        clean_samples = []
        for idx in range(1, 13):
            x = (idx * 0.2 - 1.0, ((idx % 4) - 1.5) * 0.6, ((idx % 3) - 1.0) * 0.7)
            y = true_b + sum(c * v for c, v in zip(true_w, x))
            clean_samples.append(_mk(idx, x, y, w=1.0 + 0.1 * idx))
        fold = CanisterFoldService().fold_samples(clean_samples, "cryo-gen-2026a", dim=3).state
        acc = WhitenessAccumulatorService(
            "cryo-gen-2026a",
            config=AccumulatorConfig(dim=3, ridge_alpha=1e-9, learning_rate=0.1, max_grad_norm=5.0),
        )
        solved = acc.solve_ridge_from_fold(fold)
        for est, truth in zip(solved.coefficients, true_w):
            self.assertAlmostEqual(est, truth, places=6)
        self.assertAlmostEqual(solved.intercept, true_b, places=6)

    def test_empty_step_keeps_weights_unchanged(self) -> None:
        init_w = RidgeWeights("cryo-gen-2026a", (0.3, -0.2, 0.1), 4.5, step_count=2)
        acc = WhitenessAccumulatorService("cryo-gen-2026a", config=self.cfg, initial_weights=init_w)
        step = acc.finalize_step()
        self.assertEqual(step.accumulated_samples, 0)
        self.assertEqual(step.updated_weights, init_w)

    def test_predict_whiteness_gain_matches_dot_product(self) -> None:
        init_w = RidgeWeights("cryo-gen-2026a", (1.5, -0.5, 0.25), 5.0, step_count=1)
        acc = WhitenessAccumulatorService("cryo-gen-2026a", config=self.cfg, initial_weights=init_w)
        pred = acc.predict_whiteness_gain((2.0, 4.0, 8.0))
        self.assertAlmostEqual(pred, 5.0 + 3.0 - 2.0 + 2.0, places=12)


if __name__ == "__main__":
    unittest.main()
