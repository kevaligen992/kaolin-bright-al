from __future__ import annotations

import unittest

from kaolin_bright_al.coil_arbiter.contracts import ArbitrationStatus, QuenchPolicy
from kaolin_bright_al.coil_arbiter.service import CoilArbiterService
from kaolin_bright_al.cryo_scale.contracts import ScaledPulpSample


def _make_scaled(
    feed_id: str = "F-1",
    bg_tesla: float = 4.3,
    velocity: float = 2.1,
    solids: float = 30.0,
    ph: float = 7.6,
    fe2o3_ppm: float = 6500.0,
    delta_iso: float = 6.2,
    scaled_feats: tuple[float, ...] = (0.1, -0.3, -0.2, 0.0, -0.1),
    mask: tuple[bool, ...] = (True, True, True, True, True),
    weight: float = 1.5,
    quench_flag: bool = False,
    is_active: bool = True,
) -> ScaledPulpSample:
    return ScaledPulpSample(
        feed_id=feed_id,
        cycle_id="CYC-01",
        canister_id="CAN-A1",
        sample_seq=1,
        process_gen="cryo-gen-2026a",
        profile_version="scale-v2026.1",
        scaled_features=scaled_feats,
        feature_mask=mask,
        raw_features={
            "bg_tesla": bg_tesla,
            "slurry_velocity_mps": velocity,
            "solids_pct": solids,
            "dispersant_ph": ph,
            "fe2o3_ppm": fe2o3_ppm,
        },
        raw_whiteness_iso=66.0,
        delta_whiteness_iso=delta_iso,
        base_weight=weight,
        quench_flag=quench_flag,
        is_active=is_active,
    )


class TestCoilArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CoilArbiterService(QuenchPolicy())

    def test_superconducting_quench_isolated_and_zero_weighted(self) -> None:
        s_flag = _make_scaled(feed_id="Q1", quench_flag=True, bg_tesla=4.2)
        s_drop = _make_scaled(feed_id="Q2", quench_flag=False, bg_tesla=0.12)
        d1 = self.svc.arbitrate_sample(s_flag)
        d2 = self.svc.arbitrate_sample(s_drop)
        self.assertEqual(d1.status, ArbitrationStatus.QUENCH_ISOLATED)
        self.assertEqual(d2.status, ArbitrationStatus.QUENCH_ISOLATED)
        self.assertEqual(d1.effective_weight, 0.0)
        self.assertEqual(d2.effective_weight, 0.0)

    def test_whiteness_meter_spike_and_physical_bound_breach_isolated(self) -> None:
        s_spike = _make_scaled(feed_id="SP1", delta_iso=42.5)
        s_ph = _make_scaled(feed_id="PH1", ph=13.9)
        d_spike = self.svc.arbitrate_sample(s_spike)
        d_ph = self.svc.arbitrate_sample(s_ph)
        self.assertEqual(d_spike.status, ArbitrationStatus.BOUND_ISOLATED)
        self.assertEqual(d_ph.status, ArbitrationStatus.BOUND_ISOLATED)
        self.assertEqual(d_spike.effective_weight, 0.0)
        self.assertEqual(d_ph.effective_weight, 0.0)

    def test_high_iron_refractory_kaolin_long_tail_preserved_with_bounded_weight(self) -> None:
        # High Fe2O3 refractory raw ore with large z-score in fe2o3_ppm should NOT be dropped.
        refractory = _make_scaled(
            feed_id="REF-1",
            fe2o3_ppm=36000.0,
            delta_iso=14.2,
            scaled_feats=(0.5, -0.4, 0.2, 0.1, 6.95),
            weight=2.0,
        )
        decision = self.svc.arbitrate_sample(refractory)
        self.assertEqual(decision.status, ArbitrationStatus.REFRACTORY_PRESERVED)
        self.assertTrue(decision.is_refractory_tail)
        self.assertGreaterEqual(decision.effective_weight, 2.0 * self.svc.policy.refractory_min_weight)
        self.assertLessEqual(decision.effective_weight, 2.0)

    def test_corrupted_sensor_and_padding_isolated(self) -> None:
        corrupted = _make_scaled(feed_id="BAD-S", mask=(True, False, True, True, True))
        padded = _make_scaled(feed_id="PAD-S", is_active=False, weight=0.0)
        self.assertEqual(self.svc.arbitrate_sample(corrupted).status, ArbitrationStatus.SENSOR_CORRUPTED)
        self.assertEqual(self.svc.arbitrate_sample(padded).status, ArbitrationStatus.PADDING_IGNORED)

    def test_non_refractory_z_score_outlier_downweighted(self) -> None:
        outlier = _make_scaled(
            feed_id="OUT-1",
            fe2o3_ppm=6000.0,
            scaled_feats=(0.1, 8.2, 0.0, 0.0, 0.0),
        )
        dec = self.svc.arbitrate_sample(outlier)
        self.assertEqual(dec.status, ArbitrationStatus.SPIKE_DOWNWEIGHTED)
        self.assertEqual(dec.effective_weight, 0.0)

    def test_batch_report_and_online_policy_update(self) -> None:
        samples = [
            _make_scaled(feed_id="N1"),
            _make_scaled(feed_id="R1", fe2o3_ppm=24000.0, delta_iso=11.0, scaled_feats=(0.2, 0.0, 0.0, 0.0, 4.1)),
            _make_scaled(feed_id="Q1", quench_flag=True),
        ]
        rep = self.svc.arbitrate_samples(samples)
        self.assertEqual(rep.accepted_count, 1)
        self.assertEqual(rep.refractory_preserved_count, 1)
        self.assertEqual(rep.isolated_count, 1)
        updated = self.svc.update_policy({"refractory_min_weight": 0.55})
        self.assertAlmostEqual(updated.refractory_min_weight, 0.55, places=6)


if __name__ == "__main__":
    unittest.main()
