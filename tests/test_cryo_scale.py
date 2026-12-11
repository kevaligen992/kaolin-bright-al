from __future__ import annotations

import math
import unittest

from kaolin_bright_al.cryo_scale.contracts import (
    CryoFeatureSpec,
    ScalingProfile,
    ScalingVersionError,
)
from kaolin_bright_al.cryo_scale.service import CryoScaleService
from kaolin_bright_al.pulp_intake.contracts import CanisterMicroBatch, PulpFeedRecord


def _default_profile(zero_var_ph: bool = False) -> ScalingProfile:
    specs = (
        CryoFeatureSpec("bg_tesla", 4.2, 0.85, 0.0, 6.5),
        CryoFeatureSpec("slurry_velocity_mps", 2.4, 0.9, 0.05, 12.0),
        CryoFeatureSpec("solids_pct", 32.0, 8.5, 5.0, 65.0),
        CryoFeatureSpec("dispersant_ph", 7.6, 0.0 if zero_var_ph else 0.65, 2.0, 12.5),
        CryoFeatureSpec("fe2o3_ppm", 6800.0, 4200.0, 0.0, 80000.0),
    )
    return ScalingProfile(
        profile_version="scale-v2026.1",
        process_gen="cryo-gen-2026a",
        feature_specs=specs,
    )


def _sample_record(**overrides: object) -> PulpFeedRecord:
    base = {
        "feed_id": "F-100",
        "cycle_id": "CYC-01",
        "canister_id": "CAN-A1",
        "sample_seq": 1,
        "timestamp_ms": 1000,
        "process_gen": "cryo-gen-2026a",
        "bg_tesla": 4.2,
        "slurry_velocity_mps": 2.4,
        "solids_pct": 32.0,
        "dispersant_ph": 7.6,
        "fe2o3_ppm": 6800.0,
        "raw_whiteness_iso": 66.5,
        "delta_whiteness_iso": 5.5,
    }
    base.update(overrides)
    return PulpFeedRecord(**base)


class TestCryoScale(unittest.TestCase):
    def test_sentinel_and_nonfinite_features_isolated_via_mask(self) -> None:
        svc = CryoScaleService(_default_profile())
        rec = _sample_record(fe2o3_ppm=-999.0, slurry_velocity_mps=float("nan"))
        batch = CanisterMicroBatch(0, (rec,), (True,), ("CAN-A1",))
        samples, audit = svc.scale_batch(batch)
        self.assertEqual(audit.sentinel_hits, 1)
        self.assertEqual(audit.nonfinite_hits, 1)
        self.assertFalse(samples[0].feature_mask[1])
        self.assertFalse(samples[0].feature_mask[4])
        self.assertTrue(samples[0].has_corrupted_feature)
        self.assertEqual(samples[0].scaled_features[1], 0.0)
        self.assertEqual(samples[0].scaled_features[4], 0.0)

    def test_extreme_magnitudes_scale_without_overflow_or_underflow(self) -> None:
        svc = CryoScaleService(_default_profile())
        rec_huge = _sample_record(feed_id="F-HUGE", fe2o3_ppm=1e120, bg_tesla=-1e120)
        rec_tiny = _sample_record(feed_id="F-TINY", bg_tesla=4.2 + 1e-120, fe2o3_ppm=6800.0)
        s_huge, _, _, ext_huge = svc.scale_record(rec_huge)
        s_tiny, _, _, _ = svc.scale_record(rec_tiny)
        self.assertGreaterEqual(ext_huge, 2)
        self.assertTrue(all(math.isfinite(v) for v in s_huge.scaled_features))
        self.assertTrue(all(math.isfinite(v) for v in s_tiny.scaled_features))
        self.assertTrue(math.isfinite(svc.safe_l2_norm([1e200, 1e200])))
        self.assertGreater(svc.safe_l2_norm([1e-200, 1e-200]), 0.0)

    def test_zero_variance_feature_returns_zero_without_division_error(self) -> None:
        svc = CryoScaleService(_default_profile(zero_var_ph=True))
        rec = _sample_record(dispersant_ph=8.9)
        batch = CanisterMicroBatch(0, (rec,), (True,), ("CAN-A1",))
        samples, audit = svc.scale_batch(batch)
        self.assertEqual(samples[0].scaled_features[3], 0.0)
        self.assertIn("dispersant_ph", audit.zero_var_features)

    def test_profile_version_and_generation_drift_rejected(self) -> None:
        svc = CryoScaleService(_default_profile())
        rec_bad_gen = _sample_record(process_gen="cryo-gen-2026b")
        with self.assertRaises(ScalingVersionError):
            svc.scale_record(rec_bad_gen)
        with self.assertRaises(ScalingVersionError):
            svc.scale_record(_sample_record(), expected_version="scale-v2025.9")

    def test_padding_slot_excluded_from_audit_counts(self) -> None:
        svc = CryoScaleService(_default_profile())
        pad = _sample_record(feed_id="PAD", fe2o3_ppm=-9999.0, is_padding=True, sample_weight=0.0)
        batch = CanisterMicroBatch(0, (pad,), (False,), ())
        samples, audit = svc.scale_batch(batch)
        self.assertEqual(audit.active_samples, 0)
        self.assertEqual(audit.sentinel_hits, 0)
        self.assertEqual(samples[0].base_weight, 0.0)

    def test_fit_profile_ignores_sentinels_and_detects_constant_column(self) -> None:
        svc = CryoScaleService(_default_profile())
        recs = [
            _sample_record(feed_id="F1", bg_tesla=4.0, dispersant_ph=7.5, fe2o3_ppm=5000.0),
            _sample_record(feed_id="F2", bg_tesla=5.0, dispersant_ph=7.5, fe2o3_ppm=7000.0),
            _sample_record(feed_id="F3", bg_tesla=4.5, dispersant_ph=7.5, fe2o3_ppm=-999.0),
        ]
        fitted = svc.fit_profile_from_records(recs, "scale-v2026.2", "cryo-gen-2026a")
        ph_spec = next(s for s in fitted.feature_specs if s.name == "dispersant_ph")
        fe_spec = next(s for s in fitted.feature_specs if s.name == "fe2o3_ppm")
        self.assertEqual(ph_spec.scale, 0.0)
        self.assertAlmostEqual(fe_spec.center, 6000.0, places=9)


if __name__ == "__main__":
    unittest.main()
