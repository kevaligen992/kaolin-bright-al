from __future__ import annotations

import unittest

from kaolin_bright_al.coil_arbiter.service import CoilArbiterService
from kaolin_bright_al.cryo_scale.service import CryoScaleService
from kaolin_bright_al.iron_verify.service import IronVerifyService
from kaolin_bright_al.pipeline import load_runtime_configs
from kaolin_bright_al.pulp_intake.service import PulpIntakeService
from kaolin_bright_al.whiteness_acc.service import WhitenessAccumulatorService


class TestIronVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.profile, self.policy, self.acc_cfg, self.batch_size = load_runtime_configs()
        self.svc = IronVerifyService()

    def test_five_mode_equivalence_aligned_across_all_topologies(self) -> None:
        recs = self.svc.generate_synthetic_pulps(44, process_gen=self.profile.process_gen, include_faults=True)
        report = self.svc.verify_five_mode_equivalence(
            recs,
            profile=self.profile,
            policy=self.policy,
            acc_config=self.acc_cfg,
            micro_batch_size=5,
            abs_tol=1e-11,
        )
        self.assertTrue(report.all_modes_aligned)
        self.assertTrue(report.exact_fold_match)
        self.assertEqual(len(report.modes_checked), 5)
        self.assertLessEqual(report.max_grad_weight_diff, 1e-11)
        self.assertLessEqual(report.max_ridge_weight_diff, 1e-11)

    def test_residual_reconciliation_conserves_counts_and_positive_whiteness_gain(self) -> None:
        recs = self.svc.generate_synthetic_pulps(36, process_gen=self.profile.process_gen, include_faults=True)
        intake = PulpIntakeService(default_batch_size=9)
        scaler = CryoScaleService(self.profile)
        arbiter = CoilArbiterService(self.policy)
        acc = WhitenessAccumulatorService(self.profile.process_gen, config=self.acc_cfg)

        receipt = intake.ingest_and_slice(recs)
        scaled_all = []
        for mb in receipt.batches:
            scaled, _ = scaler.scale_batch(mb)
            scaled_all.extend(scaled)
        arb = arbiter.arbitrate_samples(scaled_all)
        acc.accumulate_samples(scaled_all, arbitration=arb)
        step = acc.finalize_step()
        recon = self.svc.reconcile_residuals(scaled_all, arb, step.updated_weights)
        self.assertTrue(recon.count_conserved)
        self.assertGreater(recon.mean_post_whiteness_iso, recon.mean_raw_whiteness_iso)
        self.assertGreaterEqual(recon.weighted_rmse, recon.weighted_mae)

    def test_synthetic_pulp_generator_is_deterministic_by_seed(self) -> None:
        a = self.svc.generate_synthetic_pulps(15, seed=2026, include_faults=True)
        b = self.svc.generate_synthetic_pulps(15, seed=2026, include_faults=True)
        self.assertEqual([r.to_dict() for r in a], [r.to_dict() for r in b])

    def test_benchmark_reports_throughput_p95_and_tracemalloc_peak_kb(self) -> None:
        metrics = self.svc.run_benchmark(
            pulp_count=120,
            batch_size=8,
            profile=self.profile,
            policy=self.policy,
            acc_config=self.acc_cfg,
        )
        self.assertEqual(metrics.pulp_count, 120)
        self.assertGreater(metrics.throughput_pulps_per_sec, 100.0)
        self.assertGreater(metrics.p95_ms, 0.0)
        self.assertGreater(metrics.peak_kb, 0.0)

    def test_five_mode_equivalence_with_prime_uneven_batch_size(self) -> None:
        recs = self.svc.generate_synthetic_pulps(29, process_gen=self.profile.process_gen, seed=77)
        report = self.svc.verify_five_mode_equivalence(
            recs,
            profile=self.profile,
            policy=self.policy,
            acc_config=self.acc_cfg,
            micro_batch_size=7,
        )
        self.assertTrue(report.all_modes_aligned)
        self.assertEqual(report.max_stat_diff, 0.0)

    def test_reconciliation_handles_all_isolated_batch_safely(self) -> None:
        recs = self.svc.generate_synthetic_pulps(6, process_gen=self.profile.process_gen)
        quenched = [
            type(r)(**{**r.to_dict(), "quench_flag": True, "bg_tesla": 0.05}) for r in recs
        ]
        intake = PulpIntakeService(default_batch_size=6)
        scaler = CryoScaleService(self.profile)
        arbiter = CoilArbiterService(self.policy)
        acc = WhitenessAccumulatorService(self.profile.process_gen, config=self.acc_cfg)

        receipt = intake.ingest_and_slice(quenched)
        scaled, _ = scaler.scale_batch(receipt.batches[0])
        arb = arbiter.arbitrate_samples(scaled)
        recon = self.svc.reconcile_residuals(scaled, arb, acc.weights)
        self.assertEqual(recon.effective_samples, 0)
        self.assertEqual(recon.isolated_samples, 6)
        self.assertTrue(recon.count_conserved)


if __name__ == "__main__":
    unittest.main()
