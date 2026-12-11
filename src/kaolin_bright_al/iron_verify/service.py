from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from kaolin_bright_al.canister_fold.service import CanisterFoldService
from kaolin_bright_al.coil_arbiter.contracts import ArbitrationReport, QuenchPolicy
from kaolin_bright_al.coil_arbiter.service import CoilArbiterService
from kaolin_bright_al.cryo_scale.contracts import ScaledPulpSample, ScalingProfile
from kaolin_bright_al.cryo_scale.service import CryoScaleService
from kaolin_bright_al.pulp_intake.contracts import PulpFeedRecord
from kaolin_bright_al.pulp_intake.service import PulpIntakeService
from kaolin_bright_al.whiteness_acc.contracts import AccumulatorConfig, RidgeWeights
from kaolin_bright_al.whiteness_acc.service import WhitenessAccumulatorService

from .contracts import BenchmarkMetrics, FiveModeEquivalenceReport, ResidualReconciliation


class IronVerifyService:
    """Reconciles whiteness residuals, checks five-mode equivalence, and benchmarks O(N) runtime."""

    def generate_synthetic_pulps(
        self,
        count: int,
        process_gen: str = "cryo-gen-2026a",
        seed: int = 1416,
        include_faults: bool = False,
        base_ts_ms: int = 1_760_000_000_000,
    ) -> list[PulpFeedRecord]:
        rng = random.Random(seed)
        canisters = ("CAN-A1", "CAN-A2", "CAN-B1", "CAN-B2")
        records: list[PulpFeedRecord] = []

        for idx in range(count):
            bg = round(rng.uniform(3.1, 5.4), 4)
            vel = round(rng.uniform(1.1, 3.8), 4)
            solids = round(rng.uniform(22.0, 42.0), 3)
            ph = round(rng.uniform(6.8, 8.4), 3)
            fe2o3 = round(rng.uniform(16500.0, 32000.0), 1) if (idx % 17 == 5) else round(rng.uniform(3200.0, 10800.0), 1)
            raw_iso = round(68.0 - 0.0004 * fe2o3 + rng.uniform(-1.5, 1.5), 3)
            delta_iso = round(
                max(-5.0, min(26.0, 4.5 + 1.85 * (bg - 4.0) - 0.72 * (vel - 2.4) - 0.06 * (solids - 32.0)
                              + 0.45 * (ph - 7.5) + 0.00028 * fe2o3 + rng.uniform(-0.25, 0.25))),
                4,
            )
            weight = round(rng.uniform(0.6, 2.4), 4)
            is_pad = include_faults and (idx % 29 == 13)
            quench = include_faults and (idx % 37 == 19)
            if quench:
                bg, delta_iso = 0.12, -18.5
            if include_faults and (idx % 41 == 23):
                fe2o3 = -999.0
            records.append(
                PulpFeedRecord(
                    f"FEED-{idx:05d}", f"CYC-{idx // 24:03d}", canisters[idx % 4], idx, base_ts_ms + idx * 500,
                    process_gen, bg, vel, solids, ph, fe2o3, raw_iso, delta_iso,
                    0.0 if is_pad else weight, is_pad, quench,
                )
            )
        return records

    def reconcile_residuals(
        self,
        samples: Sequence[ScaledPulpSample],
        arbitration: ArbitrationReport,
        weights: RidgeWeights,
    ) -> ResidualReconciliation:
        acc_svc = WhitenessAccumulatorService(weights.process_gen, AccumulatorConfig(dim=len(weights.coefficients)), weights)
        w_tot = w_raw = w_act = w_pred = w_abs = w_sq = 0.0
        eff_n = 0
        for sample in samples:
            eff_w = arbitration.weight_overrides.get(sample.feed_id, 0.0)
            if eff_w <= 0.0 or not sample.is_active:
                continue
            eff_n += 1
            pred = acc_svc.predict_whiteness_gain(sample.scaled_features, weights=weights)
            err = pred - sample.delta_whiteness_iso
            w_tot += eff_w
            w_raw += eff_w * sample.raw_whiteness_iso
            w_act += eff_w * sample.delta_whiteness_iso
            w_pred += eff_w * pred
            w_abs += eff_w * abs(err)
            w_sq += eff_w * err * err

        mean_raw, mean_act, mean_pred, mae, rmse = (
            (w_raw / w_tot, w_act / w_tot, w_pred / w_tot, w_abs / w_tot, math.sqrt(w_sq / w_tot))
            if w_tot > 0.0
            else (0.0, 0.0, 0.0, 0.0, 0.0)
        )
        conserved = arbitration.total_evaluated == (
            arbitration.accepted_count + arbitration.refractory_preserved_count + arbitration.isolated_count + arbitration.padding_count
        )
        return ResidualReconciliation(
            arbitration.total_evaluated, eff_n, arbitration.isolated_count, arbitration.padding_count,
            arbitration.refractory_preserved_count, conserved, mean_raw, mean_act, mean_pred, mean_raw + mean_act, mae, rmse,
        )

    def _run_mode_fold_and_step(
        self,
        records: Sequence[PulpFeedRecord],
        profile: ScalingProfile,
        policy: QuenchPolicy,
        acc_config: AccumulatorConfig,
        batch_size: int,
        sharded: bool = False,
    ) -> tuple[RidgeWeights, RidgeWeights, object]:
        intake, scaler, arbiter, folder = (
            PulpIntakeService(batch_size), CryoScaleService(profile), CoilArbiterService(policy), CanisterFoldService()
        )
        acc = WhitenessAccumulatorService(profile.process_gen, config=acc_config)
        states = []

        if sharded:
            for shard_id, shard_recs in intake.shard_by_canister(records).items():
                receipt = intake.ingest_and_slice(shard_recs, batch_size=len(shard_recs) or 1)
                scaled_all = [s for mb in receipt.batches for s in scaler.scale_batch(mb)[0]]
                arb = arbiter.arbitrate_samples(scaled_all)
                states.append(folder.fold_samples(scaled_all, profile.process_gen, acc_config.dim, arb.weight_overrides, shard_id).state)
            merged = folder.merge_states(states)
            acc.accumulate_fold(merged)
        else:
            for mb in intake.ingest_and_slice(records, batch_size=batch_size).batches:
                scaled, _ = scaler.scale_batch(mb)
                arb = arbiter.arbitrate_samples(scaled)
                st = folder.fold_samples(scaled, profile.process_gen, acc_config.dim, arb.weight_overrides).state
                states.append(st)
                acc.accumulate_fold(st)
            merged = folder.merge_states(states)
        return acc.finalize_step().updated_weights, acc.solve_ridge_from_fold(merged), merged

    def verify_five_mode_equivalence(
        self,
        records: Sequence[PulpFeedRecord],
        profile: ScalingProfile,
        policy: QuenchPolicy,
        acc_config: AccumulatorConfig,
        micro_batch_size: int = 5,
        abs_tol: float = 1e-11,
    ) -> FiveModeEquivalenceReport:
        shuffled = list(records)
        random.Random(9973).shuffle(shuffled)
        modes = {
            "single": self._run_mode_fold_and_step(records, profile, policy, acc_config, 1),
            "micro_batch": self._run_mode_fold_and_step(records, profile, policy, acc_config, micro_batch_size),
            "full_batch": self._run_mode_fold_and_step(records, profile, policy, acc_config, max(1, len(records))),
            "shuffled": self._run_mode_fold_and_step(shuffled, profile, policy, acc_config, micro_batch_size),
            "sharded": self._run_mode_fold_and_step(records, profile, policy, acc_config, micro_batch_size, sharded=True),
        }
        ref_grad, ref_ridge, ref_fold = modes["full_batch"]
        folder = CanisterFoldService()
        max_g = max_r = max_s = 0.0
        exact_all = True

        for name, (gw, rw, st) in modes.items():
            if name == "full_batch":
                continue
            max_g = max(max_g, *(abs(a - b) for a, b in zip(ref_grad.coefficients, gw.coefficients)), abs(ref_grad.intercept - gw.intercept))
            max_r = max(max_r, *(abs(a - b) for a, b in zip(ref_ridge.coefficients, rw.coefficients)), abs(ref_ridge.intercept - rw.intercept))
            cmp_res = folder.compare_states(ref_fold, st)
            max_s = max(max_s, cmp_res.max_mean_diff, cmp_res.max_var_diff, cmp_res.max_xtx_diff, cmp_res.max_xty_diff, cmp_res.weight_diff)
            exact_all = exact_all and cmp_res.exact_match

        aligned = (max_g <= abs_tol) and (max_r <= abs_tol) and (max_s <= abs_tol)
        return FiveModeEquivalenceReport(tuple(modes.keys()), len(records), max_g, max_r, max_s, exact_all, abs_tol, aligned)

    def run_benchmark(
        self,
        pulp_count: int,
        batch_size: int,
        profile: ScalingProfile,
        policy: QuenchPolicy,
        acc_config: AccumulatorConfig,
    ) -> BenchmarkMetrics:
        records = self.generate_synthetic_pulps(pulp_count, process_gen=profile.process_gen, include_faults=True)
        intake, scaler, arbiter = PulpIntakeService(batch_size), CryoScaleService(profile), CoilArbiterService(policy)
        acc = WhitenessAccumulatorService(profile.process_gen, config=acc_config)

        tracemalloc.start()
        t0 = time.perf_counter()
        receipt = intake.ingest_and_slice(records, batch_size=batch_size)
        latencies_ms: list[float] = []
        for mb in receipt.batches:
            b0 = time.perf_counter()
            scaled, _ = scaler.scale_batch(mb)
            arb = arbiter.arbitrate_samples(scaled)
            acc.accumulate_samples(scaled, arbitration=arb)
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
        acc.finalize_step()
        total_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies_ms.sort()
        p95_ms = latencies_ms[min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1)] if latencies_ms else 0.0
        return BenchmarkMetrics(pulp_count, batch_size, len(receipt.batches), total_ms, pulp_count / max(total_ms / 1000.0, 1e-9), p95_ms, peak_bytes / 1024.0)
