from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .canister_fold.service import CanisterFoldService
from .clay_ledger.contracts import LedgerConflictError
from .clay_ledger.service import ClayLedgerService
from .coil_arbiter.contracts import QuenchPolicy
from .coil_arbiter.service import CoilArbiterService
from .cryo_scale.contracts import ScalingProfile
from .cryo_scale.service import CryoScaleService
from .iron_verify.contracts import FaultReplaySummary
from .iron_verify.service import IronVerifyService
from .pulp_intake.contracts import ExcitationWindowSpec, PulpFeedRecord
from .pulp_intake.service import PulpIntakeService
from .whiteness_acc.contracts import AccumulatorConfig, GenerationMismatchError
from .whiteness_acc.service import WhitenessAccumulatorService


def _default_config_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "config"


def load_runtime_configs(config_dir: Path | None = None) -> tuple[ScalingProfile, QuenchPolicy, AccumulatorConfig, int]:
    base = config_dir or _default_config_dir()
    cryo_cfg = json.loads((base / "cryomag_spec.json").read_text(encoding="utf-8"))
    limits_cfg = json.loads((base / "pulp_limits.json").read_text(encoding="utf-8"))

    profile = ScalingProfile.from_config_dict(
        cryo_cfg,
        zero_var_eps=float(limits_cfg.get("zero_variance_eps", 1e-12)),
    )
    policy = QuenchPolicy.from_dict(limits_cfg)
    acc_cfg = AccumulatorConfig(
        dim=len(profile.feature_specs),
        ridge_alpha=float(cryo_cfg.get("ridge_alpha", 0.05)),
        learning_rate=float(cryo_cfg.get("learning_rate", 0.12)),
        max_grad_norm=float(cryo_cfg.get("max_grad_norm", 4.0)),
    )
    batch_size = int(cryo_cfg.get("micro_batch_size", 8))
    return profile, policy, acc_cfg, batch_size


class KaolinAlignmentPipeline:
    """End-to-end orchestrator connecting intake, scaling, folding, arbitration, accumulation, ledger, and verify."""

    def __init__(self, db_path: str = ":memory:", config_dir: Path | None = None) -> None:
        profile, policy, acc_cfg, batch_size = load_runtime_configs(config_dir)
        self._default_profile = profile
        self._acc_cfg = acc_cfg
        self._intake = PulpIntakeService(default_batch_size=batch_size)
        self._folder = CanisterFoldService()
        self._arbiter = CoilArbiterService(policy)
        self._ledger = ClayLedgerService(db_path=db_path)
        self._verifier = IronVerifyService()
        self._profiles: dict[str, ScalingProfile] = {profile.process_gen: profile}
        self._accumulators: dict[str, WhitenessAccumulatorService] = {}

        # Resume from the last confirmed live generation. An existing database always wins over
        # the config default, so a restart never silently re-activates a superseded generation.
        active_gen = self._ledger.get_active_process_gen()
        if active_gen is None:
            self._ledger.register_process_version(profile.process_gen, profile.profile_version, status="ACTIVE")
            self._ledger.activate_process_version(profile.process_gen, profile.profile_version)
            active_gen = profile.process_gen
        else:
            version = self._ledger.get_process_version(active_gen)
            self._profile_for(active_gen, None if version is None else version.profile_version)
            self._ledger.register_process_version(
                active_gen, self._profiles[active_gen].profile_version, status="ACTIVE"
            )
        self._accumulator_for(active_gen)
        self._accumulator = self._accumulators[active_gen]

        saved_rules = self._ledger.load_latest_rules()
        if saved_rules is not None:
            self._arbiter.update_policy(saved_rules)

    @property
    def active_process_gen(self) -> str:
        return self._accumulator.process_gen

    @property
    def _profile(self) -> ScalingProfile:
        return self._profiles[self.active_process_gen]

    def _profile_for(self, process_gen: str, profile_version: str | None = None) -> ScalingProfile:
        """Scaling profile for ``process_gen`` sharing the same feature contract/version lineage."""
        cached = self._profiles.get(process_gen)
        if cached is not None and (profile_version is None or cached.profile_version == profile_version):
            return cached
        base = self._default_profile if cached is None else cached
        built = ScalingProfile(
            profile_version=profile_version or base.profile_version,
            process_gen=process_gen,
            feature_specs=base.feature_specs,
            sentinels=base.sentinels,
            zero_var_eps=base.zero_var_eps,
            extreme_linear_cap=base.extreme_linear_cap,
            metadata=dict(base.metadata),
        )
        self._profiles[process_gen] = built
        return built

    def _accumulator_for(self, process_gen: str) -> WhitenessAccumulatorService:
        """Generation-locked accumulator seeded from that generation's own latest checkpoint."""
        cached = self._accumulators.get(process_gen)
        if cached is not None:
            return cached
        checkpoint = self._ledger.get_latest_checkpoint(process_gen)
        built = WhitenessAccumulatorService(
            process_gen,
            config=self._acc_cfg,
            initial_weights=None if checkpoint is None else checkpoint.weights,
        )
        self._accumulators[process_gen] = built
        return built

    def _set_active_generation(self, process_gen: str) -> None:
        """Switch the live in-process accumulator to the confirmed active generation."""
        self._accumulator = self._accumulator_for(process_gen)
        self._profile_for(process_gen)

    def _sync_active_generation(self) -> str:
        """Reconcile the in-process live generation with the ledger (another process may have switched)."""
        persisted = self._ledger.get_active_process_gen()
        if persisted is not None and persisted != self.active_process_gen:
            self._set_active_generation(persisted)
        return self.active_process_gen

    @property
    def ledger(self) -> ClayLedgerService:
        return self._ledger

    @property
    def policy(self) -> QuenchPolicy:
        return self._arbiter.policy

    def close(self) -> None:
        self._ledger.close()

    def __enter__(self) -> KaolinAlignmentPipeline:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def align_pulp_batch(
        self,
        batch_key: str,
        records: Sequence[PulpFeedRecord],
        process_gen: str | None = None,
        shard_id: str = "default",
        window: ExcitationWindowSpec | None = None,
        batch_size: int | None = None,
        expected_revision: int | None = None,
        expected_active_gen: str | None = None,
    ) -> dict[str, Any]:
        self._sync_active_generation()
        target_gen = process_gen or self.active_process_gen
        profile = self._profile_for(target_gen)
        # An unseen generation goes live immediately with its first batch (it must not wait for
        # old-generation back-reports). Any already-known generation -- live or already superseded
        # -- is book-kept into its own checkpoint chain only, so late or retracted older pulp
        # updates the old generation's weights while current-generation results stay identical.
        # Activation happens atomically with the commit below.
        scaler = CryoScaleService(profile)
        receipt = self._intake.ingest_and_slice(records, window=window, batch_size=batch_size)
        all_scaled = []
        sentinel_hits = 0
        nonfinite_hits = 0
        extreme_hits = 0
        for mb in receipt.batches:
            scaled, audit = scaler.scale_batch(mb)
            all_scaled.extend(scaled)
            sentinel_hits += audit.sentinel_hits
            nonfinite_hits += audit.nonfinite_hits
            extreme_hits += audit.extreme_compressed_hits

        arb = self._arbiter.arbitrate_samples(all_scaled)
        shard_agg = self._folder.fold_samples(
            all_scaled,
            process_gen=target_gen,
            dim=self._acc_cfg.dim,
            weight_overrides=arb.weight_overrides,
            shard_id=shard_id,
        )
        payload_hash = ClayLedgerService.compute_payload_hash(
            {
                "process_gen": target_gen,
                "shard_id": shard_id,
                "records": [rec.to_dict() for rec in sorted(records, key=lambda r: r.canonical_key())],
            }
        )
        solved = self._accumulator_for(target_gen)
        batch_receipt, checkpoint = self._ledger.commit_batch(
            batch_key=batch_key,
            process_gen=target_gen,
            shard_id=shard_id,
            payload_hash=payload_hash,
            shard_fold=shard_agg.state,
            recompute_weights=lambda st: solved.solve_ridge_from_fold(st, step_count=st.active_count),
            expected_revision=expected_revision,
            metadata={
                "isolated_count": arb.isolated_count,
                "refractory_preserved": arb.refractory_preserved_count,
                "profile_version": profile.profile_version,
            },
            promote_if_unknown=True,
            expected_active_gen=expected_active_gen if expected_active_gen is not None else self.active_process_gen,
        )
        if checkpoint.metadata.get("generation_promoted"):
            self._set_active_generation(target_gen)
        active_gen = self.active_process_gen
        if target_gen == active_gen:
            # Keep the live accumulator exactly in sync with the confirmed checkpoint; a
            # superseded generation's late batch never mutates this object.
            self._accumulator.set_weights(checkpoint.weights)
            active_checkpoint = checkpoint
        else:
            active_checkpoint = self._ledger.get_latest_checkpoint(active_gen)
        recon = self._verifier.reconcile_residuals(all_scaled, arb, checkpoint.weights)

        return {
            "batch_receipt": batch_receipt.to_dict(),
            "checkpoint": checkpoint.to_dict(),
            "active_process_gen": active_gen,
            "checkpoint_is_active": target_gen == active_gen,
            "active_checkpoint": None if active_checkpoint is None else active_checkpoint.to_dict(),
            "intake": {
                "total_received": receipt.total_received,
                "accepted_active": receipt.accepted_active,
                "padded_masked": receipt.padded_masked,
                "window_clipped": receipt.window_clipped,
                "canister_distribution": receipt.canister_distribution,
            },
            "scaling": {
                "profile_version": scaler.profile.profile_version,
                "sentinel_hits": sentinel_hits,
                "nonfinite_hits": nonfinite_hits,
                "extreme_compressed_hits": extreme_hits,
            },
            "arbitration": {
                "accepted_count": arb.accepted_count,
                "refractory_preserved_count": arb.refractory_preserved_count,
                "isolated_count": arb.isolated_count,
                "padding_count": arb.padding_count,
                "isolated_canisters": list(arb.isolated_canisters),
            },
            "reconciliation": recon.to_dict(),
        }

    def retract_shard(self, batch_key: str, reason: str) -> dict[str, Any]:
        self._sync_active_generation()
        result = self._ledger.retract_shard(
            batch_key=batch_key,
            reason=reason,
            recompute_weights=lambda st: self._accumulator_for(st.process_gen).solve_ridge_from_fold(
                st, step_count=st.active_count
            ),
            dim=self._acc_cfg.dim,
        )
        if result.process_gen == self.active_process_gen:
            self._accumulator.set_weights(result.checkpoint.weights)
        return result.to_dict()

    def update_rules(self, updates: dict[str, Any], updated_by: str = "operator") -> dict[str, Any]:
        updated = self._arbiter.update_policy(updates)
        persisted = self._ledger.save_rule_update(updated.to_dict(), updated_by=updated_by)
        return persisted

    def ledger_status(self, process_gen: str | None = None) -> dict[str, Any]:
        self._sync_active_generation()
        active_gen = self.active_process_gen
        latest = self._ledger.get_latest_checkpoint(active_gen)
        target_gen = process_gen or active_gen
        generation_checkpoint = (
            latest if target_gen == active_gen else self._ledger.get_latest_checkpoint(target_gen)
        )
        receipts = self._ledger.list_receipts(process_gen=target_gen, limit=20)
        return {
            "db_path": self._ledger.db_path,
            "journal_mode": self._ledger.journal_mode(),
            "active_process_gen": active_gen,
            "profile_version": self._profile.profile_version,
            "process_versions": [row.to_dict() for row in self._ledger.list_process_versions()],
            "latest_checkpoint": None if latest is None else latest.to_dict(),
            "generation_checkpoint": None if generation_checkpoint is None else generation_checkpoint.to_dict(),
            "recent_receipts": [r.to_dict() for r in receipts],
            "policy": self._arbiter.policy.to_dict(),
        }

    def run_demo(self) -> dict[str, Any]:
        records = self._verifier.generate_synthetic_pulps(48, process_gen=self._profile.process_gen, include_faults=True)
        aligned = self.align_pulp_batch(batch_key="demo-batch-001", records=records, shard_id="line-04")
        equiv = self._verifier.verify_five_mode_equivalence(
            records=records,
            profile=self._profile,
            policy=self._arbiter.policy,
            acc_config=self._acc_cfg,
            micro_batch_size=5,
        )
        return {
            "alignment": aligned,
            "five_mode_equivalence": equiv.to_dict(),
        }

    def run_bench(self, pulp_count: int = 600, batch_size: int = 8) -> dict[str, Any]:
        metrics = self._verifier.run_benchmark(
            pulp_count=pulp_count,
            batch_size=batch_size,
            profile=self._profile,
            policy=self._arbiter.policy,
            acc_config=self._acc_cfg,
        )
        return metrics.to_dict()

    def run_fault_replay(self) -> FaultReplaySummary:
        scenarios: dict[str, dict[str, Any]] = {}

        # 1. Large-offset variance stability (1e9 + exact binary delta).
        offset_vals = [1e9 + 0.015625, 1e9 + 0.03125, 1e9 + 0.046875, 1e9 + 0.0625]
        mean_v, var_v = self._folder.anchored_offset_moments(offset_vals)
        expected_var = 5.0 / 16384.0
        scenarios["large_offset_moments"] = {
            "passed": abs(var_v - expected_var) < 1e-12,
            "mean": mean_v,
            "variance": var_v,
            "expected_variance": expected_var,
        }

        # 2. Five-mode equivalence with faults & padding slots.
        sample_recs = self._verifier.generate_synthetic_pulps(40, process_gen=self._profile.process_gen, include_faults=True)
        equiv = self._verifier.verify_five_mode_equivalence(
            sample_recs, self._profile, self._arbiter.policy, self._acc_cfg, micro_batch_size=6
        )
        scenarios["five_mode_equivalence"] = {
            "passed": equiv.all_modes_aligned and equiv.exact_fold_match,
            "max_ridge_weight_diff": equiv.max_ridge_weight_diff,
            "max_grad_weight_diff": equiv.max_grad_weight_diff,
        }

        # 3. Cross-generation isolation.
        acc = WhitenessAccumulatorService(self._profile.process_gen, config=self._acc_cfg)
        cross_gen_blocked = False
        try:
            foreign = self._verifier.generate_synthetic_pulps(4, process_gen="cryo-gen-2027x")
            foreign_profile = ScalingProfile(
                profile_version=self._profile.profile_version,
                process_gen="cryo-gen-2027x",
                feature_specs=self._profile.feature_specs,
            )
            f_scaler = CryoScaleService(foreign_profile)
            f_scaled = [f_scaler.scale_record(r)[0] for r in foreign]
            acc.accumulate_samples(f_scaled)
        except GenerationMismatchError:
            cross_gen_blocked = True
        scenarios["cross_generation_guard"] = {"passed": cross_gen_blocked}

        # 4. Duplicate batch idempotency + late shard retraction rollback.
        shard_a = self._verifier.generate_synthetic_pulps(16, process_gen=self._profile.process_gen, seed=101)
        shard_b = self._verifier.generate_synthetic_pulps(12, process_gen=self._profile.process_gen, seed=202)
        res_a = self.align_pulp_batch("fault-shard-a", shard_a, shard_id="CAN-A1")
        w_after_a = res_a["checkpoint"]["weights"]["coefficients"]
        replay_a = self.align_pulp_batch("fault-shard-a", shard_a, shard_id="CAN-A1")
        self.align_pulp_batch("fault-shard-b", shard_b, shard_id="CAN-B1")
        retracted = self.retract_shard("fault-shard-b", reason="late_lab_retest_failed")
        w_after_retract = retracted["checkpoint"]["weights"]["coefficients"]
        rollback_diff = max(abs(a - b) for a, b in zip(w_after_a, w_after_retract))

        stale_blocked = False
        try:
            self.align_pulp_batch("fault-shard-c", shard_b, shard_id="CAN-B2", expected_revision=0)
        except LedgerConflictError:
            stale_blocked = True

        scenarios["ledger_idempotency_and_rollback"] = {
            "passed": replay_a["batch_receipt"]["idempotent_replay"] and rollback_diff < 1e-12 and stale_blocked,
            "idempotent_replay": replay_a["batch_receipt"]["idempotent_replay"],
            "rollback_max_diff": rollback_diff,
            "optimistic_lock_blocked": stale_blocked,
        }

        all_passed = all(item["passed"] for item in scenarios.values())
        return FaultReplaySummary(scenarios=scenarios, all_passed=all_passed)
