from __future__ import annotations

import math
from typing import Iterable

from kaolin_bright_al.cryo_scale.contracts import ScaledPulpSample

from .contracts import (
    ArbitrationReport,
    ArbitrationStatus,
    QuenchPolicy,
    SampleArbitration,
)


class CoilArbiterService:
    """Arbitrates superconducting quench faults, whiteness-meter spikes, and high-iron refractory long-tail ore."""

    PHYSICAL_BOUNDS = {
        "slurry_velocity_mps": (0.05, 12.0),
        "solids_pct": (5.0, 65.0),
        "dispersant_ph": (2.0, 12.5),
        "fe2o3_ppm": (0.0, 80000.0),
    }

    def __init__(self, policy: QuenchPolicy | None = None) -> None:
        self._policy = policy or QuenchPolicy()

    @property
    def policy(self) -> QuenchPolicy:
        return self._policy

    def update_policy(self, updates: dict[str, float]) -> QuenchPolicy:
        self._policy = self._policy.with_updates(updates)
        return self._policy

    def _physical_bound_breach(self, sample: ScaledPulpSample) -> str | None:
        raw = sample.raw_features
        bg = raw.get("bg_tesla", 0.0)
        if not math.isfinite(bg) or bg < 0.0 or bg > self._policy.max_tesla:
            return f"bg_tesla={bg} out of physical bounds [0.0, {self._policy.max_tesla}]"
        for name, (low, high) in self.PHYSICAL_BOUNDS.items():
            val = raw.get(name, 0.0)
            if not math.isfinite(val) or val < low or val > high:
                return f"{name}={val} out of physical bounds [{low}, {high}]"
        return None

    def arbitrate_sample(self, sample: ScaledPulpSample) -> SampleArbitration:
        if not sample.is_active or sample.base_weight <= 0.0:
            return SampleArbitration(
                feed_id=sample.feed_id,
                canister_id=sample.canister_id,
                status=ArbitrationStatus.PADDING_IGNORED,
                original_weight=sample.base_weight,
                effective_weight=0.0,
                reason="inactive_or_padding_slot",
            )

        if sample.has_corrupted_feature or not math.isfinite(sample.delta_whiteness_iso):
            return SampleArbitration(
                feed_id=sample.feed_id,
                canister_id=sample.canister_id,
                status=ArbitrationStatus.SENSOR_CORRUPTED,
                original_weight=sample.base_weight,
                effective_weight=0.0,
                reason="sentinel_or_nonfinite_sensor",
            )

        bg_tesla = sample.raw_features.get("bg_tesla", 0.0)
        if sample.quench_flag or bg_tesla < self._policy.min_active_tesla:
            down_w = max(0.0, sample.base_weight * self._policy.quench_downweight)
            return SampleArbitration(
                feed_id=sample.feed_id,
                canister_id=sample.canister_id,
                status=ArbitrationStatus.QUENCH_ISOLATED,
                original_weight=sample.base_weight,
                effective_weight=down_w,
                reason=f"superconducting_quench(flag={sample.quench_flag}, bg_tesla={bg_tesla:.3f})",
            )

        delta_iso = sample.delta_whiteness_iso
        if (
            delta_iso < self._policy.min_delta_whiteness
            or delta_iso > self._policy.max_delta_whiteness
            or abs(delta_iso) > self._policy.spike_iso_jump
        ):
            return SampleArbitration(
                feed_id=sample.feed_id,
                canister_id=sample.canister_id,
                status=ArbitrationStatus.BOUND_ISOLATED,
                original_weight=sample.base_weight,
                effective_weight=0.0,
                reason=f"whiteness_meter_spike(delta_iso={delta_iso:.3f})",
            )

        breach = self._physical_bound_breach(sample)
        if breach is not None:
            return SampleArbitration(
                feed_id=sample.feed_id,
                canister_id=sample.canister_id,
                status=ArbitrationStatus.BOUND_ISOLATED,
                original_weight=sample.base_weight,
                effective_weight=0.0,
                reason=breach,
            )

        fe2o3_ppm = sample.raw_features.get("fe2o3_ppm", 0.0)
        is_refractory = fe2o3_ppm >= self._policy.refractory_fe2o3_threshold_ppm
        if is_refractory and delta_iso <= self._policy.refractory_max_delta_whiteness:
            # High-iron refractory kaolin tail: preserve bounded positive weight instead of clipping out.
            excess_ratio = max(0.0, (fe2o3_ppm - self._policy.refractory_fe2o3_threshold_ppm) / 30000.0)
            taper = max(self._policy.refractory_min_weight, 1.0 / (1.0 + 0.5 * excess_ratio))
            preserved_w = sample.base_weight * min(1.0, taper)
            return SampleArbitration(
                feed_id=sample.feed_id,
                canister_id=sample.canister_id,
                status=ArbitrationStatus.REFRACTORY_PRESERVED,
                original_weight=sample.base_weight,
                effective_weight=preserved_w,
                reason=f"high_iron_refractory_tail(fe2o3_ppm={fe2o3_ppm:.1f})",
                is_refractory_tail=True,
            )

        max_z = max((abs(v) for v in sample.scaled_features), default=0.0)
        if max_z > self._policy.quench_z_threshold:
            down_w = max(0.0, sample.base_weight * self._policy.quench_downweight)
            return SampleArbitration(
                feed_id=sample.feed_id,
                canister_id=sample.canister_id,
                status=ArbitrationStatus.SPIKE_DOWNWEIGHTED,
                original_weight=sample.base_weight,
                effective_weight=down_w,
                reason=f"feature_z_outlier(max_z={max_z:.2f})",
            )

        return SampleArbitration(
            feed_id=sample.feed_id,
            canister_id=sample.canister_id,
            status=ArbitrationStatus.ACCEPTED,
            original_weight=sample.base_weight,
            effective_weight=sample.base_weight,
            reason="nominal_operating_window",
        )

    def arbitrate_samples(self, samples: Iterable[ScaledPulpSample]) -> ArbitrationReport:
        ordered = sorted(samples, key=lambda item: item.canonical_key())
        decisions: list[SampleArbitration] = []
        overrides: dict[str, float] = {}
        accepted = 0
        refractory = 0
        isolated = 0
        padding = 0
        isolated_canisters: set[str] = set()

        for sample in ordered:
            dec = self.arbitrate_sample(sample)
            decisions.append(dec)
            overrides[sample.feed_id] = dec.effective_weight
            if dec.status == ArbitrationStatus.ACCEPTED:
                accepted += 1
            elif dec.status == ArbitrationStatus.REFRACTORY_PRESERVED:
                refractory += 1
            elif dec.status == ArbitrationStatus.PADDING_IGNORED:
                padding += 1
            else:
                isolated += 1
                isolated_canisters.add(sample.canister_id)

        return ArbitrationReport(
            total_evaluated=len(decisions),
            accepted_count=accepted,
            refractory_preserved_count=refractory,
            isolated_count=isolated,
            padding_count=padding,
            isolated_canisters=tuple(sorted(isolated_canisters)),
            decisions=tuple(decisions),
            weight_overrides=overrides,
        )
