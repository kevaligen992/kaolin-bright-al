from __future__ import annotations

import math
from typing import Iterable, Sequence

from kaolin_bright_al.pulp_intake.contracts import CanisterMicroBatch, PulpFeedRecord

from .contracts import CryoFeatureSpec, ScaledPulpSample, ScalingAudit, ScalingProfile, ScalingVersionError


class CryoScaleService:
    """Versioned superconducting-separator feature scaler with sentinel, zero-var, and extreme-scale guards."""

    def __init__(self, profile: ScalingProfile) -> None:
        self._profile = profile

    @property
    def profile(self) -> ScalingProfile:
        return self._profile

    def switch_profile(self, new_profile: ScalingProfile) -> None:
        self._profile = new_profile

    def _is_sentinel(self, value: float) -> bool:
        return any(abs(value - s) <= max(1e-9, abs(s) * 1e-12) for s in self._profile.sentinels)

    def safe_l2_norm(self, values: Sequence[float]) -> float:
        """Overflow- and underflow-safe Euclidean norm using max-magnitude factoring."""
        finite_abs = [abs(v) for v in values if math.isfinite(v) and v != 0.0]
        if not finite_abs:
            return 0.0
        peak = max(finite_abs)
        return peak * math.sqrt(sum((v / peak) * (v / peak) for v in finite_abs))

    def _scale_scalar(self, raw_value: float, spec: CryoFeatureSpec) -> tuple[float, bool, bool, bool, bool]:
        if not math.isfinite(raw_value):
            return 0.0, False, False, True, False
        if self._is_sentinel(raw_value):
            return 0.0, False, True, False, False
        if not math.isfinite(spec.scale) or abs(spec.scale) <= self._profile.zero_var_eps:
            return 0.0, True, False, False, False

        abs_raw = abs(raw_value)
        cap = self._profile.extreme_linear_cap
        if abs_raw > cap * max(1.0, abs(spec.scale)) or abs_raw > 1e30:
            sign = 1.0 if raw_value >= 0.0 else -1.0
            compressed = sign * (math.log10(abs_raw) - math.log10(max(1.0, abs(spec.scale))))
            return max(-50.0, min(50.0, compressed)), True, False, False, True

        diff = raw_value - spec.center
        if 0.0 < abs(diff) < 1e-100:
            return (diff * 1e100) / (spec.scale * 1e100), True, False, False, True

        z = diff / spec.scale
        if not math.isfinite(z):
            return (50.0 if diff >= 0.0 else -50.0), True, False, False, True
        if abs(z) > cap:
            sign = 1.0 if z >= 0.0 else -1.0
            return sign * (math.log1p(abs(z) / cap) + math.log10(cap)), True, False, False, True
        return z, True, False, False, False

    def scale_record(
        self,
        record: PulpFeedRecord,
        is_active: bool = True,
        expected_version: str | None = None,
    ) -> tuple[ScaledPulpSample, int, int, int]:
        if expected_version is not None and expected_version != self._profile.profile_version:
            raise ScalingVersionError(
                f"Profile version mismatch: expected {expected_version}, active {self._profile.profile_version}"
            )
        if is_active and record.process_gen != self._profile.process_gen:
            raise ScalingVersionError(
                f"Generation mismatch for {record.feed_id}: record={record.process_gen}, profile={self._profile.process_gen}"
            )

        raw_map = record.raw_feature_map()
        scaled_vals: list[float] = []
        masks: list[bool] = []
        extreme_dims: list[str] = []
        sentinel_dims: list[str] = []
        sentinel_hits = nonfinite_hits = extreme_hits = 0

        for spec in self._profile.feature_specs:
            s_val, valid, is_sent, is_nf, is_ext = self._scale_scalar(raw_map[spec.name], spec)
            scaled_vals.append(s_val)
            masks.append(valid)
            if is_sent:
                sentinel_hits += 1
                sentinel_dims.append(spec.name)
            if is_nf:
                nonfinite_hits += 1
                sentinel_dims.append(spec.name)
            if is_ext:
                extreme_hits += 1
                extreme_dims.append(spec.name)

        sample = ScaledPulpSample(
            feed_id=record.feed_id, cycle_id=record.cycle_id, canister_id=record.canister_id,
            sample_seq=record.sample_seq, process_gen=record.process_gen,
            profile_version=self._profile.profile_version, scaled_features=tuple(scaled_vals),
            feature_mask=tuple(masks), raw_features=raw_map, raw_whiteness_iso=record.raw_whiteness_iso,
            delta_whiteness_iso=record.delta_whiteness_iso, base_weight=record.sample_weight if is_active else 0.0,
            quench_flag=record.quench_flag, is_active=is_active,
            extreme_scaled_dims=tuple(extreme_dims), sentinel_dims=tuple(sentinel_dims),
        )
        return sample, sentinel_hits, nonfinite_hits, extreme_hits

    def scale_batch(
        self,
        batch: CanisterMicroBatch,
        expected_version: str | None = None,
    ) -> tuple[tuple[ScaledPulpSample, ...], ScalingAudit]:
        samples: list[ScaledPulpSample] = []
        total_sent = total_nf = total_ext = active_count = 0
        max_norm = 0.0
        for rec, active in zip(batch.records, batch.active_mask):
            sample, s_hits, nf_hits, ext_hits = self.scale_record(rec, is_active=active, expected_version=expected_version)
            samples.append(sample)
            if active:
                active_count += 1
                total_sent += s_hits
                total_nf += nf_hits
                total_ext += ext_hits
                max_norm = max(max_norm, self.safe_l2_norm(sample.scaled_features))

        zero_vars = tuple(
            spec.name for spec in self._profile.feature_specs
            if not math.isfinite(spec.scale) or abs(spec.scale) <= self._profile.zero_var_eps
        )
        audit = ScalingAudit(
            self._profile.profile_version, self._profile.process_gen, len(samples),
            active_count, total_sent, total_nf, total_ext, zero_vars, max_norm,
        )
        return tuple(samples), audit

    def fit_profile_from_records(
        self,
        records: Iterable[PulpFeedRecord],
        profile_version: str,
        process_gen: str,
    ) -> ScalingProfile:
        active = [r for r in records if not r.is_padding and math.isfinite(r.sample_weight) and r.sample_weight > 0.0]
        new_specs: list[CryoFeatureSpec] = []
        for spec in self._profile.feature_specs:
            vals = [
                r.raw_feature_map()[spec.name] for r in active
                if math.isfinite(r.raw_feature_map()[spec.name]) and not self._is_sentinel(r.raw_feature_map()[spec.name])
            ]
            if not vals:
                new_specs.append(CryoFeatureSpec(spec.name, spec.center, 0.0, spec.min_valid, spec.max_valid))
                continue
            anchor = vals[0]
            shifted = [v - anchor for v in vals]
            mean_shift = math.fsum(shifted) / len(vals)
            var_val = math.fsum((s - mean_shift) * (s - mean_shift) for s in shifted) / len(vals)
            std_val = math.sqrt(var_val) if var_val > 0.0 else 0.0
            scale = 0.0 if std_val <= self._profile.zero_var_eps else std_val
            new_specs.append(CryoFeatureSpec(spec.name, anchor + mean_shift, scale, spec.min_valid, spec.max_valid))
        return ScalingProfile(
            profile_version=profile_version, process_gen=process_gen, feature_specs=tuple(new_specs),
            sentinels=self._profile.sentinels, zero_var_eps=self._profile.zero_var_eps,
            extreme_linear_cap=self._profile.extreme_linear_cap, metadata=dict(self._profile.metadata),
        )
