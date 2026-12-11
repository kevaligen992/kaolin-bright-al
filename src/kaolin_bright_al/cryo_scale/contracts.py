from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class ScalingVersionError(ValueError):
    """Raised when scaling profile version or process generation mismatches."""


@dataclass(frozen=True)
class CryoFeatureSpec:
    name: str
    center: float
    scale: float
    min_valid: float
    max_valid: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScalingProfile:
    profile_version: str
    process_gen: str
    feature_specs: tuple[CryoFeatureSpec, ...]
    sentinels: tuple[float, ...] = (-999.0, -9999.0, 999999.0)
    zero_var_eps: float = 1e-12
    extreme_linear_cap: float = 1e6
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.feature_specs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_version": self.profile_version,
            "process_gen": self.process_gen,
            "feature_specs": [s.to_dict() for s in self.feature_specs],
            "sentinels": list(self.sentinels),
            "zero_var_eps": self.zero_var_eps,
            "extreme_linear_cap": self.extreme_linear_cap,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_config_dict(cls, cfg: dict[str, Any], zero_var_eps: float = 1e-12) -> ScalingProfile:
        stats = cfg["feature_stats"]
        specs = tuple(
            CryoFeatureSpec(
                name=name,
                center=float(stats[name]["center"]),
                scale=float(stats[name]["scale"]),
                min_valid=float(stats[name]["min_valid"]),
                max_valid=float(stats[name]["max_valid"]),
            )
            for name in cfg["feature_order"]
        )
        return cls(
            profile_version=str(cfg["profile_version"]),
            process_gen=str(cfg["default_process_gen"]),
            feature_specs=specs,
            sentinels=tuple(float(v) for v in cfg.get("sentinels", (-999.0, -9999.0, 999999.0))),
            zero_var_eps=float(zero_var_eps),
            metadata={"plant_code": str(cfg.get("plant_code", ""))},
        )


@dataclass(frozen=True)
class ScaledPulpSample:
    feed_id: str
    cycle_id: str
    canister_id: str
    sample_seq: int
    process_gen: str
    profile_version: str
    scaled_features: tuple[float, ...]
    feature_mask: tuple[bool, ...]
    raw_features: dict[str, float]
    raw_whiteness_iso: float
    delta_whiteness_iso: float
    base_weight: float
    quench_flag: bool
    is_active: bool
    extreme_scaled_dims: tuple[str, ...] = ()
    sentinel_dims: tuple[str, ...] = ()

    def canonical_key(self) -> tuple[str, str, int, str]:
        return (self.cycle_id, self.canister_id, self.sample_seq, self.feed_id)

    @property
    def has_corrupted_feature(self) -> bool:
        return not all(self.feature_mask)


@dataclass(frozen=True)
class ScalingAudit:
    profile_version: str
    process_gen: str
    total_samples: int
    active_samples: int
    sentinel_hits: int
    nonfinite_hits: int
    extreme_compressed_hits: int
    zero_var_features: tuple[str, ...]
    max_scaled_norm: float
