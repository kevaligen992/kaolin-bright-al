from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ArbitrationStatus(str, Enum):
    ACCEPTED = "accepted"
    REFRACTORY_PRESERVED = "refractory_preserved"
    QUENCH_ISOLATED = "quench_isolated"
    SPIKE_DOWNWEIGHTED = "spike_downweighted"
    BOUND_ISOLATED = "bound_isolated"
    SENSOR_CORRUPTED = "sensor_corrupted"
    PADDING_IGNORED = "padding_ignored"


@dataclass(frozen=True)
class QuenchPolicy:
    min_active_tesla: float = 0.35
    max_tesla: float = 6.5
    min_delta_whiteness: float = -12.0
    max_delta_whiteness: float = 35.0
    quench_z_threshold: float = 5.5
    quench_downweight: float = 0.0
    refractory_fe2o3_threshold_ppm: float = 14000.0
    refractory_min_weight: float = 0.35
    refractory_max_delta_whiteness: float = 28.0
    spike_iso_jump: float = 32.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_active_tesla": self.min_active_tesla,
            "max_tesla": self.max_tesla,
            "min_delta_whiteness": self.min_delta_whiteness,
            "max_delta_whiteness": self.max_delta_whiteness,
            "quench_z_threshold": self.quench_z_threshold,
            "quench_downweight": self.quench_downweight,
            "refractory_fe2o3_threshold_ppm": self.refractory_fe2o3_threshold_ppm,
            "refractory_min_weight": self.refractory_min_weight,
            "refractory_max_delta_whiteness": self.refractory_max_delta_whiteness,
            "spike_iso_jump": self.spike_iso_jump,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuenchPolicy:
        return cls(
            min_active_tesla=float(data.get("min_active_tesla", 0.35)),
            max_tesla=float(data.get("max_tesla", 6.5)),
            min_delta_whiteness=float(data.get("min_delta_whiteness", -12.0)),
            max_delta_whiteness=float(data.get("max_delta_whiteness", 35.0)),
            quench_z_threshold=float(data.get("quench_z_threshold", 5.5)),
            quench_downweight=float(data.get("quench_downweight", 0.0)),
            refractory_fe2o3_threshold_ppm=float(data.get("refractory_fe2o3_threshold_ppm", 14000.0)),
            refractory_min_weight=float(data.get("refractory_min_weight", 0.35)),
            refractory_max_delta_whiteness=float(data.get("refractory_max_delta_whiteness", 28.0)),
            spike_iso_jump=float(data.get("spike_iso_jump", 32.0)),
            metadata=dict(data.get("metadata") or {}),
        )

    def with_updates(self, updates: dict[str, Any]) -> QuenchPolicy:
        merged = self.to_dict()
        for key, value in updates.items():
            if key in merged and key != "metadata":
                merged[key] = float(value)
        if "metadata" in updates and isinstance(updates["metadata"], dict):
            merged["metadata"].update(updates["metadata"])
        return QuenchPolicy.from_dict(merged)


@dataclass(frozen=True)
class SampleArbitration:
    feed_id: str
    canister_id: str
    status: ArbitrationStatus
    original_weight: float
    effective_weight: float
    reason: str
    is_refractory_tail: bool = False


@dataclass(frozen=True)
class ArbitrationReport:
    total_evaluated: int
    accepted_count: int
    refractory_preserved_count: int
    isolated_count: int
    padding_count: int
    isolated_canisters: tuple[str, ...]
    decisions: tuple[SampleArbitration, ...]
    weight_overrides: dict[str, float]
