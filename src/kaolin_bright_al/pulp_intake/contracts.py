from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class IntakeError(ValueError):
    """Raised when pulp feed payload or excitation window bounds are invalid."""


@dataclass(frozen=True)
class ExcitationWindowSpec:
    window_start_ms: int
    window_end_ms: int
    cycle_label: str = ""

    def __post_init__(self) -> None:
        if self.window_end_ms <= self.window_start_ms:
            raise IntakeError(f"Window end ({self.window_end_ms}) must exceed start ({self.window_start_ms})")

    def contains(self, timestamp_ms: int) -> bool:
        return self.window_start_ms <= timestamp_ms < self.window_end_ms

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PulpFeedRecord:
    feed_id: str
    cycle_id: str
    canister_id: str
    sample_seq: int
    timestamp_ms: int
    process_gen: str
    bg_tesla: float
    slurry_velocity_mps: float
    solids_pct: float
    dispersant_ph: float
    fe2o3_ppm: float
    raw_whiteness_iso: float
    delta_whiteness_iso: float
    sample_weight: float = 1.0
    is_padding: bool = False
    quench_flag: bool = False
    extra_meta: dict[str, Any] = field(default_factory=dict)

    REQUIRED_FIELDS = (
        "feed_id", "cycle_id", "canister_id", "sample_seq", "timestamp_ms", "process_gen",
        "bg_tesla", "slurry_velocity_mps", "solids_pct", "dispersant_ph", "fe2o3_ppm",
        "raw_whiteness_iso", "delta_whiteness_iso",
    )

    def canonical_key(self) -> tuple[str, str, int, str]:
        return (self.cycle_id, self.canister_id, self.sample_seq, self.feed_id)

    def raw_feature_map(self) -> dict[str, float]:
        return {
            "bg_tesla": self.bg_tesla,
            "slurry_velocity_mps": self.slurry_velocity_mps,
            "solids_pct": self.solids_pct,
            "dispersant_ph": self.dispersant_ph,
            "fe2o3_ppm": self.fe2o3_ppm,
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("extra_meta", None)
        return data

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PulpFeedRecord:
        missing = [k for k in cls.REQUIRED_FIELDS if k not in payload]
        if missing:
            raise IntakeError(f"Missing required pulp fields: {', '.join(missing)}")
        return cls(
            feed_id=str(payload["feed_id"]),
            cycle_id=str(payload["cycle_id"]),
            canister_id=str(payload["canister_id"]),
            sample_seq=int(payload["sample_seq"]),
            timestamp_ms=int(payload["timestamp_ms"]),
            process_gen=str(payload["process_gen"]),
            bg_tesla=float(payload["bg_tesla"]),
            slurry_velocity_mps=float(payload["slurry_velocity_mps"]),
            solids_pct=float(payload["solids_pct"]),
            dispersant_ph=float(payload["dispersant_ph"]),
            fe2o3_ppm=float(payload["fe2o3_ppm"]),
            raw_whiteness_iso=float(payload["raw_whiteness_iso"]),
            delta_whiteness_iso=float(payload["delta_whiteness_iso"]),
            sample_weight=float(payload.get("sample_weight", 1.0)),
            is_padding=bool(payload.get("is_padding", False)),
            quench_flag=bool(payload.get("quench_flag", False)),
            extra_meta=dict(payload.get("extra_meta") or {}),
        )


@dataclass(frozen=True)
class CanisterMicroBatch:
    batch_index: int
    records: tuple[PulpFeedRecord, ...]
    active_mask: tuple[bool, ...]
    canister_ids: tuple[str, ...]

    @property
    def active_count(self) -> int:
        return sum(1 for flag in self.active_mask if flag)

    @property
    def padded_count(self) -> int:
        return sum(1 for flag in self.active_mask if not flag)

    def active_records(self) -> tuple[PulpFeedRecord, ...]:
        return tuple(rec for rec, flag in zip(self.records, self.active_mask) if flag)


@dataclass(frozen=True)
class IntakeReceipt:
    total_received: int
    accepted_active: int
    padded_masked: int
    window_clipped: int
    duplicate_feeds_dropped: int
    batches: tuple[CanisterMicroBatch, ...]
    canister_distribution: dict[str, int]
