from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ResidualReconciliation:
    total_records: int
    effective_samples: int
    isolated_samples: int
    padding_samples: int
    refractory_preserved: int
    count_conserved: bool
    mean_raw_whiteness_iso: float
    mean_actual_delta_iso: float
    mean_predicted_delta_iso: float
    mean_post_whiteness_iso: float
    weighted_mae: float
    weighted_rmse: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_records": self.total_records,
            "effective_samples": self.effective_samples,
            "isolated_samples": self.isolated_samples,
            "padding_samples": self.padding_samples,
            "refractory_preserved": self.refractory_preserved,
            "count_conserved": self.count_conserved,
            "mean_raw_whiteness_iso": round(self.mean_raw_whiteness_iso, 6),
            "mean_actual_delta_iso": round(self.mean_actual_delta_iso, 6),
            "mean_predicted_delta_iso": round(self.mean_predicted_delta_iso, 6),
            "mean_post_whiteness_iso": round(self.mean_post_whiteness_iso, 6),
            "weighted_mae": round(self.weighted_mae, 6),
            "weighted_rmse": round(self.weighted_rmse, 6),
        }


@dataclass(frozen=True)
class FiveModeEquivalenceReport:
    modes_checked: tuple[str, ...]
    sample_count: int
    max_grad_weight_diff: float
    max_ridge_weight_diff: float
    max_stat_diff: float
    exact_fold_match: bool
    abs_tol: float
    all_modes_aligned: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "modes_checked": list(self.modes_checked),
            "sample_count": self.sample_count,
            "max_grad_weight_diff": self.max_grad_weight_diff,
            "max_ridge_weight_diff": self.max_ridge_weight_diff,
            "max_stat_diff": self.max_stat_diff,
            "exact_fold_match": self.exact_fold_match,
            "abs_tol": self.abs_tol,
            "all_modes_aligned": self.all_modes_aligned,
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    pulp_count: int
    batch_size: int
    batch_count: int
    total_ms: float
    throughput_pulps_per_sec: float
    p95_ms: float
    peak_kb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pulp_count": self.pulp_count,
            "batch_size": self.batch_size,
            "batch_count": self.batch_count,
            "total_ms": round(self.total_ms, 3),
            "throughput_pulps_per_sec": round(self.throughput_pulps_per_sec, 2),
            "p95_ms": round(self.p95_ms, 4),
            "peak_kb": round(self.peak_kb, 2),
        }


@dataclass(frozen=True)
class FaultReplaySummary:
    scenarios: dict[str, dict[str, Any]]
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "scenarios": self.scenarios,
        }
