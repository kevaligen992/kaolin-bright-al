from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any


class FoldInvariantError(ValueError):
    """Raised when canister fold dimensions, generations, or subtraction bounds are invalid."""


def _frac_to_str(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _str_to_frac(text: str) -> Fraction:
    return Fraction(text)


@dataclass(frozen=True)
class CanisterFoldState:
    dim: int
    process_gen: str
    active_count: int
    weight_sum: Fraction
    weighted_x: tuple[Fraction, ...]
    weighted_y: Fraction
    xtx: tuple[tuple[Fraction, ...], ...]
    xty: tuple[Fraction, ...]
    weighted_yy: Fraction

    @classmethod
    def empty(cls, dim: int, process_gen: str) -> CanisterFoldState:
        if dim <= 0:
            raise FoldInvariantError("Feature dimension must be positive")
        zero = Fraction(0)
        zeros = tuple(zero for _ in range(dim))
        matrix = tuple(tuple(zero for _ in range(dim)) for _ in range(dim))
        return cls(
            dim=dim,
            process_gen=process_gen,
            active_count=0,
            weight_sum=zero,
            weighted_x=zeros,
            weighted_y=zero,
            xtx=matrix,
            xty=zeros,
            weighted_yy=zero,
        )

    def mean_features(self) -> tuple[float, ...]:
        if self.weight_sum <= 0:
            return tuple(0.0 for _ in range(self.dim))
        return tuple(float(v / self.weight_sum) for v in self.weighted_x)

    def mean_target(self) -> float:
        if self.weight_sum <= 0:
            return 0.0
        return float(self.weighted_y / self.weight_sum)

    def feature_variances(self) -> tuple[float, ...]:
        if self.weight_sum <= 0:
            return tuple(0.0 for _ in range(self.dim))
        out: list[float] = []
        w = self.weight_sum
        for idx in range(self.dim):
            mu = self.weighted_x[idx] / w
            var = (self.xtx[idx][idx] / w) - (mu * mu)
            out.append(max(0.0, float(var)))
        return tuple(out)

    def target_variance(self) -> float:
        if self.weight_sum <= 0:
            return 0.0
        w = self.weight_sum
        mu = self.weighted_y / w
        var = (self.weighted_yy / w) - (mu * mu)
        return max(0.0, float(var))

    def to_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "process_gen": self.process_gen,
            "active_count": self.active_count,
            "weight_sum": _frac_to_str(self.weight_sum),
            "weighted_x": [_frac_to_str(v) for v in self.weighted_x],
            "weighted_y": _frac_to_str(self.weighted_y),
            "xtx": [[_frac_to_str(cell) for cell in row] for row in self.xtx],
            "xty": [_frac_to_str(v) for v in self.xty],
            "weighted_yy": _frac_to_str(self.weighted_yy),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CanisterFoldState:
        return cls(
            dim=int(payload["dim"]),
            process_gen=str(payload["process_gen"]),
            active_count=int(payload["active_count"]),
            weight_sum=_str_to_frac(payload["weight_sum"]),
            weighted_x=tuple(_str_to_frac(v) for v in payload["weighted_x"]),
            weighted_y=_str_to_frac(payload["weighted_y"]),
            xtx=tuple(tuple(_str_to_frac(cell) for cell in row) for row in payload["xtx"]),
            xty=tuple(_str_to_frac(v) for v in payload["xty"]),
            weighted_yy=_str_to_frac(payload["weighted_yy"]),
        )


@dataclass(frozen=True)
class ShardAggregate:
    shard_id: str
    canister_ids: tuple[str, ...]
    state: CanisterFoldState
    ignored_count: int


@dataclass(frozen=True)
class FoldComparison:
    max_mean_diff: float
    max_var_diff: float
    max_xtx_diff: float
    max_xty_diff: float
    weight_diff: float
    exact_match: bool
