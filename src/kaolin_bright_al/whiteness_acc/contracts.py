from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class GenerationMismatchError(ValueError):
    """Raised when micro-batches from different magnetic process generations are mixed."""


@dataclass(frozen=True)
class AccumulatorConfig:
    dim: int = 5
    ridge_alpha: float = 0.05
    learning_rate: float = 0.12
    max_grad_norm: float = 4.0

    def __post_init__(self) -> None:
        if self.dim <= 0:
            raise ValueError("dim must be positive")
        if self.ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be non-negative")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")


@dataclass(frozen=True)
class RidgeWeights:
    process_gen: str
    coefficients: tuple[float, ...]
    intercept: float
    step_count: int = 0

    @classmethod
    def zeros(cls, dim: int, process_gen: str) -> RidgeWeights:
        return cls(
            process_gen=process_gen,
            coefficients=tuple(0.0 for _ in range(dim)),
            intercept=0.0,
            step_count=0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_gen": self.process_gen,
            "coefficients": list(self.coefficients),
            "intercept": self.intercept,
            "step_count": self.step_count,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RidgeWeights:
        return cls(
            process_gen=str(payload["process_gen"]),
            coefficients=tuple(float(v) for v in payload["coefficients"]),
            intercept=float(payload["intercept"]),
            step_count=int(payload.get("step_count", 0)),
        )


@dataclass(frozen=True)
class MicroBatchStep:
    process_gen: str
    step_index: int
    accumulated_samples: int
    accumulated_weight: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    grad_coefficients: tuple[float, ...]
    grad_intercept: float
    updated_weights: RidgeWeights


@dataclass(frozen=True)
class AccumulationState:
    process_gen: str
    pending_batches: int
    pending_samples: int
    pending_weight: float
    current_weights: RidgeWeights
