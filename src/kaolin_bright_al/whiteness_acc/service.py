from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Sequence

from kaolin_bright_al.canister_fold.contracts import CanisterFoldState
from kaolin_bright_al.canister_fold.service import CanisterFoldService
from kaolin_bright_al.coil_arbiter.contracts import ArbitrationReport
from kaolin_bright_al.cryo_scale.contracts import ScaledPulpSample

from .contracts import AccumulationState, AccumulatorConfig, GenerationMismatchError, MicroBatchStep, RidgeWeights


class WhitenessAccumulatorService:
    """Process-generation-locked weighted ridge micro-batch gradient accumulator."""

    def __init__(
        self,
        process_gen: str,
        config: AccumulatorConfig | None = None,
        initial_weights: RidgeWeights | None = None,
    ) -> None:
        self._config = config or AccumulatorConfig()
        self._fold_svc = CanisterFoldService()
        self._process_gen = process_gen
        if initial_weights is not None:
            if initial_weights.process_gen != process_gen:
                raise GenerationMismatchError(f"Initial weights generation {initial_weights.process_gen} != {process_gen}")
            self._weights = initial_weights
        else:
            self._weights = RidgeWeights.zeros(self._config.dim, process_gen)
        self._pending_fold = CanisterFoldState.empty(self._config.dim, process_gen)
        self._pending_batches = 0

    @property
    def process_gen(self) -> str:
        return self._process_gen

    @property
    def weights(self) -> RidgeWeights:
        return self._weights

    @property
    def config(self) -> AccumulatorConfig:
        return self._config

    def state_snapshot(self) -> AccumulationState:
        return AccumulationState(
            self._process_gen, self._pending_batches, self._pending_fold.active_count,
            float(self._pending_fold.weight_sum), self._weights,
        )

    def reset_for_generation(self, new_process_gen: str, reset_weights: bool = True) -> AccumulationState:
        if not new_process_gen.strip():
            raise GenerationMismatchError("new_process_gen must be non-empty")
        self._process_gen = new_process_gen
        self._pending_fold = CanisterFoldState.empty(self._config.dim, new_process_gen)
        self._pending_batches = 0
        if reset_weights:
            self._weights = RidgeWeights.zeros(self._config.dim, new_process_gen)
        else:
            self._weights = RidgeWeights(new_process_gen, self._weights.coefficients, self._weights.intercept, 0)
        return self.state_snapshot()

    def set_weights(self, weights: RidgeWeights) -> None:
        if weights.process_gen != self._process_gen:
            raise GenerationMismatchError(f"Cannot set weights from {weights.process_gen} while locked to {self._process_gen}")
        self._weights = weights

    def accumulate_fold(self, fold_state: CanisterFoldState) -> AccumulationState:
        if fold_state.process_gen != self._process_gen:
            raise GenerationMismatchError(f"Cross-generation accumulation rejected: {fold_state.process_gen} != {self._process_gen}")
        if fold_state.dim != self._config.dim:
            raise ValueError(f"Expected dim={self._config.dim}, got {fold_state.dim}")
        self._pending_fold = self._fold_svc.merge_states([self._pending_fold, fold_state])
        self._pending_batches += 1
        return self.state_snapshot()

    def accumulate_samples(
        self,
        samples: Iterable[ScaledPulpSample],
        arbitration: ArbitrationReport | None = None,
    ) -> AccumulationState:
        sample_list = list(samples)
        for sample in sample_list:
            if sample.is_active and sample.process_gen != self._process_gen:
                raise GenerationMismatchError(f"Sample {sample.feed_id} gen {sample.process_gen} != {self._process_gen}")
        overrides = None if arbitration is None else arbitration.weight_overrides
        shard = self._fold_svc.fold_samples(sample_list, self._process_gen, self._config.dim, weight_overrides=overrides)
        return self.accumulate_fold(shard.state)

    def _safe_norm(self, values: Sequence[float]) -> float:
        finite = [abs(v) for v in values if math.isfinite(v) and v != 0.0]
        if not finite:
            return 0.0
        peak = max(finite)
        return peak * math.sqrt(sum((v / peak) * (v / peak) for v in finite))

    def compute_exact_gradient(
        self,
        fold_state: CanisterFoldState,
        weights: RidgeWeights,
    ) -> tuple[tuple[float, ...], float]:
        if fold_state.process_gen != weights.process_gen:
            raise GenerationMismatchError("Fold state and weights must share process_gen")
        if fold_state.weight_sum <= 0:
            return tuple(0.0 for _ in range(self._config.dim)), 0.0
        dim = self._config.dim
        fw = [Fraction(v) for v in weights.coefficients]
        fb, alpha, total_w = Fraction(weights.intercept), Fraction(self._config.ridge_alpha), fold_state.weight_sum

        grad_w: list[float] = []
        for i in range(dim):
            num_i = fb * fold_state.weighted_x[i] - fold_state.xty[i]
            for j in range(dim):
                num_i += fold_state.xtx[i][j] * fw[j]
            grad_w.append(float((num_i / total_w) + alpha * fw[i]))

        num_b = fb * total_w - fold_state.weighted_y
        for j in range(dim):
            num_b += fold_state.weighted_x[j] * fw[j]
        return tuple(grad_w), float(num_b / total_w)

    def clip_gradient(self, grad_w: Sequence[float], grad_b: float) -> tuple[tuple[float, ...], float, float, float, bool]:
        raw_norm = self._safe_norm(list(grad_w) + [grad_b])
        max_norm = self._config.max_grad_norm
        if raw_norm <= max_norm or raw_norm == 0.0:
            return tuple(grad_w), grad_b, raw_norm, raw_norm, False
        scale = max_norm / raw_norm
        clipped_w = tuple(v * scale for v in grad_w)
        clipped_b = grad_b * scale
        return clipped_w, clipped_b, raw_norm, self._safe_norm(list(clipped_w) + [clipped_b]), True

    def finalize_step(self) -> MicroBatchStep:
        fold = self._pending_fold
        grad_w, grad_b = self.compute_exact_gradient(fold, self._weights)
        clipped_w, clipped_b, raw_norm, clipped_norm, was_clipped = self.clip_gradient(grad_w, grad_b)
        if fold.weight_sum > 0:
            lr = self._config.learning_rate
            new_coeff = tuple(w - lr * g for w, g in zip(self._weights.coefficients, clipped_w))
            self._weights = RidgeWeights(self._process_gen, new_coeff, self._weights.intercept - lr * clipped_b, self._weights.step_count + 1)

        step = MicroBatchStep(
            self._process_gen, self._weights.step_count, fold.active_count, float(fold.weight_sum),
            raw_norm, clipped_norm, was_clipped, clipped_w, clipped_b, self._weights,
        )
        self._pending_fold = CanisterFoldState.empty(self._config.dim, self._process_gen)
        self._pending_batches = 0
        return step

    def solve_ridge_from_fold(self, fold_state: CanisterFoldState, step_count: int = 1) -> RidgeWeights:
        dim = fold_state.dim
        if fold_state.weight_sum <= 0:
            return RidgeWeights.zeros(dim, fold_state.process_gen)
        w_sum, n, alpha = fold_state.weight_sum, dim + 1, Fraction(self._config.ridge_alpha)
        aug: list[list[Fraction]] = [[Fraction(0)] * (n + 1) for _ in range(n)]
        for i in range(dim):
            for j in range(dim):
                aug[i][j] = (fold_state.xtx[i][j] / w_sum) + (alpha if i == j else Fraction(0))
            aug[i][dim] = fold_state.weighted_x[i] / w_sum
            aug[i][n] = fold_state.xty[i] / w_sum
        for j in range(dim):
            aug[dim][j] = fold_state.weighted_x[j] / w_sum
        aug[dim][dim] = Fraction(1)
        aug[dim][n] = fold_state.weighted_y / w_sum

        for col in range(n):
            pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
            if aug[pivot_row][col] == 0:
                continue
            if pivot_row != col:
                aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
            pivot = aug[col][col]
            for j in range(col, n + 1):
                aug[col][j] /= pivot
            for row in range(n):
                if row != col and aug[row][col] != 0:
                    factor = aug[row][col]
                    for j in range(col, n + 1):
                        aug[row][j] -= factor * aug[col][j]

        return RidgeWeights(fold_state.process_gen, tuple(float(aug[i][n]) for i in range(dim)), float(aug[dim][n]), step_count)

    def predict_whiteness_gain(self, scaled_features: Sequence[float], weights: RidgeWeights | None = None) -> float:
        active = self._weights if weights is None else weights
        return active.intercept + math.fsum(c * x for c, x in zip(active.coefficients, scaled_features))
