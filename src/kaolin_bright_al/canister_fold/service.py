from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, Sequence

from kaolin_bright_al.cryo_scale.contracts import ScaledPulpSample

from .contracts import CanisterFoldState, FoldComparison, FoldInvariantError, ShardAggregate


class CanisterFoldService:
    """Deterministic multi-canister sufficient-statistic reducer immune to order, batching, and offset cancellation."""

    def fold_samples(
        self,
        samples: Iterable[ScaledPulpSample],
        process_gen: str,
        dim: int,
        weight_overrides: dict[str, float] | None = None,
        shard_id: str = "all",
    ) -> ShardAggregate:
        ordered = sorted(samples, key=lambda item: item.canonical_key())
        zero = Fraction(0)
        weight_sum = weighted_y = weighted_yy = zero
        weighted_x = [zero] * dim
        xtx = [[zero] * dim for _ in range(dim)]
        xty = [zero] * dim
        active_count = ignored_count = 0
        canisters: set[str] = set()

        for sample in ordered:
            if not sample.is_active:
                ignored_count += 1
                continue
            if sample.process_gen != process_gen:
                raise FoldInvariantError(f"Mixed process generations: expected {process_gen}, got {sample.process_gen}")
            if len(sample.scaled_features) != dim:
                raise FoldInvariantError(f"Dimension mismatch for {sample.feed_id}: expected {dim}")
            raw_w = sample.base_weight if weight_overrides is None else weight_overrides.get(sample.feed_id, sample.base_weight)
            if not math.isfinite(raw_w) or raw_w <= 0.0 or not math.isfinite(sample.delta_whiteness_iso) or any(not math.isfinite(v) for v in sample.scaled_features):
                ignored_count += 1
                continue

            fw, fy = Fraction(raw_w), Fraction(sample.delta_whiteness_iso)
            fx = [Fraction(v) for v in sample.scaled_features]
            active_count += 1
            canisters.add(sample.canister_id)
            weight_sum += fw
            weighted_y += fw * fy
            weighted_yy += fw * fy * fy
            for i in range(dim):
                wxi = fw * fx[i]
                weighted_x[i] += wxi
                xty[i] += wxi * fy
                xtx[i][i] += wxi * fx[i]
                for j in range(i + 1, dim):
                    prod = wxi * fx[j]
                    xtx[i][j] += prod
                    xtx[j][i] += prod

        state = CanisterFoldState(
            dim, process_gen, active_count, weight_sum, tuple(weighted_x),
            weighted_y, tuple(tuple(row) for row in xtx), tuple(xty), weighted_yy,
        )
        return ShardAggregate(shard_id, tuple(sorted(canisters)), state, ignored_count)

    def merge_states(self, states: Sequence[CanisterFoldState]) -> CanisterFoldState:
        if not states:
            raise FoldInvariantError("Cannot merge an empty sequence of fold states")
        dim, gen = states[0].dim, states[0].process_gen
        zero = Fraction(0)
        active_count = 0
        weight_sum = weighted_y = weighted_yy = zero
        weighted_x = [zero] * dim
        xtx = [[zero] * dim for _ in range(dim)]
        xty = [zero] * dim

        for st in states:
            if st.dim != dim or st.process_gen != gen:
                raise FoldInvariantError(f"Incompatible fold state in merge: ({st.dim}, {st.process_gen})")
            active_count += st.active_count
            weight_sum += st.weight_sum
            weighted_y += st.weighted_y
            weighted_yy += st.weighted_yy
            for i in range(dim):
                weighted_x[i] += st.weighted_x[i]
                xty[i] += st.xty[i]
                for j in range(dim):
                    xtx[i][j] += st.xtx[i][j]

        return CanisterFoldState(
            dim, gen, active_count, weight_sum, tuple(weighted_x),
            weighted_y, tuple(tuple(row) for row in xtx), tuple(xty), weighted_yy,
        )

    def subtract_state(self, total: CanisterFoldState, removed: CanisterFoldState) -> CanisterFoldState:
        if total.dim != removed.dim or total.process_gen != removed.process_gen:
            raise FoldInvariantError("Cannot subtract fold states with different dim or process_gen")
        if removed.active_count > total.active_count or removed.weight_sum > total.weight_sum:
            raise FoldInvariantError("Removed shard exceeds accumulated fold totals")
        dim = total.dim
        return CanisterFoldState(
            dim, total.process_gen, total.active_count - removed.active_count,
            total.weight_sum - removed.weight_sum,
            tuple(total.weighted_x[i] - removed.weighted_x[i] for i in range(dim)),
            total.weighted_y - removed.weighted_y,
            tuple(tuple(total.xtx[i][j] - removed.xtx[i][j] for j in range(dim)) for i in range(dim)),
            tuple(total.xty[i] - removed.xty[i] for i in range(dim)),
            total.weighted_yy - removed.weighted_yy,
        )

    def anchored_offset_moments(
        self,
        values: Sequence[float],
        weights: Sequence[float] | None = None,
    ) -> tuple[float, float]:
        """Anchor-shifted weighted mean and variance resistant to 1e9+delta catastrophic cancellation."""
        if not values:
            return 0.0, 0.0
        w_seq = [1.0] * len(values) if weights is None else list(weights)
        if len(w_seq) != len(values):
            raise FoldInvariantError("values and weights length mismatch")
        pairs = [(Fraction(v), Fraction(w)) for v, w in zip(values, w_seq) if math.isfinite(v) and math.isfinite(w) and w > 0.0]
        if not pairs:
            return 0.0, 0.0
        anchor = pairs[0][0]
        total_w = shifted_sum = shifted_sq_sum = Fraction(0)
        for fv, fw in pairs:
            delta = fv - anchor
            total_w += fw
            shifted_sum += fw * delta
            shifted_sq_sum += fw * delta * delta
        mean_delta = shifted_sum / total_w
        var_val = (shifted_sq_sum / total_w) - (mean_delta * mean_delta)
        return float(anchor + mean_delta), max(0.0, float(var_val))

    def compare_states(self, left: CanisterFoldState, right: CanisterFoldState) -> FoldComparison:
        if left.dim != right.dim:
            raise FoldInvariantError("Cannot compare fold states of different dimensions")
        max_mean_diff = max(
            [abs(a - b) for a, b in zip(left.mean_features(), right.mean_features())]
            + [abs(left.mean_target() - right.mean_target())]
        )
        max_var_diff = max(
            [abs(a - b) for a, b in zip(left.feature_variances(), right.feature_variances())]
            + [abs(left.target_variance() - right.target_variance())]
        )
        max_xtx_diff = max(abs(float(left.xtx[i][j] - right.xtx[i][j])) for i in range(left.dim) for j in range(left.dim))
        max_xty_diff = max(abs(float(left.xty[i] - right.xty[i])) for i in range(left.dim))
        weight_diff = abs(float(left.weight_sum - right.weight_sum))
        exact_match = (
            left.weight_sum == right.weight_sum
            and left.weighted_x == right.weighted_x
            and left.weighted_y == right.weighted_y
            and left.xtx == right.xtx
            and left.xty == right.xty
            and left.weighted_yy == right.weighted_yy
        )
        return FoldComparison(max_mean_diff, max_var_diff, max_xtx_diff, max_xty_diff, weight_diff, exact_match)
