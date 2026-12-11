from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from kaolin_bright_al.canister_fold.contracts import CanisterFoldState
from kaolin_bright_al.whiteness_acc.contracts import RidgeWeights


class LedgerConflictError(RuntimeError):
    """Raised on duplicate batch payload conflict, stale optimistic revision, or invalid retract."""


@dataclass(frozen=True)
class ProcessVersionRow:
    process_gen: str
    profile_version: str
    status: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchReceipt:
    batch_key: str
    process_gen: str
    shard_id: str
    payload_hash: str
    valid_count: int
    weight_sum: float
    status: str
    revision: int
    idempotent_replay: bool
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointSnapshot:
    revision: int
    process_gen: str
    active_batches: int
    weights: RidgeWeights
    fold_state: CanisterFoldState
    updated_at: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "process_gen": self.process_gen,
            "active_batches": self.active_batches,
            "weights": self.weights.to_dict(),
            "active_samples": self.fold_state.active_count,
            "weight_sum": float(self.fold_state.weight_sum),
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RetractResult:
    retracted_batch_key: str
    process_gen: str
    reason: str
    new_revision: int
    remaining_active_batches: int
    checkpoint: CheckpointSnapshot
    active_process_gen: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "retracted_batch_key": self.retracted_batch_key,
            "process_gen": self.process_gen,
            "reason": self.reason,
            "new_revision": self.new_revision,
            "remaining_active_batches": self.remaining_active_batches,
            "active_process_gen": self.active_process_gen,
            "checkpoint": self.checkpoint.to_dict(),
        }
