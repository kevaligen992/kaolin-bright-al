from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from kaolin_bright_al.canister_fold.contracts import CanisterFoldState
from kaolin_bright_al.canister_fold.service import CanisterFoldService
from kaolin_bright_al.whiteness_acc.contracts import RidgeWeights

from .contracts import BatchReceipt, CheckpointSnapshot, LedgerConflictError, ProcessVersionRow, RetractResult

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS process_versions (
    process_gen TEXT PRIMARY KEY,
    profile_version TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_receipts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_key TEXT NOT NULL UNIQUE,
    process_gen TEXT NOT NULL,
    shard_id TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    valid_count INTEGER NOT NULL,
    weight_sum REAL NOT NULL,
    fold_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    retract_reason TEXT NOT NULL DEFAULT '',
    revision INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS checkpoints (
    revision INTEGER PRIMARY KEY AUTOINCREMENT,
    process_gen TEXT NOT NULL,
    active_batches INTEGER NOT NULL,
    weights_json TEXT NOT NULL,
    fold_json TEXT NOT NULL,
    meta_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS arbitration_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rules_json TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ClayLedgerService:
    """SQLite WAL ledger for process versions, idempotent batch receipts, optimistic checkpoints, and rollback."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, timeout=10.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._fold_svc = CanisterFoldService()
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(SCHEMA_SQL)

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ClayLedgerService:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    @staticmethod
    def compute_payload_hash(payload: Any) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def register_process_version(self, process_gen: str, profile_version: str, status: str = "ACTIVE") -> ProcessVersionRow:
        now = _utc_now()
        with self._tx():
            existing = self._conn.execute(
                "SELECT process_gen, created_at FROM process_versions WHERE process_gen = ?", (process_gen,)
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    "INSERT INTO process_versions(process_gen, profile_version, status, created_at) VALUES (?, ?, ?, ?)",
                    (process_gen, profile_version, status, now),
                )
                return ProcessVersionRow(process_gen, profile_version, status, now)
            self._conn.execute(
                "UPDATE process_versions SET profile_version = ?, status = ? WHERE process_gen = ?",
                (profile_version, status, process_gen),
            )
            return ProcessVersionRow(existing["process_gen"], profile_version, status, existing["created_at"])

    def get_latest_checkpoint(self) -> CheckpointSnapshot | None:
        row = self._conn.execute(
            "SELECT revision, process_gen, active_batches, weights_json, fold_json, meta_json, updated_at "
            "FROM checkpoints ORDER BY revision DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return CheckpointSnapshot(
            int(row["revision"]), str(row["process_gen"]), int(row["active_batches"]),
            RidgeWeights.from_dict(json.loads(row["weights_json"])),
            CanisterFoldState.from_dict(json.loads(row["fold_json"])),
            str(row["updated_at"]), json.loads(row["meta_json"]),
        )

    def current_revision(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(revision), 0) AS rev FROM checkpoints").fetchone()
        return int(row["rev"]) if row else 0

    def _row_to_receipt(self, row: sqlite3.Row, replay: bool = False) -> BatchReceipt:
        return BatchReceipt(
            str(row["batch_key"]), str(row["process_gen"]), str(row["shard_id"]), str(row["payload_hash"]),
            int(row["valid_count"]), float(row["weight_sum"]), str(row["status"]),
            int(row["revision"]), replay, str(row["created_at"]),
        )

    def commit_batch(
        self,
        batch_key: str,
        process_gen: str,
        shard_id: str,
        payload_hash: str,
        shard_fold: CanisterFoldState,
        recompute_weights: Callable[[CanisterFoldState], RidgeWeights],
        expected_revision: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[BatchReceipt, CheckpointSnapshot]:
        if not batch_key.strip():
            raise LedgerConflictError("batch_key must be non-empty")

        with self._tx():
            existing = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
            latest = self.get_latest_checkpoint()
            current_rev = 0 if latest is None else latest.revision

            if existing is not None:
                if existing["payload_hash"] != payload_hash:
                    raise LedgerConflictError(f"Idempotency conflict for batch_key={batch_key}: payload hash differs")
                if existing["status"] == "RETRACTED":
                    raise LedgerConflictError(f"Batch {batch_key} was previously retracted")
                assert latest is not None
                return self._row_to_receipt(existing, replay=True), latest

            if expected_revision is not None and expected_revision != current_rev:
                raise LedgerConflictError(f"Optimistic lock conflict: expected {expected_revision}, current {current_rev}")

            if latest is not None and latest.process_gen == process_gen:
                merged_fold = self._fold_svc.merge_states([latest.fold_state, shard_fold])
                active_batches = latest.active_batches + 1
            else:
                merged_fold = shard_fold
                active_batches = 1

            weights = recompute_weights(merged_fold)
            now = _utc_now()
            cur = self._conn.execute(
                "INSERT INTO checkpoints(process_gen, active_batches, weights_json, fold_json, meta_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    process_gen, active_batches, json.dumps(weights.to_dict(), sort_keys=True),
                    json.dumps(merged_fold.to_dict(), sort_keys=True), json.dumps(metadata or {}, sort_keys=True), now,
                ),
            )
            new_rev = int(cur.lastrowid)
            self._conn.execute(
                "INSERT INTO batch_receipts(batch_key, process_gen, shard_id, payload_hash, valid_count, "
                "weight_sum, fold_json, status, revision, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?)",
                (
                    batch_key, process_gen, shard_id, payload_hash, shard_fold.active_count,
                    float(shard_fold.weight_sum), json.dumps(shard_fold.to_dict(), sort_keys=True), new_rev, now,
                ),
            )
            receipt = BatchReceipt(
                batch_key, process_gen, shard_id, payload_hash, shard_fold.active_count,
                float(shard_fold.weight_sum), "ACTIVE", new_rev, False, now,
            )
            checkpoint = CheckpointSnapshot(new_rev, process_gen, active_batches, weights, merged_fold, now, dict(metadata or {}))
            return receipt, checkpoint

    def retract_shard(
        self,
        batch_key: str,
        reason: str,
        recompute_weights: Callable[[CanisterFoldState], RidgeWeights],
        dim: int = 5,
    ) -> RetractResult:
        with self._tx():
            target = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
            if target is None:
                raise LedgerConflictError(f"Unknown batch_key for retraction: {batch_key}")
            if target["status"] == "RETRACTED":
                raise LedgerConflictError(f"Batch {batch_key} is already retracted")

            process_gen = str(target["process_gen"])
            self._conn.execute(
                "UPDATE batch_receipts SET status = 'RETRACTED', retract_reason = ? WHERE batch_key = ?",
                (reason, batch_key),
            )
            rows = self._conn.execute(
                "SELECT fold_json FROM batch_receipts WHERE process_gen = ? AND status = 'ACTIVE' ORDER BY id ASC",
                (process_gen,),
            ).fetchall()
            rebuilt = (
                self._fold_svc.merge_states([CanisterFoldState.from_dict(json.loads(r["fold_json"])) for r in rows])
                if rows
                else CanisterFoldState.empty(dim, process_gen)
            )
            weights = recompute_weights(rebuilt)
            now = _utc_now()
            meta = {"retracted_batch_key": batch_key, "reason": reason}
            cur = self._conn.execute(
                "INSERT INTO checkpoints(process_gen, active_batches, weights_json, fold_json, meta_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    process_gen, len(rows), json.dumps(weights.to_dict(), sort_keys=True),
                    json.dumps(rebuilt.to_dict(), sort_keys=True), json.dumps(meta, sort_keys=True), now,
                ),
            )
            new_rev = int(cur.lastrowid)
            snap = CheckpointSnapshot(new_rev, process_gen, len(rows), weights, rebuilt, now, meta)
            return RetractResult(batch_key, process_gen, reason, new_rev, len(rows), snap)

    def save_rule_update(self, rules_dict: dict[str, Any], updated_by: str = "operator") -> dict[str, Any]:
        now = _utc_now()
        with self._tx():
            self._conn.execute(
                "INSERT INTO arbitration_rules(rules_json, updated_by, updated_at) VALUES (?, ?, ?)",
                (json.dumps(rules_dict, sort_keys=True), updated_by, now),
            )
        return {"rules": rules_dict, "updated_by": updated_by, "updated_at": now}

    def load_latest_rules(self) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT rules_json FROM arbitration_rules ORDER BY id DESC LIMIT 1").fetchone()
        return json.loads(row["rules_json"]) if row else None

    def list_receipts(self, process_gen: str | None = None, limit: int = 50) -> list[BatchReceipt]:
        sql = "SELECT * FROM batch_receipts WHERE process_gen = ? ORDER BY id DESC LIMIT ?" if process_gen else "SELECT * FROM batch_receipts ORDER BY id DESC LIMIT ?"
        params = (process_gen, limit) if process_gen else (limit,)
        return [self._row_to_receipt(r, replay=False) for r in self._conn.execute(sql, params).fetchall()]
