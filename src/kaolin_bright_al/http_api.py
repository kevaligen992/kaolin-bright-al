from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .clay_ledger.contracts import LedgerConflictError
from .cryo_scale.contracts import ScalingVersionError
from .pipeline import KaolinAlignmentPipeline
from .pulp_intake.contracts import ExcitationWindowSpec, IntakeError, PulpFeedRecord
from .whiteness_acc.contracts import GenerationMismatchError

REGISTERED_ROUTES = (
    {"method": "GET", "path": "/healthz", "summary": "Service and SQLite WAL ledger health"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP diagnostic routes"},
    {"method": "POST", "path": "/kaolin/pulp/align", "summary": "Align pulp batch and commit checkpoint"},
    {"method": "GET", "path": "/kaolin/ledger", "summary": "Inspect active checkpoint and receipts"},
    {"method": "POST", "path": "/kaolin/shards/retract", "summary": "Retract late canister shard and rollback"},
    {"method": "POST", "path": "/kaolin/rules", "summary": "Update quench and refractory arbitration rules"},
)


class KaolinHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: KaolinAlignmentPipeline) -> None:
        self.pipeline = pipeline
        self.write_lock = threading.Lock()
        super().__init__(server_address, KaolinRequestHandler)


class KaolinRequestHandler(BaseHTTPRequestHandler):
    server: KaolinHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError as exc:
            raise IntakeError("Invalid Content-Length header") from exc
        if length < 0 or length > 10 * 1024 * 1024:
            raise IntakeError("Payload size out of allowed bounds")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise IntakeError(f"Malformed JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise IntakeError("JSON request body must be an object")
        return parsed

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/healthz":
            rev = self.server.pipeline.ledger.current_revision()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "db_path": self.server.pipeline.ledger.db_path,
                    "journal_mode": self.server.pipeline.ledger.journal_mode(),
                    "active_revision": rev,
                },
            )
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)})
            return
        if path == "/kaolin/ledger":
            with self.server.write_lock:
                status_payload = self.server.pipeline.ledger_status()
            self._send_json(HTTPStatus.OK, status_payload)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json_body()
            if path == "/kaolin/pulp/align":
                self._handle_align(body)
                return
            if path == "/kaolin/shards/retract":
                self._handle_retract(body)
                return
            if path == "/kaolin/rules":
                self._handle_rules(body)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except (IntakeError, ScalingVersionError, GenerationMismatchError, KeyError, ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except LedgerConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})

    def _handle_align(self, body: dict[str, Any]) -> None:
        batch_key = str(body.get("batch_key", "")).strip()
        if not batch_key:
            raise IntakeError("batch_key is required")
        raw_records = body.get("records")
        if not isinstance(raw_records, list) or not raw_records:
            raise IntakeError("records must be a non-empty list")
        records = [PulpFeedRecord.from_dict(item) for item in raw_records]
        window_spec = None
        if isinstance(body.get("window"), dict):
            win = body["window"]
            window_spec = ExcitationWindowSpec(
                window_start_ms=int(win["window_start_ms"]),
                window_end_ms=int(win["window_end_ms"]),
                cycle_label=str(win.get("cycle_label", "")),
            )
        expected_rev = body.get("expected_revision")
        if expected_rev is not None:
            expected_rev = int(expected_rev)
        batch_size = int(body["batch_size"]) if body.get("batch_size") is not None else None
        process_gen = str(body["process_gen"]) if body.get("process_gen") is not None else None
        shard_id = str(body.get("shard_id", "api-shard"))
        expected_active_gen = (
            str(body["expected_active_gen"]) if body.get("expected_active_gen") is not None else None
        )

        with self.server.write_lock:
            result = self.server.pipeline.align_pulp_batch(
                batch_key=batch_key,
                records=records,
                process_gen=process_gen,
                shard_id=shard_id,
                window=window_spec,
                batch_size=batch_size,
                expected_revision=expected_rev,
                expected_active_gen=expected_active_gen,
            )
        self._send_json(HTTPStatus.OK, result)

    def _handle_retract(self, body: dict[str, Any]) -> None:
        batch_key = str(body.get("batch_key", "")).strip()
        if not batch_key:
            raise IntakeError("batch_key is required for shard retraction")
        reason = str(body.get("reason", "manual_retraction"))
        with self.server.write_lock:
            result = self.server.pipeline.retract_shard(batch_key=batch_key, reason=reason)
        self._send_json(HTTPStatus.OK, result)

    def _handle_rules(self, body: dict[str, Any]) -> None:
        updates = body.get("rules") if isinstance(body.get("rules"), dict) else body
        if not isinstance(updates, dict) or not updates:
            raise IntakeError("Rule update body must be a non-empty JSON object")
        updated_by = str(body.get("updated_by", "http-operator"))
        with self.server.write_lock:
            result = self.server.pipeline.update_rules(updates, updated_by=updated_by)
        self._send_json(HTTPStatus.OK, result)


def create_server(host: str = "127.0.0.1", port: int = 8080, db_path: str = ":memory:") -> KaolinHTTPServer:
    pipeline = KaolinAlignmentPipeline(db_path=db_path)
    return KaolinHTTPServer((host, port), pipeline)
