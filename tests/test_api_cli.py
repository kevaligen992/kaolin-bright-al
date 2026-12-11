from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from kaolin_bright_al.cli import main as cli_main
from kaolin_bright_al.http_api import create_server
from kaolin_bright_al.iron_verify.service import IronVerifyService


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmpdir.name) / "api_test.sqlite3")
        self.server = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self.thread.start()
        self.verifier = IronVerifyService()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2)
        self._tmpdir.cleanup()

    def test_healthz_and_routes_endpoints(self) -> None:
        code_h, health = _http_json(f"{self.base_url}/healthz")
        code_r, routes = _http_json(f"{self.base_url}/routes")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["journal_mode"], "wal")
        self.assertEqual(code_r, 200)
        route_paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/kaolin/pulp/align", route_paths)
        self.assertIn("/kaolin/shards/retract", route_paths)

    def test_align_ledger_retract_and_optimistic_conflict_over_http(self) -> None:
        recs_a = [r.to_dict() for r in self.verifier.generate_synthetic_pulps(10, seed=11)]
        recs_b = [r.to_dict() for r in self.verifier.generate_synthetic_pulps(8, seed=22)]

        code1, res1 = _http_json(
            f"{self.base_url}/kaolin/pulp/align",
            method="POST",
            payload={"batch_key": "HTTP-A", "shard_id": "CAN-A1", "expected_revision": 0, "records": recs_a},
        )
        self.assertEqual(code1, 200)
        self.assertEqual(res1["checkpoint"]["revision"], 1)

        # Stale expected_revision must return 409 Conflict.
        code_conflict, _ = _http_json(
            f"{self.base_url}/kaolin/pulp/align",
            method="POST",
            payload={"batch_key": "HTTP-B", "shard_id": "CAN-B1", "expected_revision": 0, "records": recs_b},
        )
        self.assertEqual(code_conflict, 409)

        code2, _ = _http_json(
            f"{self.base_url}/kaolin/pulp/align",
            method="POST",
            payload={"batch_key": "HTTP-B", "shard_id": "CAN-B1", "expected_revision": 1, "records": recs_b},
        )
        self.assertEqual(code2, 200)

        code_ret, ret_res = _http_json(
            f"{self.base_url}/kaolin/shards/retract",
            method="POST",
            payload={"batch_key": "HTTP-B", "reason": "late_reassay"},
        )
        self.assertEqual(code_ret, 200)
        self.assertEqual(ret_res["remaining_active_batches"], 1)
        self.assertEqual(
            ret_res["checkpoint"]["weights"]["coefficients"],
            res1["checkpoint"]["weights"]["coefficients"],
        )

    def test_rules_update_endpoint_persists_and_reflected_in_ledger(self) -> None:
        code, updated = _http_json(
            f"{self.base_url}/kaolin/rules",
            method="POST",
            payload={"updated_by": "shift-lead", "rules": {"refractory_min_weight": 0.48}},
        )
        self.assertEqual(code, 200)
        self.assertEqual(updated["rules"]["refractory_min_weight"], 0.48)
        code_l, ledger_body = _http_json(f"{self.base_url}/kaolin/ledger")
        self.assertEqual(code_l, 200)
        self.assertAlmostEqual(ledger_body["policy"]["refractory_min_weight"], 0.48, places=6)

    def test_cli_demo_outputs_aligned_five_mode_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["five_mode_equivalence"]["all_modes_aligned"])

    def test_cli_bench_outputs_throughput_p95_and_peak_kb(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--pulps", "160", "--batch-size", "8"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["pulp_count"], 160)
        self.assertIn("throughput_pulps_per_sec", data)
        self.assertIn("p95_ms", data)
        self.assertIn("peak_kb", data)

    def test_cli_fault_replay_passes_all_scenarios(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["all_passed"])
        self.assertTrue(data["scenarios"]["large_offset_moments"]["passed"])
        self.assertTrue(data["scenarios"]["ledger_idempotency_and_rollback"]["passed"])


if __name__ == "__main__":
    unittest.main()
