from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .http_api import create_server
from .pipeline import KaolinAlignmentPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kaolin_bright_al",
        description="Kaolin superconducting magnetic separator micro-batch gradient alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end kaolin pulp alignment and five-mode equivalence demo")
    p_demo.add_argument("--db", default=":memory:", help="Optional SQLite ledger path")

    p_bench = sub.add_parser("bench", help="Benchmark O(N) throughput, P95 batch latency, and tracemalloc peak memory")
    p_bench.add_argument("--pulps", type=int, default=600, help="Number of synthetic pulp records")
    p_bench.add_argument("--batch-size", type=int, default=8, help="Micro-batch size")

    p_fault = sub.add_parser("fault-replay", help="Replay numerical and ledger fault scenarios")
    p_fault.add_argument("--db", default=":memory:", help="Optional SQLite ledger path")

    p_serve = sub.add_parser("serve", help="Start standard-library HTTP diagnostic server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("KAOLIN_DB_PATH", ":memory:"),
        help="SQLite WAL database file path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        pipeline = KaolinAlignmentPipeline(db_path=args.db)
        try:
            payload = pipeline.run_demo()
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
            return 0 if payload["five_mode_equivalence"]["all_modes_aligned"] else 1
        finally:
            pipeline.close()

    if args.command == "bench":
        if args.pulps <= 0 or args.batch_size <= 0:
            print(json.dumps({"error": "--pulps and --batch-size must be positive"}), file=sys.stderr)
            return 2
        pipeline = KaolinAlignmentPipeline(db_path=":memory:")
        try:
            payload = pipeline.run_bench(pulp_count=args.pulps, batch_size=args.batch_size)
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        finally:
            pipeline.close()

    if args.command == "fault-replay":
        pipeline = KaolinAlignmentPipeline(db_path=args.db)
        try:
            summary = pipeline.run_fault_replay()
            print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
            return 0 if summary.all_passed else 1
        finally:
            pipeline.close()

    if args.command == "serve":
        server = create_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.pipeline.close()
        return 0

    return 2
