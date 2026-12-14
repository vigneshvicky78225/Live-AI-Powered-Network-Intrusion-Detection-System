#!/usr/bin/env python3
"""
Standalone NFStream Collector CLI (Phase 8 — Stage 8.2)
=======================================================
Diagnostic traffic collector supporting offline PCAP replay and optional
live interface capture. Independent of Flask, ModelManager, and DetectionEngine.
"""

import argparse
import json
import logging
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from collectors.config import PROFILE_FLOW_LIMITS, CollectorConfig
from collectors.exceptions import CollectorError
from collectors.nfstream_collector import NFStreamCollector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI-NIDS Standalone NFStream Collector (Stage 8.2 Diagnostic Mode)"
    )
    parser.add_argument("--mode", choices=["pcap", "interface"], default=None, help="Capture mode")
    parser.add_argument("--pcap", default=None, help="Path to PCAP file (when mode=pcap)")
    parser.add_argument("--interface", default=None, help="Network interface (when mode=interface)")
    parser.add_argument("--idle-timeout", type=int, default=30, help="Flow idle timeout (seconds)")
    parser.add_argument("--active-timeout", type=int, default=120, help="Flow active timeout (seconds)")
    parser.add_argument("--max-flows", type=int, default=None, help="Max flows (0 = unlimited)")
    parser.add_argument("--stat-interval", type=int, default=10, help="Stats log interval (seconds)")
    parser.add_argument("--profile", default="desktop", choices=list(PROFILE_FLOW_LIMITS.keys()))
    parser.add_argument("--bpf-filter", default=None, help="Optional BPF capture filter")
    parser.add_argument("--output", default=None, help="Optional JSON output file for flow records")
    parser.add_argument("--api-url", default=None, help="Optional AI-NIDS /api/v1/live/ingest endpoint URL")
    parser.add_argument("--api-key", default=None, help="API key (X-API-Key) when posting to --api-url")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    try:
        if args.mode is None and args.pcap is None and args.interface is None:
            config = CollectorConfig.from_env(profile_name=args.profile)
        else:
            mode = args.mode or ("pcap" if args.pcap else "interface")
            max_flows = (
                args.max_flows
                if args.max_flows is not None
                else PROFILE_FLOW_LIMITS.get(args.profile, 10000)
            )
            config = CollectorConfig(
                enabled=True,
                mode=mode,
                pcap_path=args.pcap,
                interface=args.interface,
                idle_timeout=args.idle_timeout,
                active_timeout=args.active_timeout,
                max_flows=max_flows,
                stat_interval=args.stat_interval,
                log_level=args.log_level,
                bpf_filter=args.bpf_filter,
                profile=args.profile,
            )

        collector = NFStreamCollector(config=config)
        collector.install_signal_handlers()
        collector.initialize()
        internal_records = collector.collect_internal()
        health = collector.get_health().to_dict()

        payload = {
            "health": health,
            "buffer_stats": collector.buffer.stats(),
            "flow_count": len(internal_records),
            "flows": [r.to_dict() for r in internal_records],
        }
        if args.api_url and internal_records:
            headers = {"Content-Type": "application/json"}
            if args.api_key:
                headers["X-API-Key"] = args.api_key
            req = urllib.request.Request(
                args.api_url,
                data=json.dumps({"flows": [r.to_dict() for r in internal_records]}).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    resp_body = resp.read().decode("utf-8", errors="replace")
                    payload["ingestion_response"] = json.loads(resp_body)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                print(f"Ingestion API error ({exc.code}): {err_body}", file=sys.stderr)
                return 3

        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            print(f"Wrote {len(internal_records)} flow(s) to {out_path}")
        else:
            print(json.dumps(payload, indent=2))
        return 0

    except CollectorError as exc:
        print(f"Collector error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
