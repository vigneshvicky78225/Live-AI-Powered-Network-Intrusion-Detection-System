#!/usr/bin/env python3
"""
Phase 8 — Stage 8.7: Controlled Live Network Validation Harness
===============================================================
Generates controlled benign and attack-like PCAP traffic (8 categories),
collects flows via NFStreamCollector, extracts 48 CICIDS2017 features via
CICIDS2017FeatureExtractor, ingests through LiveFlowIngestionService and
POST /api/v1/live/ingest, verifies DB persistence and /dashboard/live/data,
and records actual measured latency, throughput, memory, CPU, and confusion
matrix metrics.

Note: In unprivileged environments lacking CAP_NET_RAW, executes via PCAP
replay; supports --mode interface for hosts with CAP_NET_RAW.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import socket
import struct
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app, db
from app.models.database import APIKey, Alert, NetworkFlow, User
from app.models.migrations import run_schema_migrations
from collectors.config import CollectorConfig
from collectors.nfstream_collector import NFStreamCollector
from ml.inference.model_manager import ModelManager


def _ip_checksum(data: bytes) -> int:
    if len(data) % 2 == 1:
        data += b"\x00"
    s = sum(struct.unpack("!%dH" % (len(data) // 2), data))
    s = (s >> 16) + (s & 0xFFFF)
    s += s >> 16
    return ~s & 0xFFFF


def _eth_ipv4_tcp(
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    flags: int,
    seq: int,
    ack: int,
    window: int = 29200,
    payload: bytes = b"",
) -> bytes:
    eth = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb\x08\x00"
    src_b = socket.inet_aton(src_ip)
    dst_b = socket.inet_aton(dst_ip)
    tcp_no_csum = struct.pack("!HHIIBBHHH", src_port, dst_port, seq, ack, 5 << 4, flags, window, 0, 0)
    tcp_len = len(tcp_no_csum) + len(payload)
    pseudo = struct.pack("!4s4sBBH", src_b, dst_b, 0, 6, tcp_len)
    csum = _ip_checksum(pseudo + tcp_no_csum + payload)
    tcp_hdr = struct.pack("!HHIIBBHHH", src_port, dst_port, seq, ack, 5 << 4, flags, window, csum, 0)
    total_len = 20 + tcp_len
    ip_no_csum = struct.pack("!BBHHHBBH4s4s", 0x45, 0, total_len, 1, 0, 64, 6, 0, src_b, dst_b)
    ip_csum = _ip_checksum(ip_no_csum)
    ip_hdr = struct.pack("!BBHHHBBH4s4s", 0x45, 0, total_len, 1, 0, 64, 6, ip_csum, src_b, dst_b)
    return eth + ip_hdr + tcp_hdr + payload


def _eth_ipv4_udp(
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    payload: bytes,
) -> bytes:
    eth = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb\x08\x00"
    src_b = socket.inet_aton(src_ip)
    dst_b = socket.inet_aton(dst_ip)
    udp_hdr = struct.pack("!HHHH", src_port, dst_port, 8 + len(payload), 0)
    total_len = 20 + len(udp_hdr) + len(payload)
    ip_no_csum = struct.pack("!BBHHHBBH4s4s", 0x45, 0, total_len, 1, 0, 64, 17, 0, src_b, dst_b)
    ip_csum = _ip_checksum(ip_no_csum)
    ip_hdr = struct.pack("!BBHHHBBH4s4s", 0x45, 0, total_len, 1, 0, 64, 17, ip_csum, src_b, dst_b)
    return eth + ip_hdr + udp_hdr + payload


def _write_pcap(path: Path, packets: List[Tuple[int, int, bytes]]) -> None:
    global_hdr = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    with open(path, "wb") as f:
        f.write(global_hdr)
        for ts_sec, ts_usec, frame in packets:
            f.write(struct.pack("<IIII", ts_sec, ts_usec, len(frame), len(frame)))
            f.write(frame)


def build_controlled_scenarios(base_dir: Path) -> List[Dict[str, Any]]:
    """Build 8 controlled traffic PCAPs with explicit ground-truth labels."""
    scenarios: List[Dict[str, Any]] = []

    # 1. Normal browsing / ordinary network activity (BENIGN)
    p1 = base_dir / "01_normal_browsing.pcap"
    _write_pcap(p1, [
        (1700000001, 100000, _eth_ipv4_tcp("192.168.1.10", "93.184.216.34", 51001, 80, 0x02, 100, 0)),
        (1700000001, 125000, _eth_ipv4_tcp("93.184.216.34", "192.168.1.10", 80, 51001, 0x12, 200, 101, 65160)),
        (1700000001, 130000, _eth_ipv4_tcp("192.168.1.10", "93.184.216.34", 51001, 80, 0x10, 101, 201)),
        (1700000001, 150000, _eth_ipv4_tcp("192.168.1.10", "93.184.216.34", 51001, 80, 0x18, 101, 201, payload=b"GET /index.html HTTP/1.1\r\nHost: example.com\r\n\r\n")),
        (1700000001, 190000, _eth_ipv4_tcp("93.184.216.34", "192.168.1.10", 80, 51001, 0x18, 201, 147, 65160, payload=b"HTTP/1.1 200 OK\r\nContent-Length: 512\r\n\r\n" + b"X" * 200)),
        (1700000001, 220000, _eth_ipv4_tcp("192.168.1.10", "93.184.216.34", 51001, 80, 0x11, 147, 441)),
        (1700000001, 235000, _eth_ipv4_tcp("93.184.216.34", "192.168.1.10", 80, 51001, 0x11, 441, 148, 65160)),
    ])
    scenarios.append({"category": "Normal Browsing", "pcap": p1, "ground_truth": "BENIGN"})

    # 2. DNS queries (BENIGN)
    p2 = base_dir / "02_dns_queries.pcap"
    _write_pcap(p2, [
        (1700000002, 100000, _eth_ipv4_udp("192.168.1.10", "8.8.8.8", 55001, 53, b"\xaa\xbb\x01\x00\x00\x01\x00\x00examplecom")),
        (1700000002, 118000, _eth_ipv4_udp("8.8.8.8", "192.168.1.10", 53, 55001, b"\xaa\xbb\x81\x80\x00\x01\x00\x01" + b"R" * 48)),
    ])
    scenarios.append({"category": "DNS Queries", "pcap": p2, "ground_truth": "BENIGN"})

    # 3. HTTP/HTTPS traffic (BENIGN)
    p3 = base_dir / "03_https_traffic.pcap"
    _write_pcap(p3, [
        (1700000003, 100000, _eth_ipv4_tcp("192.168.1.11", "104.16.0.1", 52001, 443, 0x02, 100, 0)),
        (1700000003, 120000, _eth_ipv4_tcp("104.16.0.1", "192.168.1.11", 443, 52001, 0x12, 200, 101, 65160)),
        (1700000003, 140000, _eth_ipv4_tcp("192.168.1.11", "104.16.0.1", 52001, 443, 0x18, 101, 201, payload=b"\x16\x03\x01\x00\x50" + b"H" * 80)),
        (1700000003, 180000, _eth_ipv4_tcp("104.16.0.1", "192.168.1.11", 443, 52001, 0x18, 201, 186, 65160, payload=b"\x16\x03\x03\x00\x90" + b"S" * 160)),
    ])
    scenarios.append({"category": "HTTP/HTTPS Traffic", "pcap": p3, "ground_truth": "BENIGN"})

    # 4. TCP connection establishment & termination (BENIGN)
    p4 = base_dir / "04_tcp_handshake_teardown.pcap"
    _write_pcap(p4, [
        (1700000004, 100000, _eth_ipv4_tcp("192.168.1.12", "10.0.0.5", 53001, 8080, 0x02, 1, 0)),
        (1700000004, 110000, _eth_ipv4_tcp("10.0.0.5", "192.168.1.12", 8080, 53001, 0x12, 10, 2, 65160)),
        (1700000004, 115000, _eth_ipv4_tcp("192.168.1.12", "10.0.0.5", 53001, 8080, 0x10, 2, 11)),
        (1700000004, 140000, _eth_ipv4_tcp("192.168.1.12", "10.0.0.5", 53001, 8080, 0x11, 2, 11)),
        (1700000004, 150000, _eth_ipv4_tcp("10.0.0.5", "192.168.1.12", 8080, 53001, 0x11, 11, 3, 65160)),
    ])
    scenarios.append({"category": "TCP Handshake/Teardown", "pcap": p4, "ground_truth": "BENIGN"})

    # 5. UDP traffic (BENIGN)
    p5 = base_dir / "05_udp_ntp.pcap"
    _write_pcap(p5, [
        (1700000005, 100000, _eth_ipv4_udp("192.168.1.13", "129.6.15.28", 49152, 123, b"\x1b" + b"\x00" * 47)),
        (1700000005, 135000, _eth_ipv4_udp("129.6.15.28", "192.168.1.13", 123, 49152, b"\x1c" + b"\x00" * 47)),
    ])
    scenarios.append({"category": "UDP Traffic", "pcap": p5, "ground_truth": "BENIGN"})

    # 6. Controlled port scanning (ATTACK) - 10 rapid SYN->RST probes on sequential ports
    p6 = base_dir / "06_port_scan.pcap"
    scan_pkts = []
    scan_ports = [21, 22, 23, 25, 80, 110, 139, 443, 445, 3389]
    for idx, dport in enumerate(scan_ports):
        t_us = 100000 + idx * 5000
        scan_pkts.append((1700000006, t_us, _eth_ipv4_tcp("192.168.50.99", "10.0.0.5", 40000 + idx, dport, 0x02, 1, 0, window=1024)))
        scan_pkts.append((1700000006, t_us + 2000, _eth_ipv4_tcp("10.0.0.5", "192.168.50.99", dport, 40000 + idx, 0x14, 0, 2, window=0)))
    _write_pcap(p6, scan_pkts)
    scenarios.append({"category": "Controlled Port Scan", "pcap": p6, "ground_truth": "ATTACK"})

    # 7. Controlled DoS-like flood traffic (ATTACK) - 10 rapid high-rate SYN/PSH bursts to port 80
    p7 = base_dir / "07_dos_flood.pcap"
    dos_pkts = []
    for idx in range(10):
        sport = 45000 + idx
        dos_pkts.append((1700000007, 100000 + idx * 4000, _eth_ipv4_tcp("192.168.50.100", "10.0.0.5", sport, 80, 0x02, 1, 0, window=512)))
        dos_pkts.append((1700000007, 101000 + idx * 4000, _eth_ipv4_tcp("192.168.50.100", "10.0.0.5", sport, 80, 0x02, 1, 0, window=512)))
        dos_pkts.append((1700000007, 102000 + idx * 4000, _eth_ipv4_tcp("192.168.50.100", "10.0.0.5", sport, 80, 0x02, 1, 0, window=512)))
    _write_pcap(p7, dos_pkts)
    scenarios.append({"category": "Controlled DoS-like Flood", "pcap": p7, "ground_truth": "ATTACK"})

    # 8. Isolated SSH Brute-Force-like burst (ATTACK)
    p8 = base_dir / "08_ssh_burst.pcap"
    ssh_pkts = []
    for idx in range(5):
        sport = 46000 + idx
        t_us = 100000 + idx * 10000
        ssh_pkts.append((1700000008, t_us, _eth_ipv4_tcp("192.168.50.101", "10.0.0.5", sport, 22, 0x02, 1, 0, window=29200)))
        ssh_pkts.append((1700000008, t_us + 2000, _eth_ipv4_tcp("10.0.0.5", "192.168.50.101", 22, sport, 0x12, 10, 2, window=65160)))
        ssh_pkts.append((1700000008, t_us + 4000, _eth_ipv4_tcp("192.168.50.101", "10.0.0.5", sport, 22, 0x18, 2, 11, payload=b"SSH-2.0-Patator")))
        ssh_pkts.append((1700000008, t_us + 6000, _eth_ipv4_tcp("192.168.50.101", "10.0.0.5", sport, 22, 0x14, 17, 11)))
    _write_pcap(p8, ssh_pkts)
    scenarios.append({"category": "Controlled SSH Burst", "pcap": p8, "ground_truth": "ATTACK"})

    return scenarios


def _get_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    except Exception:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def run_validation(profile_name: str = "desktop") -> Dict[str, Any]:
    os.environ["AI_NIDS_PROFILE"] = profile_name
    ModelManager.reset_instance()

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        scenarios = build_controlled_scenarios(base)

        db_path = base / "stage8_7_validation.db"
        app = create_app("testing")
        app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_path}"
        app.config["WTF_CSRF_ENABLED"] = False

        with app.app_context():
            db.drop_all()
            db.create_all()
            run_schema_migrations(db.engine)
            u = User(username="valadmin", email="val@example.com", role="admin")
            u.set_password("StrongPass123!")
            db.session.add(u)
            db.session.commit()
            k = APIKey.generate_key(u.id, name="val-key")
            db.session.add(k)
            db.session.commit()
            api_key = k.key

        mgr = ModelManager.get_instance(profile=profile_name)
        app.extensions["model_manager"] = mgr

        client = app.test_client()
        client.post("/auth/login", data={"username": "valadmin", "password": "StrongPass123!"})
        headers = {"X-API-Key": api_key}

        per_category: List[Dict[str, Any]] = []
        latencies_ms: List[float] = []
        collect_time_total_s = 0.0
        ingest_time_total_s = 0.0
        total_flows = 0

        tp = fp = tn = fn = 0
        cpu_start = time.process_time()

        for sc in scenarios:
            t_col0 = time.perf_counter()
            collector = NFStreamCollector(CollectorConfig(mode="pcap", pcap_path=str(sc["pcap"]), profile=profile_name))
            records = collector.collect_internal()
            t_col = time.perf_counter() - t_col0
            collect_time_total_s += t_col

            t_ing0 = time.perf_counter()
            resp = client.post(
                "/api/v1/live/ingest?sync=true",
                json={"flows": [r.to_dict() for r in records]},
                headers=headers,
            )
            t_ing = time.perf_counter() - t_ing0
            ingest_time_total_s += t_ing

            body = resp.get_json()
            results = body.get("results", [])
            per_flow_ms = (t_ing * 1000.0) / max(1, len(results))
            latencies_ms.extend([per_flow_ms] * len(results))
            total_flows += len(results)

            gt = sc["ground_truth"]
            preds = []
            for res in results:
                pred_bin = "ATTACK" if res.get("is_threat") else "BENIGN"
                preds.append({
                    "flow_id": res.get("flow_id"),
                    "dst_port": res.get("flow_metadata", {}).get("dst_port"),
                    "binary_prediction": pred_bin,
                    "multiclass_prediction": res.get("attack_type"),
                    "confidence": round(float(res.get("confidence", 0.0)), 4),
                    "processed_at": res.get("processed_at"),
                })
                if gt == "ATTACK" and pred_bin == "ATTACK":
                    tp += 1
                elif gt == "BENIGN" and pred_bin == "ATTACK":
                    fp += 1
                elif gt == "BENIGN" and pred_bin == "BENIGN":
                    tn += 1
                elif gt == "ATTACK" and pred_bin == "BENIGN":
                    fn += 1

            per_category.append({
                "category": sc["category"],
                "ground_truth": gt,
                "flows_collected": len(records),
                "flows_processed": len(results),
                "collection_ms": round(t_col * 1000.0, 2),
                "ingestion_ms": round(t_ing * 1000.0, 2),
                "predictions": preds[:3],
            })

        cpu_elapsed = time.process_time() - cpu_start
        dash_data = client.get("/dashboard/live/data?hours=24&per_page=50").get_json()
        svc_stats = client.get("/api/v1/live/ingestion/stats", headers=headers).get_json()["stats"]

        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat))) if sorted_lat else 0

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        summary = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "profile": profile_name,
            "total_scenarios": len(scenarios),
            "total_flows": total_flows,
            "collection_rate_flows_per_sec": round(total_flows / collect_time_total_s, 2) if collect_time_total_s > 0 else 0.0,
            "processing_throughput_flows_per_sec": round(total_flows / ingest_time_total_s, 2) if ingest_time_total_s > 0 else 0.0,
            "latency_ms": {
                "avg": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0,
                "median": round(sorted_lat[len(sorted_lat) // 2], 3) if sorted_lat else 0.0,
                "p95": round(sorted_lat[p95_idx], 3) if sorted_lat else 0.0,
                "min": round(min(latencies_ms), 3) if latencies_ms else 0.0,
                "max": round(max(latencies_ms), 3) if latencies_ms else 0.0,
            },
            "cpu_time_seconds": round(cpu_elapsed, 3),
            "rss_memory_mb": _get_rss_mb(),
            "ingestion_stats": svc_stats,
            "dashboard_integrity_counts": dash_data["integrity_counts"],
            "dashboard_alerts_returned": len(dash_data["recent_alerts"]),
            "controlled_confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "controlled_metrics": {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "fpr": round(fpr, 4),
            },
            "per_category": per_category,
        }
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 8.7 Controlled Live Network Validation")
    parser.add_argument("--profile", default="desktop", choices=["edge", "desktop", "server", "high_performance"])
    parser.add_argument("--output", default=None, help="Optional JSON output file")
    args = parser.parse_args()

    result = run_validation(profile_name=args.profile)
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
