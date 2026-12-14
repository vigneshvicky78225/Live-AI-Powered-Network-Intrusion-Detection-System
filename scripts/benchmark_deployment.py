 #!/usr/bin/env python3
"""
AI-NIDS Reproducible Deployment & Performance Benchmark Script
===============================================================
Measures hardware environment, cold/warm startup, per-component ModelManager
load times, idle/peak RSS, single-flow & batch latency, SHAP overhead,
concurrent HTTP throughput, and database insert/read performance.
"""

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def read_proc_memory_mb() -> Dict[str, float]:
    """Read current RSS and peak HWM from /proc/self/status on Linux."""
    info = {"rss_mb": 0.0, "peak_rss_mb": 0.0}
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    info["rss_mb"] = round(int(line.split()[1]) / 1024.0, 2)
                elif line.startswith("VmHWM:"):
                    info["peak_rss_mb"] = round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        info["peak_rss_mb"] = round(usage.ru_maxrss / 1024.0, 2)
        info["rss_mb"] = info["peak_rss_mb"]
    return info


def get_hardware_info() -> Dict[str, Any]:
    """Collect host hardware and Python environment details."""
    total_ram_gb = None
    avail_ram_gb = None
    cpu_model = platform.processor() or "unknown"
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_ram_gb = round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
                elif line.startswith("MemAvailable:"):
                    avail_ram_gb = round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
    except OSError:
        pass
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass

    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_logical_cores": os.cpu_count(),
        "total_ram_gb": total_ram_gb,
        "available_ram_gb": avail_ram_gb,
        "python_version": platform.python_version(),
        "profile": os.environ.get("AI_NIDS_PROFILE", "default (unset)"),
    }


def summarize_latencies(latencies_ms: List[float], errors: int, total_wall_s: float) -> Dict[str, Any]:
    """Compute latency percentiles and throughput."""
    if not latencies_ms:
        return {
            "requests": 0,
            "errors": errors,
            "avg_ms": 0.0,
            "median_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
            "throughput_rps": 0.0,
        }
    sorted_vals = sorted(latencies_ms)
    n = len(sorted_vals)
    p95_idx = min(n - 1, int(0.95 * n))
    p99_idx = min(n - 1, int(0.99 * n))
    return {
        "requests": n + errors,
        "ok": n,
        "errors": errors,
        "avg_ms": round(statistics.mean(sorted_vals), 3),
        "median_ms": round(statistics.median(sorted_vals), 3),
        "p95_ms": round(sorted_vals[p95_idx], 3),
        "p99_ms": round(sorted_vals[p99_idx], 3),
        "min_ms": round(sorted_vals[0], 3),
        "max_ms": round(sorted_vals[-1], 3),
        "throughput_rps": round(n / max(total_wall_s, 1e-6), 2),
    }


def measure_cold_startup() -> Dict[str, Any]:
    """Measure cold startup in a fresh subprocess."""
    code = """
import json, time
t0 = time.perf_counter()
from app import create_app
from ml.inference.model_manager import ModelManager
t_import = time.perf_counter() - t0

t1 = time.perf_counter()
app = create_app('testing')
t_app = time.perf_counter() - t1

rss_kb = 0
hwm_kb = 0
with open('/proc/self/status') as f:
    for line in f:
        if line.startswith('VmRSS:'):
            rss_kb = int(line.split()[1])
        elif line.startswith('VmHWM:'):
            hwm_kb = int(line.split()[1])

print(json.dumps({
    'import_s': round(t_import, 3),
    'create_app_s': round(t_app, 3),
    'total_cold_startup_s': round(t_import + t_app, 3),
    'idle_rss_mb': round(rss_kb / 1024.0, 2),
    'peak_rss_mb': round(hwm_kb / 1024.0, 2),
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
    return json.loads(last_line)


def load_sample_flows(n_samples: int = 500) -> List[Dict[str, Any]]:
    """Load real flows from data/processed/test.csv (read-only)."""
    test_csv = ROOT_DIR / "data" / "processed" / "test.csv"
    df = pd.read_csv(test_csv, nrows=max(n_samples * 2, 1000))
    benign = df[df["Label"] == "BENIGN"].head(n_samples // 2)
    attack = df[df["Label"] != "BENIGN"].head(n_samples - len(benign))
    combined = pd.concat([benign, attack], ignore_index=True)
    return combined.drop(columns=["Label"]).to_dict(orient="records")


def run_single_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    """Run full deployment benchmark for the active (or specified) profile."""
    if args.profile:
        os.environ["AI_NIDS_PROFILE"] = args.profile

    from ml.inference.profiles import get_profile

    profile = get_profile(args.profile)

    print(f"Collecting hardware info (profile={profile.name})...")
    hw = get_hardware_info()

    print("Measuring cold startup in fresh subprocess...")
    cold = measure_cold_startup()

    # In-process ModelManager timing (individual components)
    from ml.inference.model_manager import ModelManager

    ModelManager.reset_instance()
    t0 = time.perf_counter()
    mm = ModelManager(profile=profile)
    mm.initialize()
    model_load_s = round(time.perf_counter() - t0, 3)

    # Warm create_app timing
    from app import create_app

    t_warm0 = time.perf_counter()
    app = create_app("testing")
    warm_app_s = round(time.perf_counter() - t_warm0, 3)

    flows = load_sample_flows(500)
    from detection.detector import DetectionEngine

    app_mm = app.extensions["model_manager"]
    engine = DetectionEngine.from_model_manager(app_mm)

    # 1. Single-flow inference WITH SHAP (N=100)
    if profile.enable_shap:
        print(f"Benchmarking single-flow inference WITH SHAP (N={args.single_requests})...")
        lat_shap_on: List[float] = []
        err_shap_on = 0
        cpu0 = time.process_time()
        wall0 = time.perf_counter()
        for i in range(args.single_requests):
            flow = flows[i % len(flows)]
            s = time.perf_counter()
            try:
                engine.analyze_flow(flow, explain=True)
                lat_shap_on.append((time.perf_counter() - s) * 1000.0)
            except Exception:
                err_shap_on += 1
        wall_shap_on = time.perf_counter() - wall0
        cpu_shap_on = time.process_time() - cpu0
        single_with_shap = summarize_latencies(lat_shap_on, err_shap_on, wall_shap_on)
        single_with_shap["cpu_utilization_pct"] = round((cpu_shap_on / max(wall_shap_on, 1e-6)) * 100.0, 1)
    else:
        single_with_shap = {"skipped": True, "reason": "Disabled by deployment profile (enable_shap=False)"}

    # 2. Single-flow inference WITHOUT SHAP (N=100)
    print(f"Benchmarking single-flow inference WITHOUT SHAP (N={args.single_requests})...")
    lat_shap_off: List[float] = []
    err_shap_off = 0
    cpu0 = time.process_time()
    wall0 = time.perf_counter()
    for i in range(args.single_requests):
        flow = flows[i % len(flows)]
        s = time.perf_counter()
        try:
            engine.analyze_flow(flow, explain=False)
            lat_shap_off.append((time.perf_counter() - s) * 1000.0)
        except Exception:
            err_shap_off += 1
    wall_shap_off = time.perf_counter() - wall0
    cpu_shap_off = time.process_time() - cpu0
    single_no_shap = summarize_latencies(lat_shap_off, err_shap_off, wall_shap_off)
    single_no_shap["cpu_utilization_pct"] = round((cpu_shap_off / max(wall_shap_off, 1e-6)) * 100.0, 1)

    # 3. SHAP standalone latency (N=50)
    if profile.enable_shap:
        print(f"Benchmarking SHAP explanation latency (N={args.shap_samples})...")
        shap_lat: List[float] = []
        shap_err = 0
        explainer = engine.explainer or app_mm.get_shap_explainer(allow_on_demand=True)
        X_sample, _ = engine._prepare_input(flows[: args.shap_samples])
        wall0 = time.perf_counter()
        for i in range(args.shap_samples):
            s = time.perf_counter()
            try:
                explainer.explain_single(X_sample[i], class_idx=0)
                shap_lat.append((time.perf_counter() - s) * 1000.0)
            except Exception:
                shap_err += 1
        shap_bench = summarize_latencies(shap_lat, shap_err, time.perf_counter() - wall0)
    else:
        shap_bench = {"skipped": True, "reason": "Disabled by deployment profile (enable_shap=False)"}

    # 4. Batch inference latency (sizes <= profile.max_batch_size, vectorized)
    batch_sizes = [b for b in [1, 10, 50, 100, 250, 500] if b <= profile.max_batch_size]
    print(f"Benchmarking batch inference latency {batch_sizes} (explain=False)...")
    batch_results: Dict[str, Any] = {}
    for bsize in batch_sizes:
        batch = flows[:bsize]
        s = time.perf_counter()
        res = engine.analyze_batch(batch, explain=False)
        elapsed_ms = (time.perf_counter() - s) * 1000.0
        batch_results[str(bsize)] = {
            "batch_size": bsize,
            "total_ms": round(elapsed_ms, 3),
            "per_flow_ms": round(elapsed_ms / bsize, 3),
            "throughput_flows_per_s": round(bsize / max(elapsed_ms / 1000.0, 1e-6), 2),
            "returned": len(res),
        }

    # 5. Concurrent HTTP requests against live Werkzeug server (file-backed WAL SQLite)
    print("Benchmarking concurrent HTTP POST /api/v1/detect (1, 5, 10, 20)...")
    import requests
    from werkzeug.serving import make_server
    import config as cfg_mod

    with tempfile.NamedTemporaryFile(suffix=".db") as tmp_db:
        orig_prod_uri = cfg_mod.ProductionConfig.SQLALCHEMY_DATABASE_URI
        cfg_mod.ProductionConfig.SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_db.name}"
        try:
            http_app = create_app("production")
        finally:
            cfg_mod.ProductionConfig.SQLALCHEMY_DATABASE_URI = orig_prod_uri

        server = make_server("127.0.0.1", 0, http_app, threaded=True)
        port = server.server_port
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        time.sleep(0.2)

        concurrency_results: Dict[str, Any] = {}
        try:
            sample_payload = {"flow": flows[0]}
            for conc in [1, 5, 10, 20]:
                n_total = 20
                latencies: List[float] = []
                errs = 0

                def _req():
                    t_r = time.perf_counter()
                    r = requests.post(f"http://127.0.0.1:{port}/api/v1/detect", json=sample_payload, timeout=15)
                    dt = (time.perf_counter() - t_r) * 1000.0
                    return r.status_code, dt

                w0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=conc) as pool:
                    futs = [pool.submit(_req) for _ in range(n_total)]
                    for fut in as_completed(futs):
                        try:
                            code, dt = fut.result()
                            if code == 200:
                                latencies.append(dt)
                            else:
                                errs += 1
                        except Exception:
                            errs += 1
                w_tot = time.perf_counter() - w0
                concurrency_results[str(conc)] = summarize_latencies(latencies, errs, w_tot)
        finally:
            server.shutdown()

    # 6. Database insert & read latency (100 rows in file-backed WAL SQLite)
    print("Benchmarking SQLite insert and read latency (100 records)...")
    from app import db
    from app.models.database import NetworkFlow

    with tempfile.NamedTemporaryFile(suffix=".db") as tmp_db:
        orig_prod_uri = cfg_mod.ProductionConfig.SQLALCHEMY_DATABASE_URI
        cfg_mod.ProductionConfig.SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_db.name}"
        try:
            db_app = create_app("production")
        finally:
            cfg_mod.ProductionConfig.SQLALCHEMY_DATABASE_URI = orig_prod_uri

        with db_app.app_context():
            ins_lat: List[float] = []
            for i in range(100):
                t_i = time.perf_counter()
                nf = NetworkFlow(
                    source_ip="10.0.0.1",
                    destination_ip="10.0.0.2",
                    source_port=50000 + i,
                    destination_port=80,
                    protocol="TCP",
                    predicted_label="BENIGN",
                    is_anomaly=False,
                )
                db.session.add(nf)
                db.session.commit()
                ins_lat.append((time.perf_counter() - t_i) * 1000.0)

            read_lat: List[float] = []
            for _ in range(50):
                t_q = time.perf_counter()
                _ = NetworkFlow.query.order_by(NetworkFlow.id.desc()).limit(20).all()
                read_lat.append((time.perf_counter() - t_q) * 1000.0)

    mem_after = read_proc_memory_mb()
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "profile_config": profile.to_dict(),
        "hardware": hw,
        "startup": {
            "cold": cold,
            "model_manager_load_s": model_load_s,
            "warm_create_app_s": warm_app_s,
        },
        "memory": mem_after,
        "single_flow_with_shap": single_with_shap,
        "single_flow_without_shap": single_no_shap,
        "shap_standalone": shap_bench,
        "batch_inference": batch_results,
        "http_concurrency": concurrency_results,
        "database_sqlite": {
            "insert_100": summarize_latencies(ins_lat, 0, sum(ins_lat) / 1000.0),
            "read_50": summarize_latencies(read_lat, 0, sum(read_lat) / 1000.0),
        },
    }


def run_compare_profiles(args: argparse.Namespace) -> Dict[str, Any]:
    """Run fresh-subprocess benchmarks for all 4 profiles and aggregate results."""
    profiles_list = ["edge", "desktop", "server", "high_performance"]
    results: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as td:
        for prof in profiles_list:
            tmp_out = Path(td) / f"{prof}.json"
            print(f"\n=== Running benchmark for profile={prof} ===", flush=True)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--profile",
                prof,
                "--single-requests",
                str(args.single_requests),
                "--shap-samples",
                str(args.shap_samples),
                "--output",
                str(tmp_out),
            ]
            subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)
            with open(tmp_out, "r", encoding="utf-8") as f:
                results[prof] = json.load(f)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hardware": get_hardware_info(),
        "profiles": results,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark AI-NIDS deployment performance")
    parser.add_argument("--output", default="reports/baseline_profile.json", help="Output JSON report path")
    parser.add_argument("--single-requests", type=int, default=100, help="Number of single-flow requests")
    parser.add_argument("--shap-samples", type=int, default=50, help="Number of SHAP explanation samples")
    parser.add_argument(
        "--profile",
        choices=["edge", "desktop", "server", "high_performance"],
        default=None,
        help="Deployment profile to benchmark",
    )
    parser.add_argument(
        "--compare-profiles",
        action="store_true",
        help="Run benchmarks across all 4 profiles in fresh subprocesses",
    )
    args = parser.parse_args()

    out_path = Path(args.output) if Path(args.output).is_absolute() else (ROOT_DIR / args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.compare_profiles:
        report = run_compare_profiles(args)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("\n=== PROFILE COMPARISON SUMMARY ===")
        print(f"{'Profile':<18} {'Cold(s)':>8} {'RSS(MB)':>9} {'NoSHAP(ms)':>11} {'SHAP(ms)':>10} {'MaxBatch':>10} {'Conc20(rps)':>12}")
        for pname, pdata in report["profiles"].items():
            cold_s = pdata["startup"]["cold"]["total_cold_startup_s"]
            rss = pdata["startup"]["cold"]["idle_rss_mb"]
            no_shap = pdata["single_flow_without_shap"]["avg_ms"]
            w_shap = pdata["single_flow_with_shap"]
            shap_str = f"{w_shap['avg_ms']:.2f}" if not w_shap.get("skipped") else "skipped"
            max_b = max(int(k) for k in pdata["batch_inference"].keys())
            c20_rps = pdata["http_concurrency"]["20"]["throughput_rps"]
            print(f"{pname:<18} {cold_s:>8.3f} {rss:>9.1f} {no_shap:>11.2f} {shap_str:>10} {max_b:>10} {c20_rps:>12.2f}")
    else:
        report = run_single_benchmark(args)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(f"Benchmark report saved to {out_path}")


if __name__ == "__main__":
    main()
