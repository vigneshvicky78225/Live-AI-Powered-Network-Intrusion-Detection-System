# Live Network Setup Guide (Phase 8 — NFStream Collector)

**Scope:** Passive network-flow collection using `NFStream` (`nfstream==6.6.0`) isolated from the Flask/Gunicorn web application.  
**Boundary:** AI-NIDS is a **passive** Network Intrusion Detection System. It never blocks, drops, modifies, or injects network packets, and does not replace a firewall or inline IPS.

---

## 1. Supported Platforms & Dependencies

| Platform | Support | Requirements |
|---|---|---|
| **Linux (`x86_64` & `ARM64` / Raspberry Pi)** | Supported | Python 3.12, `nfstream>=6.5` (`6.6.0` verified), `libpcap` (`libpcap-dev` / `libpcap`), `CAP_NET_RAW` + `CAP_NET_ADMIN` for live interface capture |
| **PCAP Replay Mode (`mode=pcap`)** | Supported (All Linux) | Unprivileged user; no `CAP_NET_RAW` required |

Verify installation:
```bash
.venv/bin/python -c "import nfstream; print(nfstream.__version__)"
```

---

## 2. Privilege Isolation (Recommended Production Architecture)

Run the **Flask/Gunicorn web app** (`deploy/ai-nids.service`) with **zero** network-capture privileges, and run the **NFStream collector** (`deploy/ai-nids-collector.service`) in a separate process with minimal capabilities:

```bash
# Grant live-capture capability only if running outside systemd AmbientCapabilities:
sudo setcap cap_net_raw,cap_net_admin=eip /opt/ai-nids/.venv/bin/python3
```

---

## 3. Collector Configuration (Environment Variables)

```bash
AI_NIDS_COLLECTOR_ENABLED=true
AI_NIDS_COLLECTOR_MODE=interface          # 'pcap' or 'interface'
AI_NIDS_COLLECTOR_INTERFACE=eth0          # Required when mode=interface
AI_NIDS_COLLECTOR_PCAP=                   # Required when mode=pcap
AI_NIDS_COLLECTOR_IDLE_TIMEOUT=30         # Seconds before idle flow expiration
AI_NIDS_COLLECTOR_ACTIVE_TIMEOUT=120      # Seconds before active flow expiration
AI_NIDS_COLLECTOR_MAX_FLOWS=10000         # Profile defaults: edge=2000, desktop=10000, server=50000, high_performance=100000
AI_NIDS_COLLECTOR_BUFFER_SIZE=2000        # Profile defaults: edge=500, desktop=2000, server=10000, high_performance=20000
AI_NIDS_COLLECTOR_BACKPRESSURE=drop_oldest
AI_NIDS_COLLECTOR_MAX_RETRIES=2
AI_NIDS_COLLECTOR_STAT_INTERVAL=10
AI_NIDS_COLLECTOR_LOG_LEVEL=INFO
```

---

## 4. Running PCAP Replay vs Live Interface Capture

### Offline PCAP Replay (Unprivileged)
```bash
.venv/bin/python scripts/run_live_collector.py \
  --mode pcap \
  --pcap /path/to/capture.pcap \
  --profile desktop \
  --api-url http://127.0.0.1:5000/api/v1/live/ingest \
  --api-key "<YOUR_API_KEY>"
```

### Live Interface Capture (Requires `CAP_NET_RAW`)
```bash
.venv/bin/python scripts/run_live_collector.py \
  --mode interface \
  --interface eth0 \
  --profile edge \
  --api-url http://127.0.0.1:5000/api/v1/live/ingest \
  --api-key "<YOUR_API_KEY>"
```

---

## 5. Known Platform & Environment Limitations

- Unprivileged containers/sandboxes without `CAP_NET_RAW` fail live capture with `CollectorPermissionError` (`Unable to activate source`). Use PCAP replay in unprivileged CI/test environments.
- Live capture is passive; use external firewall tooling if blocking is required.
