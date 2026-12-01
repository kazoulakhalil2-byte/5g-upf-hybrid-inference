# 5G UPF Hybrid Inference Prototype

A lightweight, reproducible simulation exploring **adaptive, resource-bounded hybrid ML inference** for 5G/6G User Plane Function (UPF) traffic monitoring and anomaly detection.

## Architecture Overview
Rather than running a heavy model on every flow or relying solely on a coarse filter, traffic passes through a two-stage pipeline:
1. **Fast Path (Data-Plane / Lightweight Stage):** A shallow `DecisionTreeClassifier` (`max_depth=4`) trained on compact features (`pkt_len`, `protocol`, `ttl`, `iat_ms`, `pkt_count_5`) to make fast decisions at low simulated latency (`2.0 us`).
2. **Uncertainty Gate:** Flows whose Fast-Path probability falls near the decision boundary (`|p - 0.5| < margin`) are escalated to the Slow Path.
3. **Slow Path (Deeper Flow/Edge Stage):** A `RandomForestClassifier` trained on all features (adding `jitter_ms`, `byte_entropy`, and `burst_ratio`, at `150.0 us` simulated latency) for higher accuracy on ambiguous traffic.

## Initial Benchmark Results (30,000 Synthetic 5G UPF Flows)
* **Fast-Only:** Accuracy `0.9689`, F1-Score `0.9460`, Avg Latency `2.0 us`
* **Slow-Only:** Accuracy `0.9958`, F1-Score `0.9930`, Avg Latency `150.0 us`
* **Balanced Hybrid (`margin=0.48`):** F1-Score `0.9919`, Escalation `72.9%`, Avg Latency `111.4 us`

![F1-Score vs Escalation Rate](plots/accuracy_vs_escalation.png)
![Latency vs Escalation Rate](plots/latency_vs_escalation.png)

## Quick Start
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scikit-learn matplotlib
python3 data_gen.py
python3 benchmark.py


```

## Multi-Year PhD Direction
This prototype serves as a starting point for a broader doctoral research agenda covering memory-bounded stateful inference (sketches/windows), traffic drift and queue-aware dynamic escalation, multi-tier offloading (programmable data planes, SmartNICs/IPUs, and cloud-edge infrastructure), and testbed validation.
