import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score

FAST_FEATURES = ["pkt_len", "protocol", "ttl", "iat_ms", "pkt_count_5"]
ALL_FEATURES = FAST_FEATURES + ["jitter_ms", "byte_entropy", "burst_ratio"]

# Simulated per-flow processing times (microseconds) for demonstration
FAST_LATENCY_US = 2.0
SLOW_LATENCY_US = 150.0


def run_benchmark(csv_path: str = "upf_flows.csv", out_dir: str = "plots") -> None:
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        df[ALL_FEATURES], df["label"], test_size=0.30, random_state=42, stratify=df["label"]
    )

    fast_model = DecisionTreeClassifier(max_depth=4, random_state=42)
    fast_model.fit(X_train[FAST_FEATURES], y_train)

    slow_model = RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=42)
    slow_model.fit(X_train, y_train)

    fast_probs = fast_model.predict_proba(X_test[FAST_FEATURES])[:, 1]
    fast_only_preds = (fast_probs >= 0.5).astype(int)
    slow_only_preds = slow_model.predict(X_test)

    fast_f1 = f1_score(y_test, fast_only_preds)
    slow_f1 = f1_score(y_test, slow_only_preds)
    fast_acc = accuracy_score(y_test, fast_only_preds)
    slow_acc = accuracy_score(y_test, slow_only_preds)

    print(f"Fast-Only  -> Acc: {fast_acc:.4f}, F1: {fast_f1:.4f}, Avg Latency: {FAST_LATENCY_US:.1f} us")
    print(f"Slow-Only  -> Acc: {slow_acc:.4f}, F1: {slow_f1:.4f}, Avg Latency: {SLOW_LATENCY_US:.1f} us")
    print("-" * 72)

    margins = np.linspace(0.0, 0.48, 25)
    escalation_rates = []
    hybrid_f1s = []
    avg_latencies = []

    for m in margins:
        uncertain_mask = np.abs(fast_probs - 0.5) < m
        esc_rate = float(np.mean(uncertain_mask))

        hybrid_preds = fast_only_preds.copy()
        if np.any(uncertain_mask):
            hybrid_preds[uncertain_mask] = slow_model.predict(X_test.loc[uncertain_mask])

        h_f1 = f1_score(y_test, hybrid_preds)
        lat_us = FAST_LATENCY_US + esc_rate * SLOW_LATENCY_US

        escalation_rates.append(esc_rate * 100.0)
        hybrid_f1s.append(h_f1)
        avg_latencies.append(lat_us)

    best_idx = max(
        range(len(margins)),
        key=lambda i: (hybrid_f1s[i] - 0.05 * (escalation_rates[i] / 100.0)),
    )
    print(
        f"Balanced Point (margin={margins[best_idx]:.2f}) -> "
        f"Escalation: {escalation_rates[best_idx]:.1f}%, "
        f"F1: {hybrid_f1s[best_idx]:.4f}, "
        f"Avg Latency: {avg_latencies[best_idx]:.1f} us"
    )

    # Plot 1: F1 Score vs Escalation Rate
    plt.figure(figsize=(7, 4.5))
    plt.plot(escalation_rates, hybrid_f1s, marker="o", markersize=4, label="Hybrid (Fast + Slow)")
    plt.axhline(slow_f1, linestyle="--", label=f"Slow-Only F1 ({slow_f1:.3f})")
    plt.axhline(fast_f1, linestyle=":", label=f"Fast-Only F1 ({fast_f1:.3f})")
    plt.xlabel("Escalation Rate to Slow Path (%)")
    plt.ylabel("Detection F1-Score")
    plt.title("5G UPF Hybrid Inference: F1-Score vs. Escalation Rate")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "accuracy_vs_escalation.png"), dpi=150)
    plt.close()

    # Plot 2: Average Latency vs Escalation Rate
    plt.figure(figsize=(7, 4.5))
    plt.plot(escalation_rates, avg_latencies, marker="s", markersize=4, label="Hybrid Avg Latency")
    plt.xlabel("Escalation Rate to Slow Path (%)")
    plt.ylabel("Simulated Latency per Flow (us)")
    plt.title("5G UPF Hybrid Inference: Latency vs. Escalation Rate")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "latency_vs_escalation.png"), dpi=150)
    plt.close()
    print("Saved plots to:", out_dir)


if __name__ == "__main__":
    run_benchmark()
