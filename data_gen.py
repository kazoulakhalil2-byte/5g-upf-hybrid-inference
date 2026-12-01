import numpy as np
import pandas as pd


def generate_5g_upf_flows(n_samples: int = 30000, attack_ratio: float = 0.30, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_attack = int(n_samples * attack_ratio)
    n_benign = n_samples - n_attack

    # Benign 5G UPF traffic: mobile video, VoIP/gaming, periodic IoT telemetry
    benign_proto = rng.choice([6, 17], size=n_benign, p=[0.65, 0.35])  # TCP / UDP
    benign_pkt_len = np.where(
        benign_proto == 6,
        rng.normal(950, 320, size=n_benign),
        rng.normal(420, 240, size=n_benign),
    )
    benign_pkt_len = np.clip(benign_pkt_len, 64, 1500)
    benign_ttl = rng.choice([64, 128], size=n_benign, p=[0.85, 0.15])
    benign_iat_ms = np.clip(rng.exponential(scale=12.0, size=n_benign), 0.2, 200.0)
    benign_pkt_count_5 = np.clip(rng.poisson(lam=4.2, size=n_benign), 1, 25)
    benign_jitter_ms = np.clip(rng.gamma(shape=2.0, scale=2.5, size=n_benign), 0.1, 40.0)
    benign_byte_entropy = np.clip(rng.normal(loc=7.1, scale=0.55, size=n_benign), 2.0, 8.0)
    benign_burst_ratio = np.clip(rng.normal(loc=1.35, scale=0.35, size=n_benign), 1.0, 4.5)

    # Anomalous/attack traffic: volumetric bursts, SYN/UDP floods, low-rate anomalies
    atk_kind = rng.choice([0, 1, 2], size=n_attack, p=[0.45, 0.35, 0.20])
    atk_proto = np.where(atk_kind == 1, 6, rng.choice([6, 17], size=n_attack, p=[0.3, 0.7]))
    atk_pkt_len = np.where(
        atk_kind == 0,
        rng.uniform(64, 260, size=n_attack),
        np.where(atk_kind == 1, rng.uniform(64, 140, size=n_attack), rng.normal(780, 350, size=n_attack)),
    )
    atk_pkt_len = np.clip(atk_pkt_len, 64, 1500)
    atk_ttl = rng.choice([48, 64, 112, 240], size=n_attack, p=[0.25, 0.35, 0.25, 0.15])
    atk_iat_ms = np.where(
        atk_kind == 2,
        rng.uniform(25.0, 140.0, size=n_attack),
        rng.exponential(scale=1.5, size=n_attack),
    )
    atk_iat_ms = np.clip(atk_iat_ms, 0.05, 200.0)
    atk_pkt_count_5 = np.where(
        atk_kind == 2,
        rng.poisson(lam=2.0, size=n_attack),
        rng.poisson(lam=14.0, size=n_attack),
    )
    atk_pkt_count_5 = np.clip(atk_pkt_count_5, 1, 50)
    atk_jitter_ms = np.clip(rng.gamma(shape=4.5, scale=4.0, size=n_attack), 0.5, 80.0)
    atk_byte_entropy = np.clip(
        np.where(atk_kind == 0, rng.normal(4.2, 0.9, size=n_attack), rng.normal(6.4, 0.8, size=n_attack)),
        1.0,
        8.0,
    )
    atk_burst_ratio = np.clip(
        np.where(atk_kind == 2, rng.normal(1.6, 0.4, size=n_attack), rng.normal(3.6, 0.9, size=n_attack)),
        1.0,
        8.0,
    )

    df_benign = pd.DataFrame({
        "pkt_len": benign_pkt_len,
        "protocol": benign_proto,
        "ttl": benign_ttl,
        "iat_ms": benign_iat_ms,
        "pkt_count_5": benign_pkt_count_5,
        "jitter_ms": benign_jitter_ms,
        "byte_entropy": benign_byte_entropy,
        "burst_ratio": benign_burst_ratio,
        "label": 0,
    })

    df_attack = pd.DataFrame({
        "pkt_len": atk_pkt_len,
        "protocol": atk_proto,
        "ttl": atk_ttl,
        "iat_ms": atk_iat_ms,
        "pkt_count_5": atk_pkt_count_5,
        "jitter_ms": atk_jitter_ms,
        "byte_entropy": atk_byte_entropy,
        "burst_ratio": atk_burst_ratio,
        "label": 1,
    })

    df = pd.concat([df_benign, df_attack], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    data = generate_5g_upf_flows()
    data.to_csv("upf_flows.csv", index=False)
    print(f"Saved upf_flows.csv with {len(data)} rows. Attack share: {data['label'].mean():.2%}")
