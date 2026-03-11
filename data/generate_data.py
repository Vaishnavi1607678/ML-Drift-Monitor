import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import config

RNG = np.random.default_rng(42)


def _make(n, drift=False):
    if not drift:
        tenure    = RNG.normal(36, 18, n).clip(1, 72).astype(int)
        charges   = RNG.normal(65, 25, n).clip(20, 150).round(2)
        sat       = RNG.integers(1, 6, n)
        contract  = RNG.choice([0, 1, 2], n, p=[0.50, 0.30, 0.20])
        payment   = RNG.choice([0, 1, 2, 3], n, p=[0.35, 0.25, 0.25, 0.15])
        calls     = RNG.poisson(2, n).clip(0, 10)
    else:
        tenure    = RNG.normal(18, 10, n).clip(1, 72).astype(int)
        charges   = RNG.normal(90, 30, n).clip(20, 150).round(2)
        sat       = RNG.choice([1, 2, 3], n, p=[0.45, 0.35, 0.20])
        contract  = RNG.choice([0, 1, 2], n, p=[0.75, 0.20, 0.05])
        payment   = RNG.choice([0, 1, 2, 3], n, p=[0.55, 0.20, 0.15, 0.10])
        calls     = RNG.poisson(4, n).clip(0, 10)

    products = RNG.integers(1, 6, n)
    total    = (tenure * charges).round(2)

    churn_prob = (
        0.05
        + 0.005 * (72 - tenure)
        + 0.002 * (charges - 65)
        + 0.04  * calls
        - 0.08  * sat
        + 0.05  * (contract == 0)
    ).clip(0.02, 0.95)

    churn = RNG.binomial(1, churn_prob).astype(int)

    return pd.DataFrame({
        "tenure":             tenure,
        "monthly_charges":    charges,
        "total_charges":      total,
        "num_products":       products,
        "support_calls":      calls,
        "satisfaction_score": sat,
        "contract_type":      contract,
        "payment_method":     payment,
        "churn":              churn,
    })


def generate_all(ref_size=2000, cur_size=600):
    os.makedirs(config.DATA_DIR, exist_ok=True)
    ref = _make(ref_size, drift=False)
    cur = _make(cur_size, drift=True)
    ref.to_csv(config.REFERENCE_DATA_PATH, index=False)
    cur.to_csv(config.CURRENT_DATA_PATH,   index=False)
    print(f"Reference data saved: {len(ref)} rows")
    print(f"Current data saved:   {len(cur)} rows (drift injected)")


if __name__ == "__main__":
    generate_all()
