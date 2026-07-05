"""
generate_data.py
-----------------
Creates a reproducible, synthetic-but-realistic customer dataset and writes it
to data/customers.csv. Replace this step entirely with your own data loader
once you have real data -- everything downstream only cares about the
columns listed in FEATURE_COLUMNS inside data_prep.py.

Run:
    python src/generate_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N_CUSTOMERS = 600
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "customers.csv"


def generate_customers(n=N_CUSTOMERS, seed=SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Four latent, slightly overlapping customer archetypes so the task has
    # a genuine "find k" problem rather than a trivially obvious answer.
    archetypes = [
        # (n_share, income_mean, income_sd, spend_mean, spend_sd, freq_mean, freq_sd, tenure_mean, tenure_sd)
        (0.28, 25000, 6000, 20, 10, 2, 1.0, 8, 4),    # budget-conscious, infrequent
        (0.27, 45000, 9000, 55, 12, 6, 2.0, 20, 8),   # mainstream regulars
        (0.25, 90000, 15000, 40, 15, 3, 1.5, 12, 6),  # high income, low engagement
        (0.20, 70000, 12000, 85, 10, 12, 3.0, 30, 10),# premium loyalists
    ]

    rows = []
    for share, inc_m, inc_sd, sp_m, sp_sd, fr_m, fr_sd, tn_m, tn_sd in archetypes:
        k = int(round(n * share))
        income = rng.normal(inc_m, inc_sd, k)
        spending_score = rng.normal(sp_m, sp_sd, k)
        purchase_freq = rng.normal(fr_m, fr_sd, k)
        tenure_months = rng.normal(tn_m, tn_sd, k)
        age = rng.normal(38, 12, k)
        rows.append(pd.DataFrame({
            "annual_income": income,
            "spending_score": spending_score,
            "purchase_frequency_per_month": purchase_freq,
            "tenure_months": tenure_months,
            "age": age,
        }))

    df = pd.concat(rows, ignore_index=True)

    # Clean up to realistic, non-negative ranges
    df["annual_income"] = df["annual_income"].clip(lower=8000).round(0)
    df["spending_score"] = df["spending_score"].clip(0, 100).round(1)
    df["purchase_frequency_per_month"] = df["purchase_frequency_per_month"].clip(lower=0).round(1)
    df["tenure_months"] = df["tenure_months"].clip(lower=1).round(0)
    df["age"] = df["age"].clip(18, 75).round(0)

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "customer_id", [f"C{i:04d}" for i in range(1, len(df) + 1)])
    return df


if __name__ == "__main__":
    df = generate_customers()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUT_PATH}")
