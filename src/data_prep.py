"""
data_prep.py
------------
Loads the raw customer data and prepares it for K-Means:
  - selects numeric feature columns
  - drops/reports missing values (baseline-first: no fancy imputation yet)
  - scales features (K-Means is distance-based, so scale is mandatory)

Everything here is deterministic given a fixed seed, satisfying the
"reproducible ML environment" prerequisite in the task brief.
"""

from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "customers.csv"

FEATURE_COLUMNS = [
    "annual_income",
    "spending_score",
    "purchase_frequency_per_month",
    "tenure_months",
    "age",
]


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"No data found at {path}. Run `python src/generate_data.py` first "
            "(or point this at your real dataset)."
        )
    return pd.read_csv(path)


def prepare_features(df: pd.DataFrame):
    """
    Returns:
        X_scaled: np.ndarray, scaled feature matrix used for clustering
        scaler:   fitted StandardScaler (needed to inverse_transform later)
        df_clean: the row-aligned dataframe actually used (post dropna)
    """
    missing = df[FEATURE_COLUMNS].isna().sum()
    if missing.sum() > 0:
        print("Missing values per column:\n", missing[missing > 0])
    df_clean = df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean[FEATURE_COLUMNS])
    return X_scaled, scaler, df_clean


if __name__ == "__main__":
    df = load_raw()
    X, scaler, df_clean = prepare_features(df)
    print(f"Loaded {len(df_clean)} rows, {X.shape[1]} features.")
    print("Feature means after scaling (should be ~0):", X.mean(axis=0).round(3))
