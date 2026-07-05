"""
profile_clusters.py
--------------------
Step 3, 4 & 6 of the task brief:
  3. Profile each cluster's defining characteristics.
  4. Name clusters in business terms.
  6. Recommend an action per segment.

This module deliberately avoids hardcoding cluster IDs -> names, because
cluster IDs are arbitrary and can flip between runs. Instead it names each
cluster from its *actual* feature statistics relative to the population, so
naming stays correct even if k or the seed changes.
"""

from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_prep import FEATURE_COLUMNS

REPORTS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "reports"
PLOTS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "plots"


def build_cluster_profile(df_clean: pd.DataFrame, labels) -> pd.DataFrame:
    df = df_clean.copy()
    df["cluster"] = labels

    profile = df.groupby("cluster")[FEATURE_COLUMNS].mean().round(1)
    profile["n_customers"] = df.groupby("cluster").size()
    profile["pct_of_base"] = (profile["n_customers"] / len(df) * 100).round(1)
    return profile.sort_index()


def name_and_recommend(profile: pd.DataFrame) -> pd.DataFrame:
    """
    Names each cluster and assigns a recommended action, driven by where
    that cluster sits relative to the overall population median on income,
    spending, frequency and tenure.
    """
    med_income = profile["annual_income"].median()
    med_spend = profile["spending_score"].median()
    med_freq = profile["purchase_frequency_per_month"].median()
    med_tenure = profile["tenure_months"].median()

    names, actions = [], []
    for cluster_id, row in profile.iterrows():
        high_income = row["annual_income"] >= med_income
        high_spend = row["spending_score"] >= med_spend
        high_freq = row["purchase_frequency_per_month"] >= med_freq
        high_tenure = row["tenure_months"] >= med_tenure

        if high_income and high_spend and high_freq:
            name = "Premium Loyalists"
            action = "Protect with VIP perks, early access, and a dedicated retention track."
        elif high_income and not high_spend:
            name = "Affluent but Disengaged"
            action = "Run targeted campaigns highlighting premium offerings to unlock latent spend."
        elif not high_income and high_freq and high_tenure:
            name = "Loyal Value Shoppers"
            action = "Reward loyalty with tiered discounts and referral incentives; keep frequency high."
        elif not high_income and not high_freq:
            name = "Budget-Conscious Occasionals"
            action = "Use low-cost re-engagement (email, limited-time discounts) rather than heavy investment."
        else:
            name = "Mainstream Regulars"
            action = "Grow wallet share via cross-sell and bundle offers; nurture toward loyalty tier."

        names.append(name)
        actions.append(action)

    profile = profile.copy()
    profile["segment_name"] = names
    profile["recommended_action"] = actions
    return profile


def plot_cluster_scatter(df_clean: pd.DataFrame, labels, out_path: Path = None):
    df = df_clean.copy()
    df["cluster"] = labels.astype(str)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.scatterplot(
        data=df, x="annual_income", y="spending_score",
        hue="cluster", palette="tab10", s=45, alpha=0.8, ax=ax
    )
    ax.set_title("Customer segments: income vs spending score")
    fig.tight_layout()

    out_path = out_path or (PLOTS_DIR / "cluster_scatter.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    from data_prep import load_raw, prepare_features
    from model import scan_k, best_k, fit_kmeans

    df = load_raw()
    X, scaler, df_clean = prepare_features(df)
    results = scan_k(X)
    k = best_k(results)
    km = fit_kmeans(X, k)

    profile = build_cluster_profile(df_clean, km.labels_)
    named = name_and_recommend(profile)
    print(named[["n_customers", "pct_of_base", "segment_name", "recommended_action"]])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    named.to_csv(REPORTS_DIR / "cluster_profiles.csv")

    path = plot_cluster_scatter(df_clean, km.labels_)
    print(f"Saved scatter plot to {path}")
