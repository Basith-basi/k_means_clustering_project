"""
main.py
-------
End-to-end pipeline satisfying every "Definition of Done" item in the task
brief. Running this one file reproduces the whole task, in order:

  1. Load prepared, scaled data.
  2. Run K-Means across a range of k; evaluate with silhouette + inertia.
  3. Pick k, fit the final model.
  4. Check cluster stability across random seeds.
  5. Profile clusters and name them in business terms.
  6. Recommend an action per segment.
  7. Save the model, plots, and a CSV report to outputs/.

Run:
    cd kmeans_customer_segmentation
    python src/main.py
"""

import argparse
import json
from pathlib import Path
import joblib
import numpy as np

from data_prep import load_raw, prepare_features
from model import scan_k, best_k, fit_kmeans, RANDOM_STATE
from evaluate import plot_elbow_and_silhouette, stability_check
from profile_clusters import build_cluster_profile, name_and_recommend, plot_cluster_scatter

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
MODELS_DIR = OUTPUTS / "models"
REPORTS_DIR = OUTPUTS / "reports"


def run_pipeline(manual_k: int = None):
    print("=" * 60)
    print("STEP 1-2: Load data, scan k, evaluate silhouette & inertia")
    print("=" * 60)
    df_raw = load_raw()
    X, scaler, df_clean = prepare_features(df_raw)
    print(f"Prepared {len(df_clean)} customers, {X.shape[1]} features.\n")

    scan_results = scan_k(X)
    for r in scan_results:
        print(f"  k={r.k}: inertia={r.inertia:8.1f}  silhouette={r.silhouette:.3f}")

    auto_k = best_k(scan_results)
    if manual_k is not None:
        k = manual_k
        print(f"\nAuto-suggested k (max silhouette) = {auto_k}, "
              f"but using --k {k} instead (business/elbow override).\n")
    else:
        k = auto_k
        print(f"\nSelected k = {k} (highest silhouette score)\n")

    plot_path = plot_elbow_and_silhouette(scan_results)
    print(f"Saved elbow/silhouette chart -> {plot_path}\n")

    print("=" * 60)
    print("STEP: Fit final model at chosen k")
    print("=" * 60)
    km = fit_kmeans(X, k, random_state=RANDOM_STATE)
    final_sil = [r.silhouette for r in scan_results if r.k == k][0]
    print(f"Final model: k={k}, inertia={km.inertia_:.1f}, silhouette={final_sil:.3f}\n")

    print("=" * 60)
    print("STEP 5: Stability check across seeds (Adjusted Rand Index)")
    print("=" * 60)
    stability = stability_check(X, k, reference_seed=RANDOM_STATE)
    for seed, ari in stability.items():
        print(f"  vs seed={seed}: ARI={ari:.3f}")
    mean_ari = float(np.mean(list(stability.values())))
    print(f"  mean ARI = {mean_ari:.3f}  "
          f"({'STABLE' if mean_ari > 0.8 else 'CHECK: moderate/low stability'})\n")

    print("=" * 60)
    print("STEP 3-4-6: Profile, name, and recommend actions per cluster")
    print("=" * 60)
    profile = build_cluster_profile(df_clean, km.labels_)
    named_profile = name_and_recommend(profile)
    print(named_profile[["n_customers", "pct_of_base", "segment_name",
                          "recommended_action"]].to_string())
    print()

    scatter_path = plot_cluster_scatter(df_clean, km.labels_)
    print(f"Saved cluster scatter plot -> {scatter_path}")

    # ---- Save all deliverables ----
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump({"model": km, "scaler": scaler, "k": k}, MODELS_DIR / "kmeans_model.joblib")

    named_profile.to_csv(REPORTS_DIR / "cluster_profiles.csv")

    df_out = df_clean.copy()
    df_out["cluster"] = km.labels_
    df_out["segment_name"] = df_out["cluster"].map(named_profile["segment_name"])
    df_out.to_csv(REPORTS_DIR / "customers_with_segments.csv", index=False)

    summary = {
        "k": k,
        "silhouette_score": round(final_sil, 4),
        "inertia": round(float(km.inertia_), 2),
        "mean_stability_ari": round(mean_ari, 4),
        "n_customers": len(df_clean),
        "segments": {
            str(idx): {
                "segment_name": row["segment_name"],
                "n_customers": int(row["n_customers"]),
                "pct_of_base": float(row["pct_of_base"]),
                "recommended_action": row["recommended_action"],
            }
            for idx, row in named_profile.iterrows()
        },
    }
    with open(REPORTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved model      -> {MODELS_DIR / 'kmeans_model.joblib'}")
    print(f"Saved profile    -> {REPORTS_DIR / 'cluster_profiles.csv'}")
    print(f"Saved segmented data -> {REPORTS_DIR / 'customers_with_segments.csv'}")
    print(f"Saved summary    -> {REPORTS_DIR / 'summary.json'}")
    print("\nDONE. All Definition-of-Done items produced.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run K-Means customer segmentation pipeline.")
    parser.add_argument("--k", type=int, default=None,
                         help="Override auto-selected k (e.g. --k 4) with a business/elbow choice.")
    args = parser.parse_args()
    run_pipeline(manual_k=args.k)
