"""
evaluate.py
-----------
Step 2 & 5 of the task brief:
  2. Evaluate quality with silhouette and inertia (plots).
  5. Check stability across seeds.

Stability is measured with Adjusted Rand Index (ARI) between the reference
clustering and clusterings refit with different random seeds. ARI close to
1.0 means the same partition of customers keeps re-emerging regardless of
initialization -- i.e. the structure is real, not a KMeans initialization
artifact.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless: no display server needed
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

PLOTS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "plots"


def plot_elbow_and_silhouette(scan_results, out_path: Path = None):
    ks = [r.k for r in scan_results]
    inertias = [r.inertia for r in scan_results]
    sils = [r.silhouette for r in scan_results]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(ks, inertias, marker="o")
    axes[0].set_title("Elbow curve (inertia vs k)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia (within-cluster SSE)")

    axes[1].plot(ks, sils, marker="o", color="darkorange")
    axes[1].set_title("Silhouette score vs k")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette score")

    fig.tight_layout()
    out_path = out_path or (PLOTS_DIR / "elbow_silhouette.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def stability_check(X, k: int, reference_seed: int = 42, other_seeds=(1, 7, 13, 99, 2024)):
    """
    Refits KMeans with several different random seeds and compares each
    resulting partition to the reference partition via Adjusted Rand Index.
    """
    ref_km = KMeans(n_clusters=k, n_init=10, random_state=reference_seed)
    ref_labels = ref_km.fit_predict(X)

    scores = {}
    for seed in other_seeds:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X)
        ari = adjusted_rand_score(ref_labels, labels)
        scores[seed] = ari
    return scores


if __name__ == "__main__":
    from data_prep import load_raw, prepare_features
    from model import scan_k, best_k

    df = load_raw()
    X, scaler, df_clean = prepare_features(df)

    results = scan_k(X)
    path = plot_elbow_and_silhouette(results)
    print(f"Saved elbow/silhouette plot to {path}")

    k = best_k(results)
    scores = stability_check(X, k)
    print(f"Stability (ARI vs reference seed) at k={k}:")
    for seed, ari in scores.items():
        print(f"  seed={seed}: ARI={ari:.3f}")
    print(f"Mean ARI: {np.mean(list(scores.values())):.3f}")
