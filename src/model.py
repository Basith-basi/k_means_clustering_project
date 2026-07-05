"""
model.py
--------
Step 1 & 2 of the task brief:
  1. Run K-Means with the chosen k on prepared data.
  2. Evaluate quality with silhouette and inertia.

We pick k by scanning a range, recording inertia (for the elbow) and
silhouette score (for actual validity), then choosing the k with the best
silhouette score, using inertia as a sanity check.
"""

from dataclasses import dataclass
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RANDOM_STATE = 42
K_RANGE = range(2, 9)


@dataclass
class KScanResult:
    k: int
    inertia: float
    silhouette: float


def scan_k(X, k_range=K_RANGE, random_state=RANDOM_STATE) -> list[KScanResult]:
    results = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        results.append(KScanResult(k=k, inertia=km.inertia_, silhouette=sil))
    return results


def best_k(results: list[KScanResult]) -> int:
    return max(results, key=lambda r: r.silhouette).k


def fit_kmeans(X, k: int, random_state: int = RANDOM_STATE) -> KMeans:
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    km.fit(X)
    return km


if __name__ == "__main__":
    from data_prep import load_raw, prepare_features

    df = load_raw()
    X, scaler, df_clean = prepare_features(df)

    results = scan_k(X)
    for r in results:
        print(f"k={r.k}: inertia={r.inertia:.1f}, silhouette={r.silhouette:.3f}")

    k = best_k(results)
    print(f"\nChosen k (best silhouette): {k}")

    km = fit_kmeans(X, k)
    print(f"Final inertia at k={k}: {km.inertia_:.1f}")
