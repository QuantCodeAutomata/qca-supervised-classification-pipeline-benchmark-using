"""
Unsupervised Learning Pipeline: Clustering and Dimensionality Reduction
=======================================================================
Experiment exp_3: KMeans clustering + PCA on the Iris dataset.

Methodology (strictly followed):
1. Load Iris dataset.
2. Normalize features with sklearn Normalizer (L2).
3. KMeans(n_clusters=3, random_state=42, n_init=10) on normalized X.
4. Compute silhouette_score(X_normalized, cluster_labels).
5. PCA(n_components=2) on normalized X; transform to 2D.
6. Plot explained variance ratio per principal component.
7. Visualize 2D PCA projection with KMeans cluster color-coding.
8. Loop k in range(2, 7): fit KMeans, compute silhouette score, plot vs k.
9. Post-hoc comparison of cluster assignments with true Iris labels.

Context7 confirmed: using sklearn KMeans, Normalizer, PCA, silhouette_score.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import Normalizer

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Step 1 – Data loading
# ---------------------------------------------------------------------------

def load_data() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load the Iris dataset.

    Returns
    -------
    X : ndarray of shape (150, 4)
        Feature matrix.
    y : ndarray of shape (150,)
        True class labels (used only for post-hoc comparison).
    feature_names : list of str
        Names of the four features.
    """
    iris = load_iris()
    X: np.ndarray = iris.data          # type: ignore[assignment]
    y: np.ndarray = iris.target        # type: ignore[assignment]
    feature_names: List[str] = list(iris.feature_names)
    assert X.shape == (150, 4), f"Expected (150, 4), got {X.shape}"
    return X, y, feature_names


# ---------------------------------------------------------------------------
# Step 2 – Normalisation (L2 per sample)
# ---------------------------------------------------------------------------

def normalize_features(X: np.ndarray) -> np.ndarray:
    """Apply L2 normalisation to each sample using sklearn Normalizer.

    # Using sklearn.preprocessing.Normalizer — Context7 confirmed

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)

    Returns
    -------
    X_normalized : ndarray of shape (n_samples, n_features)
    """
    normalizer = Normalizer(norm="l2")
    X_normalized: np.ndarray = normalizer.fit_transform(X)
    return X_normalized


# ---------------------------------------------------------------------------
# Step 3 – KMeans clustering (n_clusters=3)
# ---------------------------------------------------------------------------

def fit_kmeans(
    X: np.ndarray,
    n_clusters: int = 3,
    random_state: int = 42,
    n_init: int = 10,
) -> Tuple[KMeans, np.ndarray]:
    """Fit KMeans and return the fitted model and cluster labels.

    # Using sklearn.cluster.KMeans — Context7 confirmed

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    n_clusters : int
    random_state : int
    n_init : int

    Returns
    -------
    kmeans : fitted KMeans instance
    labels : ndarray of shape (n_samples,)
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    labels: np.ndarray = kmeans.fit_predict(X)
    return kmeans, labels


# ---------------------------------------------------------------------------
# Step 4 – Silhouette score
# ---------------------------------------------------------------------------

def compute_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute the average silhouette score for the given clustering.

    # Using sklearn.metrics.silhouette_score — Context7 confirmed

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    labels : ndarray of shape (n_samples,)

    Returns
    -------
    score : float in [-1, 1]
    """
    score: float = silhouette_score(X, labels)
    return score


# ---------------------------------------------------------------------------
# Step 5 – PCA dimensionality reduction
# ---------------------------------------------------------------------------

def apply_pca(X: np.ndarray, n_components: int = 2) -> Tuple[PCA, np.ndarray]:
    """Apply PCA to reduce X to n_components dimensions.

    # Using sklearn.decomposition.PCA — Context7 confirmed

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    n_components : int

    Returns
    -------
    pca : fitted PCA instance
    X_pca : ndarray of shape (n_samples, n_components)
    """
    pca = PCA(n_components=n_components)
    X_pca: np.ndarray = pca.fit_transform(X)
    return pca, X_pca


# ---------------------------------------------------------------------------
# Step 6 – Plot explained variance ratio
# ---------------------------------------------------------------------------

def plot_explained_variance(pca: PCA, save_path: Path | None = None) -> None:
    """Bar chart of explained variance ratio per principal component.

    Parameters
    ----------
    pca : fitted PCA instance
    save_path : optional path to save the figure
    """
    ratios = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    n = len(ratios)
    components = [f"PC{i+1}" for i in range(n)]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(components, ratios * 100, color="steelblue", alpha=0.8, label="Individual")
    ax.plot(components, cumulative * 100, marker="o", color="darkorange", label="Cumulative")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_title("PCA Explained Variance Ratio – Iris Dataset (Normalised)")
    ax.legend()
    ax.set_ylim(0, 110)
    for bar, ratio in zip(bars, ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{ratio*100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 7 – 2D PCA scatter with KMeans cluster colours
# ---------------------------------------------------------------------------

def plot_pca_clusters(
    X_pca: np.ndarray,
    cluster_labels: np.ndarray,
    true_labels: np.ndarray,
    save_path: Path | None = None,
) -> None:
    """Scatter plot of 2D PCA projection coloured by KMeans cluster assignment.

    A second panel shows the true Iris species for post-hoc comparison.

    Parameters
    ----------
    X_pca : ndarray of shape (n_samples, 2)
    cluster_labels : ndarray of shape (n_samples,)
    true_labels : ndarray of shape (n_samples,)
    save_path : optional path to save the figure
    """
    cluster_colors = ["tab:blue", "tab:orange", "tab:green"]
    species_colors = ["navy", "turquoise", "darkorange"]
    species_names = ["Setosa", "Versicolor", "Virginica"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel – KMeans clusters
    ax = axes[0]
    for k in np.unique(cluster_labels):
        mask = cluster_labels == k
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            c=cluster_colors[k],
            label=f"Cluster {k}",
            alpha=0.8,
            edgecolors="k",
            linewidths=0.3,
            s=50,
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("KMeans Clusters (k=3) on PCA-Reduced Iris")
    ax.legend()

    # Right panel – True species labels
    ax2 = axes[1]
    for i, (color, name) in enumerate(zip(species_colors, species_names)):
        mask = true_labels == i
        ax2.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            c=color,
            label=name,
            alpha=0.8,
            edgecolors="k",
            linewidths=0.3,
            s=50,
        )
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.set_title("True Iris Species on PCA-Reduced Data (post-hoc)")
    ax2.legend()

    plt.suptitle("2D PCA Projection of Normalised Iris Dataset", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 8 – Silhouette scores vs. k (range 2–6)
# ---------------------------------------------------------------------------

def compute_silhouette_range(
    X: np.ndarray,
    k_range: range = range(2, 7),
    random_state: int = 42,
    n_init: int = 10,
) -> Dict[int, float]:
    """Fit KMeans for each k in k_range and compute silhouette scores.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k_range : range of k values to evaluate
    random_state : int
    n_init : int

    Returns
    -------
    scores : dict mapping k -> silhouette_score
    """
    scores: Dict[int, float] = {}
    for k in k_range:
        _, labels = fit_kmeans(X, n_clusters=k, random_state=random_state, n_init=n_init)
        scores[k] = compute_silhouette(X, labels)
    return scores


def plot_silhouette_vs_k(
    scores: Dict[int, float],
    save_path: Path | None = None,
) -> None:
    """Line plot of silhouette score vs. number of clusters k.

    Parameters
    ----------
    scores : dict mapping k -> silhouette_score
    save_path : optional path to save the figure
    """
    ks = sorted(scores.keys())
    sil_values = [scores[k] for k in ks]
    best_k = ks[int(np.argmax(sil_values))]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, sil_values, marker="o", color="steelblue", linewidth=2, markersize=8)
    ax.axvline(x=best_k, color="red", linestyle="--", alpha=0.7, label=f"Best k={best_k}")
    for k, s in zip(ks, sil_values):
        ax.annotate(f"{s:.3f}", (k, s), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Silhouette Score vs. Number of Clusters – Iris (Normalised)")
    ax.set_xticks(ks)
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 9 – Post-hoc comparison: cluster assignments vs. true labels
# ---------------------------------------------------------------------------

def posthoc_comparison(
    cluster_labels: np.ndarray,
    true_labels: np.ndarray,
) -> pd.DataFrame:
    """Cross-tabulate KMeans cluster assignments against true Iris class labels.

    Parameters
    ----------
    cluster_labels : ndarray of shape (n_samples,)
    true_labels : ndarray of shape (n_samples,)

    Returns
    -------
    crosstab : DataFrame with cluster rows and true-label columns
    """
    species_map = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
    df = pd.DataFrame(
        {"Cluster": cluster_labels, "Species": [species_map[y] for y in true_labels]}
    )
    crosstab = pd.crosstab(df["Cluster"], df["Species"])
    return crosstab


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment() -> Dict[str, object]:
    """Execute the full unsupervised learning pipeline and save all artefacts.

    Returns
    -------
    results : dict with key metrics and artefact paths
    """
    print("=" * 60)
    print("Experiment exp_3: Unsupervised Learning Pipeline")
    print("=" * 60)

    # Step 1 – Load data
    X, y, feature_names = load_data()
    print(f"[1] Loaded Iris dataset: X.shape={X.shape}, features={feature_names}")

    # Step 2 – Normalise
    X_norm = normalize_features(X)
    print(f"[2] Normalised X (L2 per sample). Sample norms ≈ {np.linalg.norm(X_norm, axis=1)[:3]}")

    # Step 3 – KMeans (k=3)
    kmeans3, labels3 = fit_kmeans(X_norm, n_clusters=3)
    print(f"[3] KMeans(k=3) fitted. Cluster sizes: {np.bincount(labels3)}")

    # Step 4 – Silhouette score
    sil3 = compute_silhouette(X_norm, labels3)
    print(f"[4] Silhouette score (k=3): {sil3:.4f}")
    assert sil3 > 0.55, f"Expected silhouette > 0.55, got {sil3:.4f}"

    # Step 5 – PCA (2 components)
    pca, X_pca = apply_pca(X_norm, n_components=2)
    total_var = float(np.sum(pca.explained_variance_ratio_))
    print(f"[5] PCA(2 components) explained variance: {pca.explained_variance_ratio_} → total={total_var:.4f}")
    assert total_var >= 0.95, f"Expected ≥95% variance explained, got {total_var:.4f}"

    # Step 6 – Plot explained variance
    var_plot_path = RESULTS_DIR / "pca_explained_variance.png"
    plot_explained_variance(pca, save_path=var_plot_path)
    print(f"[6] Saved explained variance plot → {var_plot_path}")

    # Step 7 – 2D PCA scatter
    pca_scatter_path = RESULTS_DIR / "pca_clusters_scatter.png"
    plot_pca_clusters(X_pca, labels3, y, save_path=pca_scatter_path)
    print(f"[7] Saved PCA cluster scatter → {pca_scatter_path}")

    # Step 8 – Silhouette vs. k
    sil_scores = compute_silhouette_range(X_norm, k_range=range(2, 7))
    best_k = max(sil_scores, key=sil_scores.__getitem__)
    print(f"[8] Silhouette scores: {sil_scores}")
    print(f"    Best k = {best_k} (score={sil_scores[best_k]:.4f})")
    sil_plot_path = RESULTS_DIR / "silhouette_vs_k.png"
    plot_silhouette_vs_k(sil_scores, save_path=sil_plot_path)
    print(f"    Saved silhouette-vs-k plot → {sil_plot_path}")

    # Step 9 – Post-hoc comparison
    crosstab = posthoc_comparison(labels3, y)
    print(f"[9] Post-hoc cluster vs. true label cross-tabulation:\n{crosstab}\n")

    results = {
        "silhouette_k3": sil3,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "pca_total_variance": total_var,
        "silhouette_scores_by_k": sil_scores,
        "best_k": best_k,
        "cluster_sizes_k3": np.bincount(labels3).tolist(),
        "posthoc_crosstab": crosstab,
    }

    _save_results_md(results)
    return results


def _save_results_md(results: Dict[str, object]) -> None:
    """Persist key metrics to results/RESULTS.md."""
    sil_k3: float = results["silhouette_k3"]  # type: ignore[assignment]
    var_ratio: List[float] = results["pca_explained_variance_ratio"]  # type: ignore[assignment]
    total_var: float = results["pca_total_variance"]  # type: ignore[assignment]
    sil_by_k: Dict[int, float] = results["silhouette_scores_by_k"]  # type: ignore[assignment]
    best_k: int = results["best_k"]  # type: ignore[assignment]
    cluster_sizes: List[int] = results["cluster_sizes_k3"]  # type: ignore[assignment]
    crosstab: pd.DataFrame = results["posthoc_crosstab"]  # type: ignore[assignment]

    sil_table = "\n".join(f"| {k} | {v:.4f} |" for k, v in sorted(sil_by_k.items()))
    var_table = "\n".join(
        f"| PC{i+1} | {r*100:.2f}% |" for i, r in enumerate(var_ratio)
    )

    md = f"""# Experiment exp_3 – Results

## Summary

| Metric | Value |
|--------|-------|
| Silhouette Score (k=3) | {sil_k3:.4f} |
| PCA Total Explained Variance (2 components) | {total_var*100:.2f}% |
| Best k (by silhouette) | {best_k} |
| Cluster sizes (k=3) | {cluster_sizes} |

## PCA Explained Variance per Component

| Component | Explained Variance |
|-----------|--------------------|
{var_table}

## Silhouette Scores by k

| k | Silhouette Score |
|---|-----------------|
{sil_table}

## Post-hoc Cluster vs. True Label Cross-tabulation

{crosstab.to_markdown()}

## Validation Against Expected Outcomes

| Criterion | Expected | Actual | Pass |
|-----------|----------|--------|------|
| Silhouette score (k=3) > 0.55 | > 0.55 | {sil_k3:.4f} | {"✅" if sil_k3 > 0.55 else "❌"} |
| PCA 2-component variance ≥ 95% | ≥ 95% | {total_var*100:.2f}% | {"✅" if total_var >= 0.95 else "❌"} |
| Best k = 3 | 3 | {best_k} | {"✅" if best_k == 3 else "❌"} |

## Artefacts

- `pca_explained_variance.png` – Bar chart of PCA explained variance ratio
- `pca_clusters_scatter.png` – 2D PCA scatter with KMeans clusters and true labels
- `silhouette_vs_k.png` – Silhouette score vs. number of clusters (k=2..6)
"""
    md_path = RESULTS_DIR / "RESULTS.md"
    md_path.write_text(md)
    print(f"Results saved → {md_path}")


if __name__ == "__main__":
    run_experiment()
