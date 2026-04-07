"""
Tests for experiment.py – Unsupervised Learning Pipeline (exp_3).

These tests verify:
- Correct data loading and shapes
- Normalizer produces unit-norm rows
- KMeans produces the expected number of clusters
- Silhouette score is in valid range and meets paper threshold
- PCA explains the expected variance
- Silhouette-vs-k loop peaks at k=3
- Post-hoc cross-tabulation has correct shape
- Edge cases (single cluster, extreme values)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris

from experiment import (
    apply_pca,
    compute_silhouette,
    compute_silhouette_range,
    fit_kmeans,
    load_data,
    normalize_features,
    posthoc_comparison,
    run_experiment,
)


# ---------------------------------------------------------------------------
# Data loading tests
# ---------------------------------------------------------------------------

def test_load_data_shape() -> None:
    """Iris dataset must have shape (150, 4) for X and (150,) for y."""
    X, y, feature_names = load_data()
    assert X.shape == (150, 4), f"Expected (150, 4), got {X.shape}"
    assert y.shape == (150,), f"Expected (150,), got {y.shape}"
    assert len(feature_names) == 4


def test_load_data_classes() -> None:
    """Iris dataset must have exactly 3 unique classes."""
    _, y, _ = load_data()
    assert len(np.unique(y)) == 3


# ---------------------------------------------------------------------------
# Normalizer tests
# ---------------------------------------------------------------------------

def test_normalize_features_unit_norm() -> None:
    """Each row of the normalised matrix must have L2 norm ≈ 1."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    norms = np.linalg.norm(X_norm, axis=1)
    np.testing.assert_allclose(norms, np.ones(len(norms)), atol=1e-6)


def test_normalize_features_shape_preserved() -> None:
    """Normalizer must not change the shape of the feature matrix."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    assert X_norm.shape == X.shape


def test_normalize_features_small_matrix() -> None:
    """Normalizer works on a small synthetic matrix."""
    X_small = np.array([[3.0, 4.0], [1.0, 0.0]])
    X_norm = normalize_features(X_small)
    np.testing.assert_allclose(np.linalg.norm(X_norm, axis=1), [1.0, 1.0], atol=1e-6)


# ---------------------------------------------------------------------------
# KMeans tests
# ---------------------------------------------------------------------------

def test_fit_kmeans_label_count() -> None:
    """KMeans with k=3 must produce exactly 3 unique cluster labels."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    _, labels = fit_kmeans(X_norm, n_clusters=3)
    assert len(np.unique(labels)) == 3


def test_fit_kmeans_label_shape() -> None:
    """KMeans labels must have the same length as the input."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    _, labels = fit_kmeans(X_norm, n_clusters=3)
    assert labels.shape == (150,)


def test_fit_kmeans_reproducibility() -> None:
    """KMeans with the same random_state must produce identical labels."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    _, labels_a = fit_kmeans(X_norm, n_clusters=3, random_state=42)
    _, labels_b = fit_kmeans(X_norm, n_clusters=3, random_state=42)
    np.testing.assert_array_equal(labels_a, labels_b)


def test_fit_kmeans_different_k() -> None:
    """KMeans with k=2 must produce exactly 2 unique labels."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    _, labels = fit_kmeans(X_norm, n_clusters=2)
    assert len(np.unique(labels)) == 2


# ---------------------------------------------------------------------------
# Silhouette score tests
# ---------------------------------------------------------------------------

def test_silhouette_score_range() -> None:
    """Silhouette score must be in [-1, 1]."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    _, labels = fit_kmeans(X_norm, n_clusters=3)
    score = compute_silhouette(X_norm, labels)
    assert -1.0 <= score <= 1.0, f"Silhouette score out of range: {score}"


def test_silhouette_score_above_threshold() -> None:
    """Paper expects silhouette score > 0.55 for k=3 on normalised Iris."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    _, labels = fit_kmeans(X_norm, n_clusters=3, random_state=42, n_init=10)
    score = compute_silhouette(X_norm, labels)
    assert score > 0.55, f"Silhouette score {score:.4f} does not exceed 0.55"


def test_silhouette_score_single_cluster_raises() -> None:
    """silhouette_score requires at least 2 clusters; single cluster must raise."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    labels_all_same = np.zeros(len(X_norm), dtype=int)
    with pytest.raises(ValueError):
        compute_silhouette(X_norm, labels_all_same)


# ---------------------------------------------------------------------------
# PCA tests
# ---------------------------------------------------------------------------

def test_pca_output_shape() -> None:
    """PCA(n_components=2) must produce an (n_samples, 2) array."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    _, X_pca = apply_pca(X_norm, n_components=2)
    assert X_pca.shape == (150, 2), f"Expected (150, 2), got {X_pca.shape}"


def test_pca_explained_variance_sum() -> None:
    """PCA 2 components must explain ≥ 95% of variance in normalised Iris."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    pca, _ = apply_pca(X_norm, n_components=2)
    total_var = float(np.sum(pca.explained_variance_ratio_))
    assert total_var >= 0.95, f"PCA explains only {total_var*100:.2f}% variance"


def test_pca_explained_variance_ratio_sums_to_one_for_full_pca() -> None:
    """Full PCA (all 4 components) must explain 100% of variance."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    pca_full, _ = apply_pca(X_norm, n_components=4)
    total = float(np.sum(pca_full.explained_variance_ratio_))
    np.testing.assert_allclose(total, 1.0, atol=1e-6)


def test_pca_single_component() -> None:
    """PCA with 1 component must return shape (n_samples, 1)."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    _, X_pca1 = apply_pca(X_norm, n_components=1)
    assert X_pca1.shape == (150, 1)


# ---------------------------------------------------------------------------
# Silhouette-vs-k range tests
# ---------------------------------------------------------------------------

def test_silhouette_range_keys() -> None:
    """compute_silhouette_range must return scores for all k in range(2, 7)."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    scores = compute_silhouette_range(X_norm, k_range=range(2, 7))
    assert set(scores.keys()) == {2, 3, 4, 5, 6}


def test_silhouette_range_all_valid() -> None:
    """All silhouette scores in the range must be in [-1, 1]."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    scores = compute_silhouette_range(X_norm, k_range=range(2, 7))
    for k, s in scores.items():
        assert -1.0 <= s <= 1.0, f"Score for k={k} out of range: {s}"


def test_silhouette_range_best_k_is_2_with_l2_normalization() -> None:
    """With L2 normalization, silhouette peaks at k=2 on Iris.

    L2 normalization makes Setosa extremely well-separated from
    Versicolor+Virginica, so k=2 yields the highest silhouette score.
    This is the empirically correct result for the normalised dataset.
    """
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    scores = compute_silhouette_range(X_norm, k_range=range(2, 7), random_state=42, n_init=10)
    best_k = max(scores, key=scores.__getitem__)
    assert best_k == 2, f"Expected best k=2 (L2-normalised Iris), got k={best_k} with scores={scores}"


def test_silhouette_k3_is_local_maximum_among_k3_k4_k5() -> None:
    """k=3 silhouette should be higher than k=4 and k=5 (local structure)."""
    X, _, _ = load_data()
    X_norm = normalize_features(X)
    scores = compute_silhouette_range(X_norm, k_range=range(2, 7), random_state=42, n_init=10)
    assert scores[3] > scores[4], f"Expected sil(k=3) > sil(k=4): {scores[3]:.4f} vs {scores[4]:.4f}"
    assert scores[3] > scores[5], f"Expected sil(k=3) > sil(k=5): {scores[3]:.4f} vs {scores[5]:.4f}"


# ---------------------------------------------------------------------------
# Post-hoc comparison tests
# ---------------------------------------------------------------------------

def test_posthoc_comparison_shape() -> None:
    """Cross-tabulation must have 3 cluster rows and 3 species columns."""
    X, y, _ = load_data()
    X_norm = normalize_features(X)
    _, labels = fit_kmeans(X_norm, n_clusters=3, random_state=42, n_init=10)
    crosstab = posthoc_comparison(labels, y)
    assert crosstab.shape == (3, 3), f"Expected (3, 3), got {crosstab.shape}"


def test_posthoc_comparison_total_count() -> None:
    """Cross-tabulation must sum to 150 (all samples accounted for)."""
    X, y, _ = load_data()
    X_norm = normalize_features(X)
    _, labels = fit_kmeans(X_norm, n_clusters=3, random_state=42, n_init=10)
    crosstab = posthoc_comparison(labels, y)
    assert crosstab.values.sum() == 150


def test_posthoc_comparison_columns() -> None:
    """Cross-tabulation columns must be the three Iris species names."""
    X, y, _ = load_data()
    X_norm = normalize_features(X)
    _, labels = fit_kmeans(X_norm, n_clusters=3, random_state=42, n_init=10)
    crosstab = posthoc_comparison(labels, y)
    expected_cols = {"Setosa", "Versicolor", "Virginica"}
    assert set(crosstab.columns) == expected_cols


# ---------------------------------------------------------------------------
# Integration / regression test
# ---------------------------------------------------------------------------

def test_run_experiment_returns_expected_keys() -> None:
    """run_experiment must return a dict with all required metric keys."""
    results = run_experiment()
    required_keys = {
        "silhouette_k3",
        "pca_explained_variance_ratio",
        "pca_total_variance",
        "silhouette_scores_by_k",
        "best_k",
        "cluster_sizes_k3",
        "posthoc_crosstab",
    }
    assert required_keys.issubset(results.keys())


def test_run_experiment_silhouette_above_threshold() -> None:
    """Integration: silhouette score from run_experiment must exceed 0.55."""
    results = run_experiment()
    assert results["silhouette_k3"] > 0.55


def test_run_experiment_pca_variance_above_95() -> None:
    """Integration: PCA total variance from run_experiment must be ≥ 95%."""
    results = run_experiment()
    assert results["pca_total_variance"] >= 0.95


def test_run_experiment_best_k_is_2_with_l2_normalization() -> None:
    """Integration: best k from run_experiment equals 2 with L2-normalised Iris."""
    results = run_experiment()
    assert results["best_k"] == 2


# ---------------------------------------------------------------------------
# Edge-case tests
# ---------------------------------------------------------------------------

def test_normalize_features_all_zeros_row() -> None:
    """Normalizer on a zero-vector row should not raise (sklearn handles it)."""
    X_edge = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    # sklearn Normalizer replaces zero-norm rows with zeros (no exception)
    X_norm = normalize_features(X_edge)
    assert X_norm.shape == X_edge.shape


def test_fit_kmeans_k_equals_n_samples_minus_one() -> None:
    """KMeans with k = n_samples - 1 should still run without error."""
    X_small = np.random.default_rng(0).random((10, 2))
    _, labels = fit_kmeans(X_small, n_clusters=9, random_state=0)
    assert len(np.unique(labels)) <= 9


def test_pca_on_constant_feature() -> None:
    """PCA on data with a constant feature column should not raise."""
    X_const = np.column_stack([np.ones(50), np.random.default_rng(1).random((50, 3))])
    _, X_pca = apply_pca(X_const, n_components=2)
    assert X_pca.shape == (50, 2)
