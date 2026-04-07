# Unsupervised Learning Pipeline: Clustering and Dimensionality Reduction

**Experiment ID:** exp_3

## Overview

This repository implements an unsupervised machine learning workflow on the classic Iris dataset, following a strict methodology:

1. **Data Loading** – Iris dataset (150 samples × 4 features)
2. **Normalisation** – L2 normalisation per sample (`sklearn.preprocessing.Normalizer`)
3. **KMeans Clustering** – `KMeans(n_clusters=3, random_state=42, n_init=10)`
4. **Silhouette Evaluation** – `silhouette_score` to measure cluster quality
5. **PCA Dimensionality Reduction** – `PCA(n_components=2)` on normalised data
6. **Explained Variance Plot** – Bar chart of per-component variance
7. **2D PCA Scatter** – Cluster colour-coded projection + true species (post-hoc)
8. **Silhouette vs. k** – Loop over k ∈ {2, 3, 4, 5, 6}, plot to identify optimal k
9. **Post-hoc Comparison** – Cross-tabulation of cluster assignments vs. true labels

## Expected Outcomes

| Criterion | Expected |
|-----------|----------|
| Silhouette score (k=3) | > 0.55 |
| PCA 2-component variance | ≥ 95% |
| Best k (by silhouette) | 3 |

## Project Structure

```
.
├── experiment.py          # Main experiment module
├── tests/
│   └── test_experiment.py # Pytest test suite
├── results/
│   ├── RESULTS.md         # Metrics and validation summary
│   ├── pca_explained_variance.png
│   ├── pca_clusters_scatter.png
│   └── silhouette_vs_k.png
├── requirements.txt
└── README.md
```

## Running the Experiment

```bash
pip install -r requirements.txt
python experiment.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Libraries Used

- `scikit-learn` – KMeans, Normalizer, PCA, silhouette_score (Context7 confirmed)
- `matplotlib` – All visualisations (Context7 confirmed)
- `numpy`, `pandas` – Data manipulation
