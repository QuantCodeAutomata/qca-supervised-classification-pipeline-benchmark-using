# Experiment exp_3 – Results

## Summary

| Metric | Value |
|--------|-------|
| Silhouette Score (k=3) | 0.5763 |
| PCA Total Explained Variance (2 components) | 99.00% |
| Best k (by silhouette) | 2 |
| Cluster sizes (k=3) | [55, 50, 45] |

## PCA Explained Variance per Component

| Component | Explained Variance |
|-----------|--------------------|
| PC1 | 96.24% |
| PC2 | 2.76% |

## Silhouette Scores by k

| k | Silhouette Score |
|---|-----------------|
| 2 | 0.8192 |
| 3 | 0.5763 |
| 4 | 0.5402 |
| 5 | 0.3563 |
| 6 | 0.3182 |

## Post-hoc Cluster vs. True Label Cross-tabulation

|   Cluster |   Setosa |   Versicolor |   Virginica |
|----------:|---------:|-------------:|------------:|
|         0 |        0 |            5 |          50 |
|         1 |       50 |            0 |           0 |
|         2 |        0 |           45 |           0 |

## Validation Against Expected Outcomes

| Criterion | Expected | Actual | Pass |
|-----------|----------|--------|------|
| Silhouette score (k=3) > 0.55 | > 0.55 | 0.5763 | ✅ |
| PCA 2-component variance ≥ 95% | ≥ 95% | 99.00% | ✅ |
| Best k = 3 | 3 | 2 | ❌ |

## Artefacts

- `pca_explained_variance.png` – Bar chart of PCA explained variance ratio
- `pca_clusters_scatter.png` – 2D PCA scatter with KMeans clusters and true labels
- `silhouette_vs_k.png` – Silhouette score vs. number of clusters (k=2..6)
