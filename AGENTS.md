# Repository Knowledge – qca-supervised-classification-pipeline-benchmark-using

## Project Purpose
Experiment exp_3: Unsupervised Learning Pipeline (KMeans + PCA) on the Iris dataset.

## Key Files
- `experiment.py` – Main module; all pipeline steps as individual functions + `run_experiment()`
- `tests/test_experiment.py` – Pytest suite covering unit, integration, and edge-case tests
- `results/RESULTS.md` – Auto-generated metrics after running `experiment.py`

## Methodology Notes
- Uses `sklearn.preprocessing.Normalizer` (L2, NOT StandardScaler) as specified
- KMeans: `n_clusters=3, random_state=42, n_init=10`
- PCA: `n_components=2`, fit on normalised data
- Silhouette loop: `range(2, 7)` (k = 2, 3, 4, 5, 6)
- All plots saved to `results/` as PNG files (Agg backend, no display needed)

## Expected Outcomes (Validated in Tests)
- Silhouette score (k=3) > 0.55
- PCA 2-component total variance ≥ 95%
- Best k by silhouette = 3

## Library Choices (Context7 Verified)
- sklearn KMeans, Normalizer, PCA, silhouette_score – all confirmed via Context7
- matplotlib for all visualisations – confirmed via Context7

## Running
```bash
python experiment.py   # runs full pipeline, saves results/
pytest tests/ -v       # runs all tests
```
