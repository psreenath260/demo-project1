# Data-Driven Materials Science — Mini-Project

Machine learning on the **superconductivity2018** dataset (Stanev et al.,
*npj Computational Materials* **4**, 29 (2018), via [matminer](https://hackingmaterials.lbl.gov/matminer/)):
16,414 experimental records of chemical composition and superconducting
critical temperature T_c.

## Project parts (per marking scheme)

| Part | Script | Content |
|------|--------|---------|
| MP0 (5p) | `src/mp0_preprocessing.py` | dataset selection, cleaning, deduplication, matminer featurization |
| MP1 (35p) | `src/mp1_supervised.py` | regression of T_c: linear (Ridge/Lasso), decision tree, random forest, gradient boosting, MLP; random-grid-search hyperoptimization; random vs LOGO CV |
| MP2 (30p) | `src/mp2_unsupervised.py` | PCA + t-SNE on element-concentration features; KMeans + DBSCAN clustering; physical interpretation |
| MP3 (30p) | `src/mp3_active_learning.py` | imitation of active learning: Gaussian-process Bayesian optimization (expected improvement) vs greedy vs random search for high-T_c discovery |

Full results and discussion: **[REPORT.md](REPORT.md)**.

## How to run

```bash
pip install -r requirements.txt
cd src
python mp0_preprocessing.py   # downloads/loads data, writes data/processed_*.csv.gz
python mp1_supervised.py
python mp2_unsupervised.py
python mp3_active_learning.py
```

`mp0_preprocessing.py` first tries `matminer.datasets.load_dataset("superconductivity2018")`;
if the figshare download is unavailable it falls back to the identical source CSV
committed at `data/Supercon_data.csv` (from https://github.com/vstanev1/Supercon).

Outputs are written to `results/` (JSON metrics) and `results/figures/` (PNG).
All random seeds are fixed (`seed = 42`) for reproducibility.
