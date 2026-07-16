# Mini-Project Report — Machine Learning on Experimental Superconductivity Data

**Course:** Data-Driven Materials Science (R. Drautz)
**Dataset:** `superconductivity2018` (matminer) — Stanev et al., *npj Computational Materials* **4**, 29 (2018)
**Parts:** MP0 (mandatory), MP1 (mandatory), MP2 + MP3 (selected projects)

---

## MP0 — Dataset selection and preprocessing (5p)

### Why this dataset

Three matminer datasets were considered:

| Dataset | Size | Input | Target | Assessment |
|---|---|---|---|---|
| `superconductivity2018` | 16,414 | chemical formula | experimental T_c (K) | **chosen** |
| `wolverton_oxides` | 4,914 | ABO3 formula | DFT formation energy, band gap | restricted to one structural family; computed labels |
| `matbench_dielectric` | 4,764 | crystal structure | refractive index | needs structure-based featurization, not composition/concentration features |

`superconductivity2018` was selected because (i) it is **experimental** data — noisier and
more realistic than DFT labels; (ii) it is composition-only, so the element-**concentration
features** required by MP2 are the natural representation; (iii) it is large enough
(16k samples) for reliable model comparison; and (iv) the "find the best material with few
experiments" question of MP3 is physically meaningful here (high-T_c discovery).

### Cleaning

Starting from 16,414 records (formula, T_c):

1. **8** formulas could not be parsed by `pymatgen.Composition` → dropped.
2. The same stoichiometry appears multiple times with different measured T_c
   (318 duplicate groups). Groups with standard deviation > 5 K (**38** entries) were
   considered irreconcilable measurement disagreements and dropped;
   the remaining duplicates were merged with the **median** T_c.
3. Final dataset: **16,057 unique compositions**, T_c from 0 to 143 K
   (mean 18.1 K, median 5.0 K — strongly right-skewed).

Each entry was labeled with a coarse physical family from its composition, used later
for interpretation and group-wise validation (never as a model input):
**cuprate** (Cu and O present, 5,622), **iron-based** (Fe with As/Se/Te/P, 1,442),
**other** (8,993, i.e. conventional/intermetallic/etc.).

### Featurization (matminer)

- `ElementProperty.from_preset("magpie")` → **132 features** (statistics of elemental
  properties: electronegativity, atomic radius, valence-electron counts, melting point, …)
  — used for supervised learning (MP1) and active learning (MP3).
- `ElementFraction` → **85 concentration features** (atomic fraction of each element
  present in the dataset) — used for unsupervised learning (MP2).

![EDA](results/figures/mp0_eda.png)

The exploratory analysis already shows the physics: the T_c distribution is dominated by
low-T_c conventional superconductors; only cuprates exceed ~60 K (up to 143 K); iron-based
superconductors reach ~56 K; oxygen, copper, barium and strontium are the most frequent
elements — the dataset is heavily weighted toward cuprate chemistry.

---

## MP1 — Supervised learning: regression of T_c from composition (35p)

**Setup.** 132 magpie features → T_c (K). 80/20 train/test split; all model selection by
cross-validation **on the training set only**; the test set is touched exactly once per model.
Hyperoptimization by random grid search (`RandomizedSearchCV`, as practiced in the course),
an alpha grid for the linear models, and a manual architecture search for the MLP.

### Results (held-out test set)

<!--MP1_TABLE-->

<!--MP1_TEXT-->

![models](results/figures/mp1_models.png)

### Feature importances

![importances](results/figures/mp1_importances.png)

<!--MP1_FEATURES-->

### Random K-fold vs leave-one-group-out (LOGO) validation

Random cross-validation answers "can I interpolate within known materials classes?" —
LOGO CV (holding out one entire superconductor family at a time) answers the much harder
question "can I extrapolate to a **new** materials class?"

![logo](results/figures/mp1_logo_cv.png)

<!--MP1_LOGO-->

---

## MP2 — Unsupervised learning on concentration features (30p)

**Setup.** Only the 85 element-concentration (atomic fraction) features are used to build the
representation — T_c and family labels enter **only afterwards** for interpretation.

### Dimensionality reduction

- **PCA:** 39 of 85 components are needed for 90% of the variance — composition space is
  genuinely high-dimensional, but the first two components already separate the major
  chemistries (O/Cu-rich vs Fe/As-rich vs the rest).
- **t-SNE** (on 30 PCA components, 6,000-sample subset, perplexity 40) produces a 2D map with
  clearly separated chemical islands.

![pca](results/figures/mp2_pca.png)
![tsne](results/figures/mp2_tsne.png)

The t-SNE map (left panel colored by family, which t-SNE never saw) shows that **unsupervised
structure coincides with physical superconductor families**: cuprates form a connected
archipelago, iron-based compounds a separate one. The middle panel shows that high-T_c
materials (bright) concentrate almost exclusively in the cuprate region — composition alone
carries strong T_c information, consistent with the supervised results of MP1.

### Clustering

**KMeans** (on 30 PCA components): silhouette score rises with k and peaks at **k = 13**
(silhouette 0.44) in the scanned range 2–14, reflecting many distinct chemical sub-families.
The clusters are chemically interpretable:

| cluster | size | top elements | mean T_c (K) | interpretation |
|---|---|---|---|---|
| 3 | 6,035 | O, Cu, Ba, La | **36.7** | cuprates |
| 0 | 1,519 | Fe, As, O, Se | 16.0 | iron pnictides/chalcogenides |
| 5 | 784 | Nb, Al, Sn, N | 10.1 | A15 / Nb alloys and nitrides |
| 11 | 947 | B, Ni, C, Mg | 9.2 | borocarbides + MgB2-type |
| 8 | 142 | Be, U, Rh, W | 2.1 | heavy-fermion / actinide |
| 2 | 4,140 | Sn, S, Mo, Ti | 4.1 | mixed conventional |
| … | | | | (full table: `results/figures/mp2_clusters_table.png`) |

Adjusted Rand index vs the 3 physical families: **0.42** — substantial agreement,
with KMeans additionally resolving sub-families within "other".

**DBSCAN:** density-based clustering needs a length scale; eps was scanned from 0.05 to 0.35.
Large eps (0.35) merges everything into one cluster (composition space is connected through
continuous doping series); **eps = 0.08** resolves **80 dense clusters** (31% of points labeled
noise) corresponding to tightly-doped composition series, and agrees with the physical
families better than KMeans (**ARI = 0.60** on the non-noise points). The comparison illustrates
the textbook trade-off: KMeans partitions everything into convex cells, DBSCAN finds dense
composition series but discards sparse regions as noise.

**Conclusion (MP2).** Element concentrations alone, with no labels, recover the known
taxonomy of superconductors: distinct cuprate, iron-based, A15/Nb, borocarbide and
heavy-fermion regions, and a high-T_c region that is entirely inside cuprate chemistry.

---

## MP3 — Imitation of active learning: discovering high-T_c materials (30p)

**Question.** A "virtual lab" can synthesize one compound per iteration and measure its T_c.
How many experiments are needed to find the best superconductor in a 4,000-compound
candidate pool, using Bayesian optimization vs random search?

**Setup.**
- Pool: 4,000 compounds (fixed random subset); best material in pool:
  **Hg0.75Ba2.07Ca2.07Cu3.11O8.2 with T_c = 135.8 K** (Hg-1223 cuprate); top-1% threshold: 100 K.
- Representation: magpie → standardization → PCA(20).
- Surrogate: Gaussian-process regression, anisotropic Matern-5/2 kernel + white noise,
  kernel hyperparameters re-optimized by marginal-likelihood maximization at every iteration.
- Strategies: **expected improvement (EI)**, **greedy** (pure exploitation of the GP mean),
  and **random** selection; 20 random initial measurements + 120 acquisitions;
  10 independent repeats each.

### Results

![active learning](results/figures/mp3_active_learning.png)

<!--MP3_TEXT-->

---

## Overall conclusions

<!--CONCLUSIONS-->

## Reproducibility

All scripts in `src/` (run order: mp0 → mp1/mp2/mp3), fixed seeds, `requirements.txt` for the
environment. Numerical results are written to `results/*.json`; figures to `results/figures/`.
