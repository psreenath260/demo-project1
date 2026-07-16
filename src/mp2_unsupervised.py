"""MP2 — Unsupervised learning on concentration features (30p).

Features: per-element concentration (atomic fraction) vectors from matminer's
ElementFraction featurizer — no labels are used to build the representation.

Steps
-----
1. PCA on the concentration features: explained-variance analysis + 2D map.
2. t-SNE embedding (on the PCA-reduced space) for a non-linear 2D map.
3. KMeans clustering, k selected by silhouette score.
4. DBSCAN density-based clustering for comparison.
5. Interpretation: clusters vs physical superconductor families and vs Tc —
   the labels are used only AFTER clustering, for validation/interpretation.
"""

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score

from common import (FIGS, RESULTS, FAMILY_COLORS, PALETTE, RNG_SEED, SEQ_CMAP,
                    feature_cols, load_processed, set_style)

warnings.filterwarnings("ignore")
set_style()
rng = np.random.RandomState(RNG_SEED)

df = load_processed("elemfrac")
fc = feature_cols(df)
X = df[fc].values          # concentration features: atomic fractions
y = df["Tc"].values
fam = df["family"].values
print(f"Concentration feature matrix: {X.shape}")

results = {}

# ------------------------------------------------------------------- 1. PCA
pca_full = PCA().fit(X)
evr = np.cumsum(pca_full.explained_variance_ratio_)
n90 = int(np.searchsorted(evr, 0.90) + 1)
results["pca_components_for_90pct_variance"] = n90
print(f"{n90} PCA components explain 90% of variance (of {X.shape[1]} features)")

pca30 = PCA(n_components=30, random_state=RNG_SEED)
Xp = pca30.fit_transform(X)

# ----------------------------------------------------------------- 2. t-SNE
# subsample for t-SNE speed; keep indices for coloring
n_sub = 6000
idx = rng.choice(len(X), size=n_sub, replace=False)
print("Running t-SNE...")
tsne = TSNE(n_components=2, perplexity=40, init="pca", random_state=RNG_SEED)
Xt = tsne.fit_transform(Xp[idx])

# ---------------------------------------------------------------- 3. KMeans
sil = {}
for k in range(2, 15):
    km = KMeans(n_clusters=k, n_init=10, random_state=RNG_SEED).fit(Xp)
    sil[k] = float(silhouette_score(Xp, km.labels_, sample_size=5000,
                                    random_state=RNG_SEED))
best_k = max(sil, key=sil.get)
results["kmeans_silhouette_by_k"] = {str(k): round(v, 3) for k, v in sil.items()}
results["kmeans_best_k"] = best_k
print("silhouette:", {k: round(v, 3) for k, v in sil.items()}, "-> k =", best_k)

km = KMeans(n_clusters=best_k, n_init=10, random_state=RNG_SEED).fit(Xp)
labels_km = km.labels_

# interpretation: dominant elements + mean Tc per cluster
cluster_info = {}
Xdf = pd.DataFrame(X, columns=fc)
for c in range(best_k):
    m = labels_km == c
    mean_frac = Xdf[m].mean().sort_values(ascending=False)
    cluster_info[str(c)] = {
        "size": int(m.sum()),
        "top_elements": mean_frac.head(4).index.tolist(),
        "mean_Tc": round(float(y[m].mean()), 1),
        "median_Tc": round(float(np.median(y[m])), 1),
        "dominant_family": pd.Series(fam[m]).mode()[0],
    }
results["kmeans_clusters"] = cluster_info
results["kmeans_ARI_vs_family"] = round(
    float(adjusted_rand_score(fam, labels_km)), 3)

# ---------------------------------------------------------------- 4. DBSCAN
# density-based clustering needs a scale (eps); scan it and keep the value
# giving the richest structure with acceptable noise
scan = {}
for eps in [0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.35]:
    lab = DBSCAN(eps=eps, min_samples=20).fit(Xp).labels_
    n_c = len(set(lab)) - (1 if -1 in lab else 0)
    noise = float((lab == -1).mean())
    scan[eps] = {"n_clusters": n_c, "noise_fraction": round(noise, 3)}
    print(f"  DBSCAN eps={eps}: {n_c} clusters, {noise:.1%} noise")
ok = {e: v for e, v in scan.items() if v["noise_fraction"] < 0.5}
best_eps = max(ok, key=lambda e: ok[e]["n_clusters"])
labels_db = DBSCAN(eps=best_eps, min_samples=20).fit(Xp).labels_
n_db = scan[best_eps]["n_clusters"]
results["dbscan_eps_scan"] = {str(k): v for k, v in scan.items()}
results["dbscan"] = {"eps": best_eps, "min_samples": 20, "n_clusters": int(n_db),
                     "noise_fraction": scan[best_eps]["noise_fraction"],
                     "ARI_vs_family": round(float(
                         adjusted_rand_score(fam[labels_db != -1],
                                             labels_db[labels_db != -1])), 3)}
print(f"DBSCAN chosen eps={best_eps}: {n_db} clusters, "
      f"{scan[best_eps]['noise_fraction']:.1%} noise")

# ---------------------------------------------------------------- 5. plots
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.plot(np.arange(1, len(evr) + 1), evr, color=PALETTE[0], lw=2)
ax.axhline(0.9, color="#555555", ls="--", lw=1)
ax.annotate(f"{n90} components → 90%", (n90, 0.9), textcoords="offset points",
            xytext=(10, -14), fontsize=9)
ax.set_xlabel("number of PCA components")
ax.set_ylabel("cumulative explained variance")
ax.set_title("PCA of concentration features")

ax = axes[1]
for f in ["other", "cuprate", "iron-based"]:
    m = fam == f
    ax.scatter(Xp[m, 0], Xp[m, 1], s=4, alpha=0.35, color=FAMILY_COLORS[f],
               label=f, edgecolors="none")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.set_title("First two principal components")
ax.legend(markerscale=3)
fig.savefig(FIGS / "mp2_pca.png")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
for f in ["other", "cuprate", "iron-based"]:
    m = fam[idx] == f
    ax.scatter(Xt[m, 0], Xt[m, 1], s=5, alpha=0.5, color=FAMILY_COLORS[f],
               label=f, edgecolors="none")
ax.set_title("t-SNE — colored by family (labels unseen by t-SNE)")
ax.legend(markerscale=3)

ax = axes[1]
sc = ax.scatter(Xt[:, 0], Xt[:, 1], s=5, c=np.log10(y[idx] + 1),
                cmap=SEQ_CMAP, alpha=0.6, edgecolors="none")
plt.colorbar(sc, ax=ax, label="$\\log_{10}(T_c + 1)$")
ax.set_title("t-SNE — colored by $T_c$")

ax = axes[2]
for c in range(best_k):
    m = labels_km[idx] == c
    ax.scatter(Xt[m, 0], Xt[m, 1], s=5, alpha=0.5, edgecolors="none",
               label=f"cluster {c}")
ax.set_title(f"t-SNE — KMeans clusters (k={best_k})")
ax.legend(markerscale=3, fontsize=7, ncol=2)
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
fig.savefig(FIGS / "mp2_tsne.png")
plt.close(fig)

# cluster composition table figure
fig, ax = plt.subplots(figsize=(7.5, 0.55 * best_k + 1.2))
ax.axis("off")
rows = [[c, i["size"], ", ".join(i["top_elements"]), i["mean_Tc"], i["dominant_family"]]
        for c, i in cluster_info.items()]
tbl = ax.table(cellText=rows,
               colLabels=["cluster", "size", "top elements", "mean $T_c$ (K)", "dominant family"],
               loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.4)
ax.set_title("KMeans cluster interpretation", pad=18)
fig.savefig(FIGS / "mp2_clusters_table.png")
plt.close(fig)

with open(RESULTS / "mp2_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
