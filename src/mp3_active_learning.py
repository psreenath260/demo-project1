"""MP3 — Imitation of active learning for materials discovery (30p).

Question: how many "experiments" (Tc lookups) does a Gaussian-process-driven
Bayesian-optimization loop need to discover the highest-Tc superconductor in
a candidate pool, compared to random search?

Setup
-----
- Candidate pool: 4,000 compounds sampled from the dataset (fixed seed).
- Representation: magpie features -> standardized -> PCA(20).
- Surrogate: Gaussian-process regression, Matern(nu=2.5) + white noise;
  kernel hyperparameters re-optimized every iteration (this is the "manual
  hyperoptimization" of the GP happening inside the loop).
- Acquisition: Expected Improvement (EI); greedy exploitation (pure mean)
  and random selection as baselines.
- Protocol: 20 random initial measurements, then 1 acquisition per iteration
  for 120 iterations; 10 repeats with different initializations.
"""

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from common import FIGS, RESULTS, PALETTE, RNG_SEED, feature_cols, load_processed, set_style

warnings.filterwarnings("ignore")
set_style()

df = load_processed("magpie")
rng = np.random.RandomState(RNG_SEED)

POOL, N_INIT, N_ITER, N_REPEATS = 4000, 20, 120, 10

pool_idx = rng.choice(len(df), size=POOL, replace=False)
pool = df.iloc[pool_idx].reset_index(drop=True)
X_raw = pool[feature_cols(pool)].values
y = pool["Tc"].values
formulas = pool["composition"].values

X = PCA(n_components=20, random_state=RNG_SEED).fit_transform(
    StandardScaler().fit_transform(X_raw))
best_possible = y.max()
best_formula = formulas[y.argmax()]
top1pct = np.quantile(y, 0.99)
print(f"Pool {POOL}, best Tc = {best_possible:.1f} K ({best_formula}), "
      f"top-1% threshold = {top1pct:.1f} K")


def make_gp():
    kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(X.shape[1]) * 5.0,
                                          nu=2.5) \
        + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-3, 1e3))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=0, random_state=RNG_SEED)


def run_campaign(strategy, seed):
    r = np.random.RandomState(seed)
    measured = list(r.choice(POOL, size=N_INIT, replace=False))
    best_curve = [y[measured].max()]
    for _ in range(N_ITER):
        candidates = np.setdiff1d(np.arange(POOL), measured)
        if strategy == "random":
            pick = r.choice(candidates)
        else:
            gp = make_gp()
            gp.fit(X[measured], y[measured])
            mu, sigma = gp.predict(X[candidates], return_std=True)
            if strategy == "greedy":
                pick = candidates[np.argmax(mu)]
            else:  # expected improvement
                y_best = y[measured].max()
                sigma = np.maximum(sigma, 1e-9)
                z = (mu - y_best) / sigma
                ei = (mu - y_best) * norm.cdf(z) + sigma * norm.pdf(z)
                pick = candidates[np.argmax(ei)]
        measured.append(int(pick))
        best_curve.append(y[measured].max())
    return np.array(best_curve), measured


strategies = ["random", "greedy", "ei"]
curves = {s: [] for s in strategies}
found_at = {s: [] for s in strategies}   # experiments needed to reach top-1%

for s in strategies:
    for rep in range(N_REPEATS):
        curve, measured = run_campaign(s, seed=100 + rep)
        curves[s].append(curve)
        hit = np.argmax(curve >= top1pct) if (curve >= top1pct).any() else np.nan
        found_at[s].append(float(hit) if not np.isnan(hit) else np.nan)
    print(f"{s:8s} mean final best = {np.mean([c[-1] for c in curves[s]]):.1f} K")

results = {
    "pool_size": POOL, "n_init": N_INIT, "n_iterations": N_ITER,
    "n_repeats": N_REPEATS,
    "best_possible_Tc": round(float(best_possible), 1),
    "best_formula": str(best_formula),
    "top1pct_threshold_K": round(float(top1pct), 1),
}
for s in strategies:
    arr = np.vstack(curves[s])
    fa = np.array(found_at[s])
    results[s] = {
        "mean_final_best_Tc": round(float(arr[:, -1].mean()), 1),
        "found_global_best_runs": int((arr[:, -1] >= best_possible - 1e-9).sum()),
        "iters_to_top1pct_mean": (round(float(np.nanmean(fa)), 1)
                                  if not np.all(np.isnan(fa)) else None),
        "iters_to_top1pct_failures": int(np.isnan(fa).sum()),
    }

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(figsize=(7.6, 4.6))
colors = {"random": PALETTE[2], "greedy": PALETTE[3], "ei": PALETTE[0]}
labels = {"random": "random search",
          "greedy": "GP greedy (exploit mean)",
          "ei": "GP + expected improvement"}
xs = np.arange(N_ITER + 1) + N_INIT
for s in strategies:
    arr = np.vstack(curves[s])
    m, sd = arr.mean(axis=0), arr.std(axis=0)
    ax.plot(xs, m, color=colors[s], lw=2, label=labels[s])
    ax.fill_between(xs, m - sd, m + sd, color=colors[s], alpha=0.15,
                    edgecolor="none")
ax.axhline(best_possible, color="#555555", ls="--", lw=1)
ax.annotate(f"best in pool: {best_formula} ({best_possible:.0f} K)",
            (xs[-1], best_possible), ha="right",
            textcoords="offset points", xytext=(0, -14), fontsize=9)
ax.set_xlabel("number of \"experiments\" (materials measured)")
ax.set_ylabel("best $T_c$ found so far (K)")
ax.set_title(f"Imitated active learning: discovery of high-$T_c$ materials\n"
             f"(mean ± std over {N_REPEATS} repeats)")
ax.legend(loc="lower right")
fig.savefig(FIGS / "mp3_active_learning.png")
plt.close(fig)

with open(RESULTS / "mp3_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
