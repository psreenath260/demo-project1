"""Recompute the random-vs-LOGO CV comparison of MP1 with properly shuffled
K-fold splits (the processed table is sorted by formula, so unshuffled KFold
partially mimics group-wise splitting and understates random-CV performance).
Updates results/mp1_results.json and the mp1_logo_cv.png figure."""

import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score

from common import FIGS, RESULTS, PALETTE, RNG_SEED, feature_cols, load_processed, set_style

set_style()

df = load_processed("magpie")
X = df[feature_cols(df)].values
y = df["Tc"].values

with open(RESULTS / "mp1_results.json") as f:
    results = json.load(f)

bp = results["Random forest"]["best_params"]
rf = RandomForestRegressor(random_state=RNG_SEED, n_jobs=-1, **bp)

kf = KFold(n_splits=5, shuffle=True, random_state=RNG_SEED)
kf_scores = cross_val_score(rf, X, y, cv=kf, n_jobs=1)
print("shuffled 5-fold R2:", np.round(kf_scores, 3))

results["cv_comparison"]["random_5fold_R2"] = [round(float(s), 3) for s in kf_scores]
logo = results["cv_comparison"]["LOGO_R2"]

fig, ax = plt.subplots(figsize=(6.4, 4))
labels = [f"random\nfold {i+1}" for i in range(5)] + [f"LOGO:\n{g}" for g in logo]
vals = list(kf_scores) + list(logo.values())
colors = [PALETTE[0]] * 5 + [PALETTE[5]] * len(logo)
ax.bar(np.arange(len(vals)), vals, color=colors)
ax.set_xticks(np.arange(len(vals)), labels, fontsize=8)
ax.axhline(0, color="#555555", lw=0.8)
ax.set_ylabel("$R^2$")
ax.set_title("Random (shuffled) 5-fold vs leave-one-group-out CV (random forest)")
fig.savefig(FIGS / "mp1_logo_cv.png")

with open(RESULTS / "mp1_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
print("updated mp1_results.json and mp1_logo_cv.png")
