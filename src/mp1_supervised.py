"""MP1 — Supervised learning: regression of Tc from composition (35p).

Pipeline
--------
- Features: 132 magpie composition descriptors (MP0 output).
- 80/20 train/test split; all model selection via 5-fold CV on train only.
- Models: Ridge & Lasso (regularized linear), Decision Tree, Random Forest,
  Gradient Boosting (HistGradientBoosting), MLP neural network.
- Hyperoptimization: random grid search (RandomizedSearchCV) for the trees /
  ensembles, alpha grid for the linear models, manual architecture search for
  the MLP (as practiced in the course).
- Metrics: R^2, MAE, RMSE on the held-out test set.
- Extra validation: random K-fold vs leave-one-group-out (LOGO) CV using the
  physical superconductor families as groups, to test extrapolation to an
  unseen materials class.
"""

import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import randint, uniform
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, LeaveOneGroupOut,
                                     RandomizedSearchCV, cross_val_score,
                                     train_test_split)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import FIGS, RESULTS, PALETTE, RNG_SEED, feature_cols, load_processed, set_style

warnings.filterwarnings("ignore")
set_style()
rng = np.random.RandomState(RNG_SEED)

df = load_processed("magpie")
X = df[feature_cols(df)].values
y = df["Tc"].values
groups = df["family"].values
print(f"X: {X.shape}, y: {y.shape}")

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RNG_SEED)

results = {}

def evaluate(name, model, t0):
    pred = model.predict(X_te)
    res = {
        "R2": round(float(r2_score(y_te, pred)), 4),
        "MAE": round(float(mean_absolute_error(y_te, pred)), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_te, pred))), 3),
        "fit_seconds": round(time.time() - t0, 1),
    }
    results[name] = res
    print(f"{name:28s} R2={res['R2']:.3f}  MAE={res['MAE']:.2f} K  RMSE={res['RMSE']:.2f} K")
    return pred

# ------------------------------------------------- regularized linear models
t0 = time.time()
ridge = GridSearchCV(
    make_pipeline(StandardScaler(), Ridge()),
    {"ridge__alpha": np.logspace(-3, 3, 13)}, cv=5, n_jobs=-1,
).fit(X_tr, y_tr)
evaluate("Ridge (linear, L2)", ridge, t0)
results["Ridge (linear, L2)"]["best_params"] = {
    "alpha": float(ridge.best_params_["ridge__alpha"])}

t0 = time.time()
lasso = GridSearchCV(
    make_pipeline(StandardScaler(), Lasso(max_iter=5000)),
    {"lasso__alpha": np.logspace(-3, 1, 9)}, cv=5, n_jobs=-1,
).fit(X_tr, y_tr)
evaluate("Lasso (linear, L1)", lasso, t0)
results["Lasso (linear, L1)"]["best_params"] = {
    "alpha": float(lasso.best_params_["lasso__alpha"])}

# --------------------------------------------------------------decision tree
t0 = time.time()
tree = RandomizedSearchCV(
    DecisionTreeRegressor(random_state=RNG_SEED),
    {"max_depth": randint(5, 40), "min_samples_leaf": randint(1, 20),
     "min_samples_split": randint(2, 20)},
    n_iter=25, cv=5, n_jobs=-1, random_state=RNG_SEED,
).fit(X_tr, y_tr)
evaluate("Decision tree", tree, t0)
results["Decision tree"]["best_params"] = tree.best_params_

# --------------------------------------------------------------random forest
t0 = time.time()
rf = RandomizedSearchCV(
    RandomForestRegressor(random_state=RNG_SEED, n_jobs=-1),
    {"n_estimators": randint(100, 400), "max_depth": [None, 20, 30, 40],
     "min_samples_leaf": randint(1, 5), "max_features": uniform(0.2, 0.6)},
    n_iter=12, cv=3, n_jobs=1, random_state=RNG_SEED, verbose=1,
).fit(X_tr, y_tr)
rf_pred = evaluate("Random forest", rf, t0)
results["Random forest"]["best_params"] = {
    k: (round(v, 3) if isinstance(v, float) else v) for k, v in rf.best_params_.items()}

# ---------------------------------------------------------gradient boosting
t0 = time.time()
gb = RandomizedSearchCV(
    HistGradientBoostingRegressor(random_state=RNG_SEED, early_stopping=True),
    {"learning_rate": uniform(0.03, 0.3), "max_iter": randint(200, 800),
     "max_leaf_nodes": randint(31, 255), "l2_regularization": uniform(0, 2),
     "min_samples_leaf": randint(10, 60)},
    n_iter=20, cv=5, n_jobs=-1, random_state=RNG_SEED,
).fit(X_tr, y_tr)
gb_pred = evaluate("Gradient boosting", gb, t0)
results["Gradient boosting"]["best_params"] = {
    k: (round(v, 4) if isinstance(v, float) else v) for k, v in gb.best_params_.items()}

# ------------------------------------------- neural network (manual search)
mlp_archs = [(128,), (256, 128), (256, 128, 64)]
best_mlp, best_cv = None, -np.inf
for arch in mlp_archs:
    m = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=arch, early_stopping=True,
                     max_iter=300, random_state=RNG_SEED))
    cv = cross_val_score(m, X_tr, y_tr, cv=3, n_jobs=-1).mean()
    print(f"  MLP {str(arch):16s} CV R2 = {cv:.3f}")
    if cv > best_cv:
        best_cv, best_mlp, best_arch = cv, m, arch
t0 = time.time()
best_mlp.fit(X_tr, y_tr)
evaluate("Neural network (MLP)", best_mlp, t0)
results["Neural network (MLP)"]["best_params"] = {"hidden_layers": list(best_arch)}

# --------------------------------------------------- random CV vs LOGO CV
best_name = max(results, key=lambda k: results[k]["R2"])
best_est = {"Gradient boosting": gb.best_estimator_,
            "Random forest": rf.best_estimator_}.get(best_name, gb.best_estimator_)
print(f"\nBest model: {best_name} — comparing random 5-fold vs LOGO CV")

# shuffle=True matters: the processed table is formula-sorted, so unshuffled
# folds would put chemically similar rows in the same fold
from sklearn.model_selection import KFold
kf_scores = cross_val_score(best_est, X, y,
                            cv=KFold(5, shuffle=True, random_state=RNG_SEED), n_jobs=1)
logo_scores, logo_groups = [], []
for tr_idx, te_idx in LeaveOneGroupOut().split(X, y, groups):
    est = best_est.__class__(**best_est.get_params())
    est.fit(X[tr_idx], y[tr_idx])
    logo_scores.append(r2_score(y[te_idx], est.predict(X[te_idx])))
    logo_groups.append(groups[te_idx][0])
results["cv_comparison"] = {
    "random_5fold_R2": [round(float(s), 3) for s in kf_scores],
    "LOGO_R2": {g: round(float(s), 3) for g, s in zip(logo_groups, logo_scores)},
}
print("random 5-fold R2:", np.round(kf_scores, 3))
print("LOGO R2:", dict(zip(logo_groups, np.round(logo_scores, 3))))

# ----------------------------------------------------------------- figures
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

ax = axes[0]
best_pred = gb_pred if best_name == "Gradient boosting" else rf_pred
ax.scatter(y_te, best_pred, s=6, alpha=0.3, color=PALETTE[0], edgecolors="none")
lim = [0, max(y_te.max(), best_pred.max()) * 1.03]
ax.plot(lim, lim, color="#555555", lw=1, ls="--")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("experimental $T_c$ (K)")
ax.set_ylabel("predicted $T_c$ (K)")
r = results[best_name]
ax.set_title(f"{best_name}: parity plot (test set)\n"
             f"$R^2$={r['R2']:.3f}, MAE={r['MAE']:.1f} K")

ax = axes[1]
model_names = [k for k in results if k != "cv_comparison"]
r2s = [results[k]["R2"] for k in model_names]
ypos = np.arange(len(model_names))
ax.barh(ypos, r2s, color=[PALETTE[0] if n != best_name else PALETTE[3] for n in model_names])
ax.set_yticks(ypos, model_names)
ax.set_xlabel("test $R^2$")
ax.set_title("Model comparison")
for i, v in enumerate(r2s):
    ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlim(0, 1.05)
fig.savefig(FIGS / "mp1_models.png")
plt.close(fig)

# feature importances (permutation-free, tree-based) from random forest
imp = rf.best_estimator_.feature_importances_
names = np.array(feature_cols(df))
order = np.argsort(imp)[::-1][:15]
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.barh(np.arange(15)[::-1], imp[order], color=PALETTE[0])
ax.set_yticks(np.arange(15)[::-1],
              [n.replace("MagpieData ", "") for n in names[order]], fontsize=8)
ax.set_xlabel("random-forest feature importance")
ax.set_title("Top 15 composition features for $T_c$")
fig.savefig(FIGS / "mp1_importances.png")
plt.close(fig)
results["top_features"] = [names[i].replace("MagpieData ", "") for i in order[:10]]

# CV comparison figure
fig, ax = plt.subplots(figsize=(6.4, 4))
labels = [f"random\nfold {i+1}" for i in range(5)] + [f"LOGO:\n{g}" for g in logo_groups]
vals = list(kf_scores) + logo_scores
colors = [PALETTE[0]] * 5 + [PALETTE[5]] * len(logo_scores)
ax.bar(np.arange(len(vals)), vals, color=colors)
ax.set_xticks(np.arange(len(vals)), labels, fontsize=8)
ax.axhline(0, color="#555555", lw=0.8)
ax.set_ylabel("$R^2$")
ax.set_title(f"Random (shuffled) 5-fold vs leave-one-group-out CV ({best_name})")
fig.savefig(FIGS / "mp1_logo_cv.png")
plt.close(fig)

results["best_model"] = best_name
with open(RESULTS / "mp1_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
print("\nSaved results/mp1_results.json")
