"""MP0 — Dataset selection and preprocessing (5p).

Dataset: superconductivity2018 (Stanev et al. 2018, via matminer) —
16,414 experimental records of chemical formula + superconducting critical
temperature Tc (K), including ~300 non-superconducting materials (Tc = 0).

Steps
-----
1. Load raw data and parse every formula with pymatgen Composition
   (unparseable entries are dropped).
2. Deduplicate: the same reduced formula can appear several times with
   different measured Tc. Groups with an ambiguous spread (std > 5 K) are
   dropped; otherwise the median Tc is kept.
3. Label each entry with a coarse physical family (cuprate / iron-based /
   other) for later interpretation and leave-one-group-out validation.
4. Featurize compositions with matminer:
   - ElementProperty ("magpie" preset): 132 statistical descriptors of
     elemental properties (used for supervised learning, MP1/MP3),
   - ElementFraction: per-element concentration features (used for
     unsupervised learning, MP2).
5. Save processed tables and exploratory figures.
"""

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty, ElementFraction

from common import DATA, FIGS, RESULTS, PALETTE, FAMILY_COLORS, assign_family, load_raw, set_style

warnings.filterwarnings("ignore")
set_style()

stats = {}

# ---------------------------------------------------------------- 1. load
df = load_raw()
stats["raw_entries"] = len(df)
print(f"Raw entries: {len(df)}")

def parse(f):
    try:
        return Composition(f)
    except Exception:
        return None

df["comp_obj"] = df["composition"].map(parse)
n_bad = df["comp_obj"].isna().sum()
df = df.dropna(subset=["comp_obj"]).copy()
stats["unparseable_dropped"] = int(n_bad)
print(f"Dropped {n_bad} unparseable formulas -> {len(df)}")

# ------------------------------------------------------- 2. deduplication
df["reduced"] = df["comp_obj"].map(lambda c: c.reduced_formula)
# fractional compositions like Ba0.4K0.6Fe2As2 share a reduced formula only
# if truly identical stoichiometry; group on the exact fractional formula
df["frac_formula"] = df["comp_obj"].map(lambda c: c.formula)

g = df.groupby("frac_formula")["Tc"]
agg = g.agg(["median", "std", "count"]).fillna(0.0)
ambiguous = agg[(agg["count"] > 1) & (agg["std"] > 5.0)].index
stats["duplicate_groups"] = int((agg["count"] > 1).sum())
stats["ambiguous_dropped"] = int(df["frac_formula"].isin(ambiguous).sum())

df = df[~df["frac_formula"].isin(ambiguous)]
df = (
    df.sort_values("Tc")
    .groupby("frac_formula", as_index=False)
    .agg(composition=("composition", "first"), Tc=("Tc", "median"))
)
df["comp_obj"] = df["composition"].map(parse)
stats["clean_entries"] = len(df)
print(f"After dedup/ambiguity filter: {len(df)}")

# ------------------------------------------------------------ 3. families
df["family"] = df["comp_obj"].map(assign_family)
df["n_elements"] = df["comp_obj"].map(lambda c: len(c.elements))
stats["family_counts"] = df["family"].value_counts().to_dict()
print(df["family"].value_counts())

# --------------------------------------------------------- 4. featurizers
print("Featurizing (magpie ElementProperty)...")
ep = ElementProperty.from_preset("magpie")
ep.set_n_jobs(4)
X_mag = ep.featurize_dataframe(
    df[["comp_obj"]].rename(columns={"comp_obj": "composition"}),
    "composition", ignore_errors=True, pbar=False,
).drop(columns=["composition"])

print("Featurizing (ElementFraction)...")
ef = ElementFraction()
ef.set_n_jobs(4)
X_frac = ef.featurize_dataframe(
    df[["comp_obj"]].rename(columns={"comp_obj": "composition"}),
    "composition", ignore_errors=True, pbar=False,
).drop(columns=["composition"])
# keep only elements that actually occur
X_frac = X_frac.loc[:, (X_frac != 0).any(axis=0)]

meta = df[["composition", "Tc", "family", "n_elements"]].reset_index(drop=True)

mag = pd.concat([meta, X_mag.reset_index(drop=True)], axis=1)
n_before = len(mag)
mag = mag.dropna()
stats["magpie_nan_dropped"] = int(n_before - len(mag))
stats["magpie_features"] = X_mag.shape[1]

frac = pd.concat([meta, X_frac.reset_index(drop=True)], axis=1).dropna()
stats["elemfrac_features"] = X_frac.shape[1]

mag.to_csv(DATA / "processed_magpie.csv.gz", index=False)
frac.to_csv(DATA / "processed_elemfrac.csv.gz", index=False)
print(f"Saved magpie table {mag.shape}, elemfrac table {frac.shape}")

stats["final_entries"] = len(mag)
stats["Tc_describe"] = {k: round(float(v), 2) for k, v in mag["Tc"].describe().items()}

# ----------------------------------------------------------- 5. EDA plots
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

ax = axes[0]
ax.hist(mag["Tc"], bins=60, color=PALETTE[0])
ax.set_xlabel("$T_c$ (K)")
ax.set_ylabel("count")
ax.set_title("Critical temperature distribution")

ax = axes[1]
for fam, sub in mag.groupby("family"):
    ax.hist(sub["Tc"], bins=40, histtype="step", lw=2,
            color=FAMILY_COLORS[fam], label=fam, log=True)
ax.set_xlabel("$T_c$ (K)")
ax.set_ylabel("count (log)")
ax.set_title("$T_c$ by superconductor family")
ax.legend()

ax = axes[2]
el_counts = (frac[[c for c in frac.columns
                   if c not in ("composition", "Tc", "family", "n_elements")]] > 0).sum()
top = el_counts.sort_values(ascending=False).head(15)
ax.bar(top.index, top.values, color=PALETTE[0])
ax.set_ylabel("compounds containing element")
ax.set_title("15 most frequent elements")

fig.savefig(FIGS / "mp0_eda.png")
plt.close(fig)

with open(RESULTS / "mp0_stats.json", "w") as f:
    json.dump(stats, f, indent=2)
print(json.dumps(stats, indent=2))
