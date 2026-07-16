"""Shared helpers: paths, plotting style, dataset loading, featurization.

Dataset: superconductivity2018 (Stanev et al., npj Comput. Mater. 4, 29 (2018)),
distributed via matminer. The code first tries matminer's load_dataset; if the
figshare download is unavailable it falls back to the identical source CSV
(data/Supercon_data.csv, from https://github.com/vstanev1/Supercon) that the
matminer dataset was packaged from (16,414 records: chemical formula + Tc in K).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
for d in (DATA, RESULTS, FIGS):
    d.mkdir(parents=True, exist_ok=True)

RNG_SEED = 42

# Colorblind-safe categorical palette (fixed slot order — never cycled).
PALETTE = ["#2a78d6", "#008300", "#e87ba4", "#eda100", "#1baf7a", "#eb6834"]
FAMILY_COLORS = {"cuprate": "#2a78d6", "iron-based": "#008300", "other": "#e87ba4"}
SEQ_CMAP = "viridis"  # sequential: one perceptually-uniform ramp


def set_style():
    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
    })


def load_raw() -> pd.DataFrame:
    """Load the superconductivity2018 dataset (composition, Tc)."""
    try:
        from matminer.datasets import load_dataset
        df = load_dataset("superconductivity2018")
    except Exception:
        df = pd.read_csv(DATA / "Supercon_data.csv").rename(columns={"name": "composition"})
    return df


def assign_family(comp) -> str:
    """Coarse superconductor family from composition (pymatgen Composition)."""
    els = {e.symbol for e in comp.elements}
    if "Cu" in els and "O" in els:
        return "cuprate"
    if "Fe" in els and els & {"As", "Se", "P", "Te"}:
        return "iron-based"
    return "other"


def load_processed(kind: str) -> pd.DataFrame:
    """Load a featurized table written by mp0_preprocessing.py.

    kind: 'magpie' (132 statistics-of-elemental-properties features)
          or 'elemfrac' (element concentration features).
    """
    path = DATA / f"processed_{kind}.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run src/mp0_preprocessing.py first")
    return pd.read_csv(path)


def feature_cols(df: pd.DataFrame) -> list:
    meta = {"composition", "Tc", "family", "n_elements"}
    return [c for c in df.columns if c not in meta]
