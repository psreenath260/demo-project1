# ===== CELL 15 (fixed) =====
# Drop-in replacement for the DFT-screening cell. Fixes vs. the previous version:
#   * Materials Project: fail fast with an actionable message when MP_API_KEY is
#     absent or is a legacy 16-char key (the cause of the silent 401).
#   * OQMD: no qmpy_rester dependency — uses OQMD's OPTIMADE endpoint over plain
#     urllib, with qmpy_rester kept only as an optional fallback.
#   * Alexandria: retries with exponential backoff on 5xx and falls back to
#     progressively simpler filters instead of re-sending the one that 500s;
#     also fixes the NameError when the response is empty without raising.
#   * AFLOW: drops the ael_bulk_modulus_vrh(*) existence filter (it restricted
#     results to the ~15 entries with elastic data), allows ternaries, and
#     paginates instead of taking a single page.
#   * matminer: elastic_tensor_2015 / matbench_phonons / citrine datasets are
#     now normalized and CONCATENATED into DFT instead of only being logged.
#   * All sources are mapped to one shared schema before concat, and the cache
#     back-fills rows from sources that failed this run.

import os, json, time, urllib.request, urllib.error
from urllib.parse import quote

import pandas as pd

ONLINE = globals().get("ONLINE", True)
RES = globals().get("RES", {})

DFT_CACHE = "dft_cache.csv"
CERAMIC_ANIONS = {"O", "N", "C", "B"}
SCHEMA = ["formula", "eg_dft", "Ef", "hull", "rho_dft", "K_vrh", "G_vrh",
          "poisson", "debye", "kappa300", "source"]


def _get_json(url, timeout=45, retries=3, backoff=2.0):
    """GET + JSON with retry/backoff on transient HTTP errors (429/5xx)."""
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MaterialRanger/2.0",
                                                       "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except Exception as e:  # URLError, timeout, bad JSON
            last = e
        if attempt < retries - 1:
            time.sleep(backoff * 2 ** attempt)
    raise last


def _norm(df):
    """Project a source frame onto the shared schema (missing cols -> NaN)."""
    for c in SCHEMA:
        if c not in df.columns:
            df[c] = pd.NA
    return df[SCHEMA]


def fetch_alexandria(n=300):
    """Alexandria OPTIMADE. Paginates; falls back to simpler filters on 5xx."""
    fields = ("chemical_formula_reduced,_alexandria_band_gap,"
              "_alexandria_formation_energy_per_atom,_alexandria_hull_distance")
    filters = ['elements HAS ANY "O","N","C","B" AND nelements>=2 AND nelements<=3',
               'elements HAS "O" AND nelements=2',
               'elements HAS "O" AND nelements=3',
               'elements HAS "N" AND nelements=2']
    last, rows = None, []
    for flt in filters:
        try:
            for offset in range(0, n, 100):
                url = (f"https://alexandria.icams.rub.de/pbe/v1/structures"
                       f"?filter={quote(flt)}&page_limit={min(n - offset, 100)}"
                       f"&page_offset={offset}&response_fields={fields}")
                js = _get_json(url, timeout=60)
                batch = [dict(formula=d["attributes"].get("chemical_formula_reduced"),
                              eg_dft=d["attributes"].get("_alexandria_band_gap"),
                              Ef=d["attributes"].get("_alexandria_formation_energy_per_atom"),
                              hull=d["attributes"].get("_alexandria_hull_distance"),
                              source="Alexandria") for d in js.get("data", [])]
                rows += batch
                if len(batch) < 100:
                    break
            if rows:
                return _norm(pd.DataFrame(rows))
        except Exception as e:
            last = e
    raise RuntimeError(f"Alexandria: all filters failed ({last})")


def fetch_aflow(n=400, per_page=100):
    """AFLUX. Bare property names only expose columns; a '(*)' argument is an
    existence FILTER — the old ael_bulk_modulus_vrh(*) cut results to entries
    with AEL elastic data (~15). Now unfiltered, binaries+ternaries, paginated.
    NB: in AFLUX arguments ',' is AND and ':' is OR, so 2-or-3 species must be
    written nspecies(2:3) — nspecies(2,3) matches nothing."""
    base = ("species((Mg:Al:Si:Ca:Ti:Zr:Y:Hf:W:Cr),(O:N:C:B)),nspecies(2:3),"
            "ael_bulk_modulus_vrh,ael_shear_modulus_vrh,ael_poisson_ratio,"
            "agl_debye,agl_thermal_conductivity_300K,Egap,enthalpy_formation_atom,"
            "density,compound")
    frames = []
    for page in range(1, max(1, n // per_page) + 1):
        js = _get_json(f"https://aflow.org/API/aflux/?{base},paging({page},{per_page})",
                       timeout=90)
        if not isinstance(js, list) or not js:   # AFLUX errors come back as a dict
            break
        frames.append(pd.DataFrame(js))
        if len(js) < per_page:
            break
    if not frames:
        raise RuntimeError("AFLUX returned no entries — check summons syntax")
    d = pd.concat(frames, ignore_index=True).rename(columns={
        "compound": "formula", "Egap": "eg_dft", "enthalpy_formation_atom": "Ef",
        "density": "rho_dft", "ael_bulk_modulus_vrh": "K_vrh",
        "ael_shear_modulus_vrh": "G_vrh", "ael_poisson_ratio": "poisson",
        "agl_debye": "debye", "agl_thermal_conductivity_300K": "kappa300"})
    d["source"] = "AFLOW"
    return _norm(d)


def fetch_mp(api_key=None, n=400):
    """Materials Project via mp-api. The earlier 401 means the key is missing or
    is a LEGACY key — mp-api only accepts the new 32-character key."""
    key = (api_key or os.environ.get("MP_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("MP_API_KEY is not set. Get a free key at "
                           "https://next-gen.materialsproject.org/api and set "
                           "os.environ['MP_API_KEY'] before this cell.")
    if len(key) != 32:
        raise RuntimeError(f"MP_API_KEY has {len(key)} chars — looks like a legacy "
                           "key. mp-api needs the NEW 32-character key from "
                           "https://next-gen.materialsproject.org/api")
    from mp_api.client import MPRester
    with MPRester(key) as mpr:
        docs = mpr.materials.summary.search(
            elements=["O"], num_elements=(2, 3), num_chunks=1, chunk_size=n,
            fields=["formula_pretty", "band_gap", "formation_energy_per_atom",
                    "energy_above_hull", "density", "bulk_modulus", "shear_modulus"])
    rows = []
    for d in docs:
        bm = d.bulk_modulus.get("vrh") if isinstance(d.bulk_modulus, dict) else d.bulk_modulus
        sm = d.shear_modulus.get("vrh") if isinstance(d.shear_modulus, dict) else d.shear_modulus
        rows.append(dict(formula=d.formula_pretty, eg_dft=d.band_gap,
                         Ef=d.formation_energy_per_atom, hull=d.energy_above_hull,
                         rho_dft=d.density, K_vrh=bm, G_vrh=sm, source="MaterialsProject"))
    return _norm(pd.DataFrame(rows))


def fetch_oqmd(n=300):
    """OQMD via its OPTIMADE endpoint — no qmpy_rester needed. Falls back to
    qmpy_rester only if it happens to be installed."""
    try:
        flt = quote('elements HAS "O" AND nelements>=2 AND nelements<=3')
        fields = "chemical_formula_reduced,_oqmd_band_gap,_oqmd_delta_e,_oqmd_stability"
        rows = []
        for offset in range(0, n, 100):
            url = (f"https://oqmd.org/optimade/structures?filter={flt}"
                   f"&page_limit={min(n - offset, 100)}&page_offset={offset}"
                   f"&response_fields={fields}")
            js = _get_json(url, timeout=120)
            batch = [dict(formula=d["attributes"].get("chemical_formula_reduced"),
                          eg_dft=d["attributes"].get("_oqmd_band_gap"),
                          Ef=d["attributes"].get("_oqmd_delta_e"),
                          hull=d["attributes"].get("_oqmd_stability"),
                          source="OQMD") for d in js.get("data", [])]
            rows += batch
            if len(batch) < 100:
                break
        if rows:
            return _norm(pd.DataFrame(rows))
        raise RuntimeError("OQMD OPTIMADE returned no data")
    except Exception as optimade_err:
        try:
            import qmpy_rester as qr
        except ImportError:
            raise RuntimeError(f"OQMD OPTIMADE failed ({optimade_err}) and "
                               "qmpy_rester is not installed (pip install qmpy-rester)")
        with qr.QMPYRester() as q:
            d = q.get_oqmd_phases(verbose=False, limit=n,
                                  element_set="(Mg,Al,Si,Ca,Ti,Zr,Y,Hf,Cr),O",
                                  stability="<0.05")
        rows = [dict(formula=e.get("name"), Ef=e.get("delta_e"), hull=e.get("stability"),
                     eg_dft=e.get("band_gap"), source="OQMD")
                for e in (d or {}).get("data", [])]
        return _norm(pd.DataFrame(rows))


def _first_col(df, *names):
    for nm in names:
        if nm in df.columns:
            return df[nm]
    return pd.Series(pd.NA, index=df.index)


def fetch_matminer_frames():
    """matminer datasets, NORMALIZED into the shared schema so they actually
    contribute rows (previously they were fetched and then thrown away)."""
    from matminer.datasets import load_dataset
    frames = []

    el = load_dataset("elastic_tensor_2015")           # ~1181 rows, K/G VRH
    frames.append(_norm(pd.DataFrame(dict(
        formula=_first_col(el, "formula"),
        K_vrh=_first_col(el, "K_VRH"), G_vrh=_first_col(el, "G_VRH"),
        poisson=_first_col(el, "poisson_ratio"),
        source="matminer/elastic2015"))))

    ph = load_dataset("matbench_phonons")              # ~1265 rows, structures
    if "structure" in ph.columns:
        formula = ph["structure"].apply(lambda s: s.composition.reduced_formula)
    else:
        formula = _first_col(ph, "formula", "composition")
    frames.append(_norm(pd.DataFrame(dict(
        formula=formula,
        debye=_first_col(ph, "last phdos peak"),       # cm^-1 proxy, not Debye K
        source="matminer/phonons"))))

    ck = load_dataset("citrine_thermal_conductivity")  # ~872 rows, experimental k
    frames.append(_norm(pd.DataFrame(dict(
        formula=_first_col(ck, "formula", "chemicalFormula"),
        kappa300=pd.to_numeric(_first_col(ck, "k_expt", "k-units", "value"),
                               errors="coerce"),
        source="matminer/citrine_k"))))
    return frames


dft_frames, dft_log = [], []
if ONLINE:
    for nm, fn in [("Materials Project", fetch_mp), ("OQMD", fetch_oqmd),
                   ("AFLOW", fetch_aflow), ("Alexandria", fetch_alexandria)]:
        try:
            d = fn()
            dft_frames.append(d)
            dft_log.append(f"{nm}: {len(d)} rows OK")
        except Exception as e:
            dft_log.append(f"{nm}: unavailable ({type(e).__name__}: {str(e)[:110]})")
    try:
        mm = fetch_matminer_frames()
        dft_frames += mm
        dft_log.append("matminer: " + ", ".join(f"{f['source'].iloc[0].split('/')[1]} "
                                                f"{len(f)}" for f in mm if len(f)))
    except Exception as e:
        dft_log.append(f"matminer: unavailable ({type(e).__name__}: {str(e)[:110]})")
else:
    dft_log.append("offline kernel — using cached/curated DFT-level values")

if dft_frames:
    DFT = pd.concat(dft_frames, ignore_index=True)
    # back-fill from cache any source that failed this run, then refresh cache
    if os.path.exists(DFT_CACHE):
        cached = pd.read_csv(DFT_CACHE)
        missing = cached[~cached["source"].isin(set(DFT["source"]))]
        if len(missing):
            DFT = pd.concat([DFT, _norm(missing)], ignore_index=True)
            dft_log.append(f"cache back-fill: {len(missing)} rows from "
                           f"{sorted(missing['source'].unique())}")
    DFT.to_csv(DFT_CACHE, index=False)
elif os.path.exists(DFT_CACHE):
    DFT = pd.read_csv(DFT_CACHE)
    dft_log.append(f"loaded cache: {len(DFT)} rows")
else:
    DFT = pd.DataFrame(columns=SCHEMA)

print("\n".join(dft_log))
print("DFT rows available:", len(DFT))
print(DFT.groupby("source").size().to_string() if len(DFT) else "(empty)")
RES["dft_rows"] = int(len(DFT))
