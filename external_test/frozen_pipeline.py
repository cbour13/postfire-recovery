"""The frozen pipeline for the external test (docs/freeze.md): what is frozen
from the 36 fires, where a run may write, and the pieces of the analysis that
use the frozen values. run_external.py drives it.

Frozen from the 36 fires (files under calibration/frozen/ and data/frozen/,
checked against calibration/frozen/manifest.json before every run):
  the NBR line (calibration/nbr_l7_to_l8.csv) and the NDVI band lines
  (calibration/band_maps.csv); the screen cutoffs (in sql/staging); the
  pooled thresholds each fire's threshold is shrunk toward and sigma2_between
  (pooling.csv); the block size (settings.json); the censoring model's
  coefficients and caps (censoring_model.csv, censoring_caps.csv); the
  common bar, pooled with control weights and with equal weight per fire
  (common_bars.csv); the three saved model fits with their label cutoffs
  (data/frozen/model/).
Computed per fire, as the method defines: control weights, the control
trend, the recovery index, each fire's own threshold and its SE.

Censoring weights. The frozen model is the 36 fires' full model with its
fire indicators: a new fire's rows have every fire column 0, so its hazard
uses the free coefficients alone (the average training fire), as held-out
fires are scored in the model validation (docs/model_spec.md, section 6,
fix 1); a fire of the 36 keeps its own fire effect, so its stored weights
come back. Weights are capped at the 36 fires' 1st and 99th percentiles.
The linear predictor is computed in blocks of the fit's own number of rows,
each padded with zero rows (linear_predictor): the numerical library sums a
row's terms in an order that depends on the matrix's size, so this gives the
fitted run's products bit for bit (checked, docs/freeze.md); zero rows change
no other row.

NDVI band lines. calibration/band_maps.csv holds the adopted lines with 16
significant digits; the stored corrected medians were made from the
calibration run's full-precision lines. band_lines.csv freezes those same
lines at full precision (within 1e-15 of band_maps.csv, which is printed to
16 decimal places; checked).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
for sub in ("analysis", "sql", "model", "extract"):
    sys.path.insert(0, str(ROOT / sub))
import ipcw  # noqa: E402
import labels as lb  # noqa: E402

OUT_ROOT = ROOT / "data" / "results_external"
PROTECTED = (ROOT / "data" / "results_v2", ROOT / "data" / "results", ROOT / "data" / "archive_v1")
FROZEN_DIR = ROOT / "calibration" / "frozen"
FROZEN_DATA = ROOT / "data" / "frozen"
MANIFEST = FROZEN_DIR / "manifest.json"
POOLING_CSV = FROZEN_DIR / "pooling.csv"
COMMON_BARS_CSV = FROZEN_DIR / "common_bars.csv"
CENSORING_CSV = FROZEN_DIR / "censoring_model.csv"
CAPS_CSV = FROZEN_DIR / "censoring_caps.csv"
SETTINGS_JSON = FROZEN_DIR / "settings.json"
BAND_LINES_CSV = FROZEN_DIR / "band_lines.csv"
FIRES_36_CSV = FROZEN_DIR / "fires_36.csv"
MODEL_DIR = FROZEN_DATA / "model"
MODELS = ("logistic", "logistic_x", "hgb_mono")

# The sampling design and the export window, as in extract/sample_points.py
# (250 points per severity class 1 to 4 and 1,000 controls per fire) and
# extract/ndvi_annual.py (summers from the ignition year minus 7 to 2026).
POINTS_PER_FIRE = 250 * 4 + 1000
YEARS_BEFORE, LAST_SUMMER = 7, 2026
MIN_CLUSTERS_FOR_INTERVAL = 3


# ---------------------------------------------------------------- the guard

def check_out(path):
    """A run folder strictly inside data/results_external/, never in or under
    the project's other results. Returns it resolved."""
    p = Path(path).resolve()
    if p == OUT_ROOT or OUT_ROOT not in p.parents:
        raise SystemExit(f"{p} is not a run folder under {OUT_ROOT}")
    if any(p == q or q in p.parents for q in PROTECTED):
        raise SystemExit(f"{p} lies in a protected results folder")
    return p


# ----------------------------------------------------------- frozen files

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen(manifest=MANIFEST):
    """Every frozen file and input layer listed in the manifest has its
    recorded SHA-256, or the run stops."""
    m = json.loads(Path(manifest).read_text())
    bad = [rel for rel, digest in m["files"].items() if not (ROOT / rel).exists() or sha256(ROOT / rel) != digest]
    if bad:
        raise SystemExit(f"STOP: {len(bad)} frozen file(s) missing or changed since the freeze: {bad[:5]}")
    return m


def load_frozen():
    """The frozen values a run uses."""
    settings = json.loads(SETTINGS_JSON.read_text())
    coef = pd.read_csv(CENSORING_CSV, float_precision="round_trip")
    caps = pd.read_csv(CAPS_CSV, float_precision="round_trip").iloc[0]
    fires36 = pd.read_csv(FIRES_36_CSV)
    bars = pd.read_csv(COMMON_BARS_CSV, float_precision="round_trip")
    return {"settings": settings, "fires36": sorted(fires36["event_id"]),
            "design_rows": int(settings["censoring_design_rows"]),
            "beta_full": coef[coef["model"] == "full"].set_index("term")["coef"],
            "beta_num": coef[coef["model"] == "numerator"].set_index("term")["coef"],
            "cap_lo": float(caps["trim_lo"]), "cap_hi": float(caps["trim_hi"]), "common_bars": bars}


# ------------------------------------------------------ censoring weights

def frozen_design(rows, fires36):
    """The full censoring model's columns for these rows with the 36 fires'
    fire indicators, in the fitted model's order (ipcw.full_design)."""
    X, _ = ipcw.full_design(rows, list(fires36), ipcw.LAMBDA)
    return X


def linear_predictor(X, beta, block_rows):
    """X @ beta in blocks of block_rows rows, each padded with zero rows to
    that size (column-major, as the fit's design), so each row's terms are
    summed in the fit's order."""
    X, beta = np.asarray(X, dtype=float), np.asarray(beta, dtype=float)
    out = np.empty(len(X))
    for start in range(0, len(X), block_rows):
        chunk = X[start:start + block_rows]
        block = np.zeros((block_rows, X.shape[1]), order="F")
        block[:len(chunk)] = chunk
        out[start:start + len(chunk)] = (block @ beta)[:len(chunk)]
    return out


def hazard(X, beta, block_rows=None):
    """ipcw.predict's hazard, 1 / (1 + exp(-X beta)); with block_rows, the
    linear predictor from linear_predictor."""
    if block_rows is None:
        return ipcw.predict(np.asarray(X, dtype=float), np.asarray(beta, dtype=float))
    return expit(linear_predictor(X, beta, block_rows))


def capped_weights(point_id, h_full, h_num, lo, hi):
    """The stabilized weight (ipcw.cumulative_weights), capped at lo and hi.
    Rows sorted by point and year."""
    raw = ipcw.cumulative_weights(pd.DataFrame({"point_id": np.asarray(point_id)}), h_full=h_full, h_num=h_num)
    return np.clip(raw, lo, hi)


def censoring_weights(con, frozen):
    """NBR censoring weights from the frozen model, in ipcw_weights.parquet's
    columns: point_id, idx, rel_year, weight_raw, weight (natural rows), the
    rows built exactly as analysis/ipcw.weights_for builds them."""
    points = ipcw.load_points(con)
    observed = ipcw.load_observed_ri(con)
    rows = ipcw.build_rows(points, observed.rename(columns={"ri_nbr": "ri"})[["point_id", "rel_year", "ri"]].dropna())
    rows["bin"] = ipcw.year_bin(rows["rel_year"])
    X = frozen_design(rows, frozen["fires36"])
    if list(X.columns) != list(frozen["beta_full"].index):
        raise SystemExit("the censoring design's columns differ from the frozen model's")
    Xn = ipcw.numerator_design(rows)
    if list(Xn.columns) != list(frozen["beta_num"].index):
        raise SystemExit("the numerator design's columns differ from the frozen model's")
    rows["weight_raw"] = ipcw.cumulative_weights(
        rows, h_full=hazard(X.to_numpy(), frozen["beta_full"].to_numpy(), frozen["design_rows"]),
        h_num=hazard(Xn.to_numpy(), frozen["beta_num"].to_numpy(), frozen["design_rows"]))
    natural = rows[rows["natural"]].copy()
    natural["weight"] = np.clip(natural["weight_raw"].to_numpy(), frozen["cap_lo"], frozen["cap_hi"])
    natural["idx"] = "nbr"
    new_fires = sorted(set(points["event_id"]) - set(frozen["fires36"]))
    return natural[["point_id", "idx", "rel_year", "weight_raw", "weight"]].reset_index(drop=True), new_fires


# ---------------------------------------------------------- counts, labels

def expected_counts(fires):
    """Fires, points and point-summers a list must give (the sampling design
    and the export window)."""
    years = pd.to_datetime(fires["ignition_date"]).dt.year
    return {"fires": int(len(fires)), "points": int(POINTS_PER_FIRE * len(fires)),
            "point_summers": int((POINTS_PER_FIRE * (LAST_SUMMER - (years - YEARS_BEFORE) + 1)).sum())}


def labels(ri3, veg, censor_reason, cutoffs):
    """(labeled, slow): labeled points have an observed year-3 index and are
    not gap-censored (model/label_engine.py); slow is 1 below the vegetation
    group's frozen cutoff, 0 otherwise, NaN off the labeled points."""
    ri3 = np.asarray(ri3, dtype=float)
    labeled = ~np.isnan(ri3) & (np.asarray(censor_reason, dtype=object) != "gap")
    return labeled, lb.slow_labels(ri3, veg, cutoffs, labeled)


def interval_possible(n_clusters):
    """An interval by test inversion needs a p-value below 0.05 to be reachable:
    with 2 clusters the Webb draws give 36 statistics and it is not."""
    return n_clusters >= MIN_CLUSTERS_FOR_INTERVAL
