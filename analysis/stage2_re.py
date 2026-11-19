"""Step 0a of Part 4C: random-effects stage 2 (secondary).

The 36 fire effects from stage 1 (yi) with their within-fire block-bootstrap
SEs (sei; analysis/stage1.py) on rain in years 1-2 (per 10 points of normal),
forest and recent, as in analysis/stage2.py. Fitted with R's metafor:
REML tau^2 (the between-fire variance left after the moderators) and
Knapp-Hartung tests (t with k - p df, the variance scaled by the weighted
residual mean square). CR2 with Bell-McCaffrey df from clubSandwich on the
rma object (working variance SE^2 + tau^2). The unweighted stage 2 stays
confirmatory (docs/hypotheses.md).

Checks: the metafor coefficients equal weighted least squares with weights
1 / (SE^2 + tau^2) (re_wls), and clubSandwich equals analysis/cr2.py with
those weights and working variance 1/w.

Writes data/results/stage2_random_effects.csv (coefficients, Knapp-Hartung
and CR2) and stage2_random_effects_fit.csv (tau^2, I^2, Q).
Usage: .venv/bin/python analysis/stage2_re.py (after analysis/stage1.py)

References (docs/references_checked.md):
  Knapp, G., & Hartung, J. (2003). Improved tests for a random effects meta-regression with a
    single covariate. Statistics in Medicine, 22(17), 2693–2710.
    https://doi.org/10.1002/sim.1482
  Viechtbauer, W. (2010). Conducting meta-analyses in R with the metafor package. Journal of
    Statistical Software, 36(3), 1–48. https://doi.org/10.18637/jss.v036.i03
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import cr2  # noqa: E402
import stage2  # noqa: E402

import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
R_SCRIPT = Path(__file__).resolve().parent / "metafor_check.R"
TERMS = ["rain_per10", "forest", "recent"]


def re_wls(y, X, se, tau2):
    """Weighted least squares with w = 1 / (SE^2 + tau^2), and the
    Knapp-Hartung variance s^2 (X'WX)^-1 with s^2 = sum w e^2 / (k - p)."""
    y, X, se = np.asarray(y, dtype=float), np.asarray(X, dtype=float), np.asarray(se, dtype=float)
    w = 1.0 / (se ** 2 + tau2)
    M = np.linalg.inv((X.T * w) @ X)
    beta = M @ ((X.T * w) @ y)
    e = y - X @ beta
    k, p = X.shape
    s2 = (w * e ** 2).sum() / (k - p)
    V = s2 * M
    se_kh = np.sqrt(np.diag(V))
    return {"beta": beta, "w": w, "vcov_kh": V, "se_kh": se_kh, "df": k - p, "s2": s2,
            "p_kh": 2 * stats.t.sf(np.abs(beta / se_kh), k - p)}


def metafor(data, terms, workdir):
    """R's metafor on data (yi, sei, cl and the terms): tau2, its fit
    statistics, the Knapp-Hartung coefficient table and the CR2 table."""
    workdir = Path(workdir)
    data_path, prefix = workdir / "metafor_input.csv", workdir / "metafor"
    data.to_csv(data_path, index=False, float_format="%.17g")
    subprocess.run(["Rscript", str(R_SCRIPT), str(data_path), str(prefix), *terms],
                   check=True, capture_output=True)
    fit = pd.read_csv(f"{prefix}_fit.csv").iloc[0]
    return {"tau2": float(fit["tau2"]), "fit": fit,
            "coefficients": pd.read_csv(f"{prefix}_coefficients.csv"),
            "cr2": pd.read_csv(f"{prefix}_cr2.csv")}


def main():
    fires = pd.read_csv(RESULTS / "stage1_fire_effects.csv")
    X = stage2.design(fires)
    d = pd.concat([X[TERMS], fires[["fire_effect", "se_block", "cluster_id"]]], axis=1).rename(
        columns={"fire_effect": "yi", "se_block": "sei", "cluster_id": "cl"})
    workdir = RESULTS / "_metafor"
    workdir.mkdir(parents=True, exist_ok=True)
    r = metafor(d, TERMS, workdir)
    for f in workdir.iterdir():
        f.unlink()
    workdir.rmdir()

    mine = re_wls(d["yi"], X.to_numpy(), d["sei"], r["tau2"])
    ours = cr2.cr2(d["yi"].to_numpy(), X.to_numpy(), d["cl"].to_numpy(), weights=mine["w"],
                   inverse_var=True)
    kh, cs = r["coefficients"], r["cr2"]
    gaps = {"beta_vs_wls": np.abs(kh["beta"] - mine["beta"]).max(),
            "se_kh_vs_hand": np.abs(kh["se"] - mine["se_kh"]).max(),
            "cr2_se_vs_cr2py": np.abs(cs["se"] - ours["se"]).max(),
            "cr2_p_vs_cr2py": np.abs(cs["p"] - ours["p"]).max()}
    table = pd.DataFrame({"term": X.columns, "beta": kh["beta"], "se_kh": kh["se"],
                          "df_kh": kh["df"], "p_kh": kh["p"], "ci_lo_kh": kh["ci_lo"],
                          "ci_hi_kh": kh["ci_hi"], "se_cr2": cs["se"], "df_bm": cs["df"],
                          "p_cr2": cs["p"]})
    crit = stats.t.ppf(0.975, table["df_bm"])
    table["ci_lo_cr2"] = table["beta"] - crit * table["se_cr2"]
    table["ci_hi_cr2"] = table["beta"] + crit * table["se_cr2"]
    fit = r["fit"].to_frame().T.assign(**{f"check_{k}": v for k, v in gaps.items()},
                                       weight_ratio=mine["w"].max() / mine["w"].min(),
                                       effective_n=mine["w"].sum() ** 2 / (mine["w"] ** 2).sum())
    table.to_csv(RESULTS / "stage2_random_effects.csv", index=False)
    fit.to_csv(RESULTS / "stage2_random_effects_fit.csv", index=False)
    print(fit.T.to_string())
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
