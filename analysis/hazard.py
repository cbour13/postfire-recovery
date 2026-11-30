"""Discrete-time hazard of recovery (NBR), exploratory.

Complementary log-log regression on point-years at risk, fitted separately for
forest and shrubland fires (decided before the time-to-recovery analysis was
run: shrubland recovers early and forest late, so one model's
proportional-hazards assumption would fail across them).

Rows: every kept burned point, years 1 .. its risk end (analysis/survival.py:
the recovery year for a recovery; otherwise min(censor_year, last observed
natural summer - 1)). The event is 1 in the recovery year: recovery_upper in
the main run, recovery_lower in the lower-bound rerun (as analysis/km.py
does; after the review of the first analysis). Gap summers inside the record
are at risk with no event.
Terms (no intercept):
  years since fire: one dummy per year 1 to 16, then one for 17+ (after the
  review of the first analysis; it was 1 to 10 and 11+)
  severity indicators 2, 3, 4 (class 1 the reference) and recent (vs older)
  severity x period: sev k x (years 6-10) and sev k x (11+), k = 2, 3, 4,
  so the severity indicators are the years 1-5 effects
Weights: area weight x censoring weight (analysis/ipcw.py) by the
Kaplan-Meier rule (survival.km_weight_matrix; after the review of the first
analysis, it was the weight at that year): a row for year t is weighted at
the next observed summer after t, the summer that settles the point's status
at t, and a recovery's row at the observed summer after recovery_upper, the summer that
confirmed it, in both runs.
P(recover at t | at risk) = 1 - exp(-exp(x'beta)): exp(beta) is a hazard
ratio for the underlying continuous-time hazard.

Inference (decided with the design questions of the time-to-recovery
analysis, before it was run): CR1 by inference cluster,
c = G/(G-1) x (N-1)/(N-K), with the expected information as the bread;
t(G - 1) for each hazard ratio and F(q, G - 1) for the joint Wald test of the
six interactions. Approximate: 17 clusters per model.

Writes data/results/hazard_ratios.csv, hazard_coefficients.csv and
hazard_tests.csv, each with a bound column (upper, the main run; lower);
docs/figures/hazard_ratios.png is drawn by analysis/survival_plots.py.
Usage: .venv/bin/python analysis/hazard.py

References (docs/references_checked.md):
  Prentice, R. L., & Gloeckler, L. A. (1978). Regression analysis of grouped survival data
    with application to breast cancer data. Biometrics, 34(1), 57–67.
    https://doi.org/10.2307/2529588
"""
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
FIGURES = result_paths.FIGURES
R_CHECK = Path(__file__).resolve().parent / "cloglog_check.R"
LEVEL = 0.95
PERIODS = (("1-5", 1, 5), ("6-10", 6, 10), ("11+", 11, None))
LAST_SINGLE_YEAR = 16
YEAR_DUMMIES = [str(t) for t in range(1, LAST_SINGLE_YEAR + 1)] + [f"{LAST_SINGLE_YEAR + 1}+"]
VEG_GROUPS = ("forest", "shrubland")
BOUNDS = ("upper", "lower")


# --------------------------------------------------------------- the model

def _cloglog_parts(eta):
    """mu, dmu/deta and (dmu/deta)^2 / (mu (1 - mu)) for the cloglog link."""
    e = np.exp(np.clip(eta, -700, 30))
    mu = -np.expm1(-e)
    dmu = e * np.exp(-e)
    with np.errstate(invalid="ignore", divide="ignore"):
        info = np.where(mu > 0, e * e * np.exp(-e) / mu, 0.0)
    return mu, dmu, info


def loglik(eta, y, w):
    """Weighted Bernoulli log-likelihood under the cloglog link:
    log(1 - mu) = -exp(eta), log(mu) = log(1 - exp(-exp(eta)))."""
    e = np.exp(np.clip(eta, -700, 30))
    return float((w * np.where(y > 0, np.log(-np.expm1(-e)), -e)).sum())


def fit_cloglog(X, y, w, tol=1e-11, max_iter=100):
    """Weighted maximum likelihood by IRLS (Fisher scoring), started like R's
    glm: mu = (w y + 0.5) / (w + 1). A step that lowers the log-likelihood
    is halved until it doesn't (as R's glm does when the deviance rises)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    mu = (w * y + 0.5) / (w + 1)
    eta = np.log(-np.log1p(-mu))
    beta, ll = None, -np.inf
    for _ in range(max_iter):
        mu, dmu, info = _cloglog_parts(eta)
        omega = w * info
        z = eta + (y - mu) / dmu
        XtO = X.T * omega
        new = np.linalg.solve(XtO @ X, XtO @ z)
        new_ll = loglik(X @ new, y, w)
        halvings = 0
        while beta is not None and not new_ll >= ll - 1e-10 * abs(ll) and halvings < 50:
            new = (new + beta) / 2
            new_ll = loglik(X @ new, y, w)
            halvings += 1
        if beta is not None and np.max(np.abs(new - beta)) < tol:
            return new
        beta, ll = new, new_ll
        eta = X @ beta
    raise RuntimeError("cloglog fit did not converge")


def cluster_vcov(X, y, w, beta, cluster):
    """CR1 cluster-robust variance: c B (sum_g s_g s_g') B, B the inverse
    expected information, c = G/(G-1) x (N-1)/(N-K)."""
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    mu, dmu, info = _cloglog_parts(X @ beta)
    bread = np.linalg.inv((X.T * (w * info)) @ X)
    with np.errstate(invalid="ignore", divide="ignore"):
        resid = np.where(mu * (1 - mu) > 0, (np.asarray(y) - mu) * dmu / (mu * (1 - mu)), 0.0)
    scores = X * (w * resid)[:, None]
    ids, pos = np.unique(np.asarray(cluster), return_inverse=True)
    S = np.zeros((len(ids), X.shape[1]))
    np.add.at(S, pos, scores)
    G, (N, K) = len(ids), X.shape
    c = G / (G - 1) * (N - 1) / (N - K)
    return c * bread @ (S.T @ S) @ bread


def wald_f(beta, V, rows, df2):
    """Joint Wald test that the coefficients in rows are all 0: F = W / q
    against F(q, df2)."""
    b = np.asarray(beta, dtype=float)[rows]
    Vr = np.asarray(V, dtype=float)[np.ix_(rows, rows)]
    W = float(b @ np.linalg.solve(Vr, b))
    q = len(rows)
    return {"W": W, "F": W / q, "q": q, "df2": df2, "p": float(stats.f.sf(W / q, q, df2))}


def r_check(data, terms, workdir):
    """R's glm (binomial, cloglog) with sandwich::vcovCL (HC1, cadjust):
    returns (beta, vcov), the intercept first."""
    workdir = Path(workdir)
    paths = [workdir / "cloglog_input.csv", workdir / "cloglog_beta.csv",
             workdir / "cloglog_vcov.csv"]
    data.to_csv(paths[0], index=False, float_format="%.17g")
    subprocess.run(["Rscript", str(R_CHECK), *map(str, paths), *terms],
                   check=True, capture_output=True)
    return (pd.read_csv(paths[1])["beta"].to_numpy(),
            pd.read_csv(paths[2]).to_numpy(dtype=float))


# ---------------------------------------------------------------- the data

def point_years(pts, out, bound="upper"):
    """One row per point and year at risk (see the module docstring); the
    recovery at recovery_upper, or at recovery_lower with bound "lower"."""
    import survival as sv
    event_year = out["recovery_upper"] if bound == "upper" else out["recovery_lower"]
    end = sv.risk_end(out["recovered"], event_year, out["censor_year"], pts.last_observed)
    nxt = sv.next_observed_matrix(pts.obs_code, pts.obs_year, pts.n, pts.W.shape[1])
    W = sv.km_weight_matrix(pts.W, nxt, out["recovered"], event_year, out["recovery_upper"])
    code = np.repeat(np.arange(pts.n), end)
    t = np.arange(len(code)) - np.repeat(np.cumsum(end) - end, end) + 1
    rows = pd.DataFrame({"code": code, "rel_year": t,
                         "event": (out["recovered"][code] & (t == end[code])).astype(float),
                         "w": W[code, t - 1]})
    if (rows["w"] <= 0).any():
        raise ValueError("a point-year at risk has no censoring weight")
    info = pts.df[["event_id", "cluster_id", "veg_group", "fire_group", "severity_class"]]
    return pd.concat([rows, info.iloc[code].reset_index(drop=True)], axis=1)


def period_of(rel_year):
    return np.select([rel_year <= 5, rel_year <= 10], ["1-5", "6-10"], "11+")


def design(rows):
    """The model's columns (no intercept), named as reported."""
    t = rows["rel_year"].to_numpy()
    cols = {f"year {y}": (t == int(y)) if not y.endswith("+") else (t > LAST_SINGLE_YEAR)
            for y in YEAR_DUMMIES}
    sev = rows["severity_class"].to_numpy()
    period = period_of(t)
    for k in (2, 3, 4):
        cols[f"sev{k}"] = sev == k
    cols["recent"] = (rows["fire_group"] == "recent").to_numpy()
    for k in (2, 3, 4):
        for p in ("6-10", "11+"):
            cols[f"sev{k} x {p}"] = (sev == k) & (period == p)
    return pd.DataFrame(cols).astype(float)


def interactions(columns):
    return [i for i, c in enumerate(columns) if " x " in c]


def hazard_ratios(beta, V, columns, df):
    """Severity k vs 1 in each period (main effect plus its interaction) and
    recent vs older, with t(df) intervals and p-values."""
    crit = stats.t.ppf((1 + LEVEL) / 2, df)
    idx = {c: i for i, c in enumerate(columns)}
    rows = []
    contrasts = [(f"severity {k} vs 1", p, [f"sev{k}"] + ([f"sev{k} x {p}"] if p != "1-5" else []))
                 for k in (2, 3, 4) for p, _, _ in PERIODS]
    contrasts.append(("recent vs older", "all", ["recent"]))
    for label, period, terms in contrasts:
        c = np.zeros(len(columns))
        c[[idx[t] for t in terms]] = 1.0
        est, se = c @ beta, np.sqrt(c @ V @ c)
        rows.append({"contrast": label, "period": period, "log_hr": est, "se": se,
                     "hr": np.exp(est), "lower": np.exp(est - crit * se),
                     "upper": np.exp(est + crit * se),
                     "p": 2 * stats.t.sf(abs(est / se), df)})
    return pd.DataFrame(rows)


def fit_group(rows):
    X = design(rows)
    y, w, cl = rows["event"].to_numpy(), rows["w"].to_numpy(), rows["cluster_id"].to_numpy()
    beta = fit_cloglog(X.to_numpy(), y, w)
    V = cluster_vcov(X.to_numpy(), y, w, beta, cl)
    G = len(np.unique(cl))
    return X, beta, V, G


def statsmodels_gap(rows, X, beta):
    import statsmodels.api as sm
    fam = sm.families.Binomial(link=sm.families.links.CLogLog())
    sm_beta = sm.GLM(rows["event"].to_numpy(), X.to_numpy(), family=fam,
                     freq_weights=rows["w"].to_numpy()).fit(tol=1e-12).params
    return float(np.max(np.abs(sm_beta - beta)))


def main():
    from points4c import Points, warehouse_outcomes
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    pts = Points(con)
    out = pts.outcomes(warehouse_outcomes(con))
    con.close()

    coef_rows, hr_rows, test_rows = [], [], []
    for bound in BOUNDS:
        rows_all = point_years(pts, out, bound)
        for veg in VEG_GROUPS:
            rows = rows_all[rows_all["veg_group"] == veg].reset_index(drop=True)
            X, beta, V, G = fit_group(rows)
            se = np.sqrt(np.diag(V))
            coef_rows.append(pd.DataFrame({"bound": bound, "veg_group": veg, "term": X.columns,
                                           "beta": beta, "se_cr1": se, "t": beta / se,
                                           "p": 2 * stats.t.sf(np.abs(beta / se), G - 1)}))
            hr_rows.append(hazard_ratios(beta, V, list(X.columns), G - 1)
                           .assign(bound=bound, veg_group=veg))
            test = wald_f(beta, V, interactions(X.columns), G - 1)
            test_rows.append({"bound": bound, "veg_group": veg, **test, "clusters": G,
                              "fires": rows["event_id"].nunique(),
                              "points": rows["code"].nunique(), "point_years": len(rows),
                              "events": int(rows["event"].sum()),
                              "statsmodels_gap": statsmodels_gap(rows, X, beta)})

    coefs = pd.concat(coef_rows, ignore_index=True)
    hrs = pd.concat(hr_rows, ignore_index=True)
    tests = pd.DataFrame(test_rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    coefs.to_csv(RESULTS / "hazard_coefficients.csv", index=False)
    hrs.to_csv(RESULTS / "hazard_ratios.csv", index=False)
    tests.to_csv(RESULTS / "hazard_tests.csv", index=False)
    print(tests.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(hrs[["bound", "veg_group", "contrast", "period", "hr", "lower", "upper", "p"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
