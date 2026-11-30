"""Inverse-probability-of-censoring weights (decided before the first analysis
was run).

Managers replant and salvage-log where natural recovery looks worst, so a
point whose record ends by reburn or management is not a random loss. One
discrete-time logistic model of that event, fitted separately for NBR and
NDVI, gives each kept burned point a weight for every natural post-fire
summer.

Rows (shifted by one, also decided then). Row t of a point asks: its record
was natural through summer t - 1; is summer t still natural?
  censor_reason none:        rows 1 .. L, no event (L = last natural summer)
  reburn or management:      rows 1 .. L + 1, the event in row L + 1
                             (L = 0 when the record ends before year 1)
Every post-fire point-year counts, recovered or not. Gap and end-of-data
censoring are treated as uninformative and not modeled.

Full model covariates: severity class (indicators, class 1 the reference),
distance to edge (km), slope (degrees), owner group (indicators, Forest
Service the reference), vegetation group, prev_ri (the RI of the latest
observed summer before t; 0 with none observed yet, flagged by none_yet;
gaps carry the last observed RI forward), years-since-fire bins (1-2, 3-5,
6-10, 11-15, 16+), and one indicator per fire with an L2 penalty
lambda = 0.01 (a normal prior with SD 10 on each fire's log-odds), so fires
with no events stay finite. Nothing else is penalized.
Numerator model: the years-since-fire bins only.

Stabilized weight for a point still natural at summer t:
  W(t) = product over rows s = 1 .. t of P(no event | numerator) / P(no event | full)
trimmed (capped) at the 1st and 99th percentiles of all natural point-year
weights of the index.

Writes data/results/ipcw_weights.parquet (point_id, idx, rel_year,
weight_raw, weight), data/results/ipcw_coefficients.csv and
data/results/ipcw_summary.csv (weight_summary per index at lambda 0.01 and
at the check lambda 1).

Usage: .venv/bin/python analysis/ipcw.py

References (docs/references_checked.md):
  Robins, J. M., & Finkelstein, D. M. (2000). Correcting for noncompliance and dependent
    censoring in an AIDS clinical trial with inverse probability of censoring weighted (IPCW)
    log-rank tests. Biometrics, 56(3), 779–788. https://doi.org/10.1111/j.0006-341X.2000.00779.x
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
INDICES = ("nbr", "ndvi")
EVENTS = ("reburn", "management")
YEAR_BINS = [("1-2", 1, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11-15", 11, 15), ("16+", 16, None)]
LAMBDA = 0.01
LAMBDA_CHECK = 1.0
TRIM = (1, 99)


# ---------------------------------------------------------------- the rules

def year_bin(rel_year):
    r = np.asarray(rel_year)
    labels = [label for label, _, _ in YEAR_BINS]
    conditions = [(r >= lo) & (r <= (np.inf if hi is None else hi)) for _, lo, hi in YEAR_BINS]
    return np.select(conditions, labels, default=None)


def build_rows(points, observed_ri):
    """One row per point and year at risk (see the module docstring).

    points: point_id, censor_reason, last_natural (0 if none), last_year
    (last post-fire summer in the data), plus any covariates to carry.
    observed_ri: point_id, rel_year, ri for the point's observed summers.
    Adds rel_year, event, natural (summer rel_year is natural, so its weight
    is used), prev_ri and none_yet. Sorted by point_id and rel_year.
    """
    pts = points.reset_index(drop=True)
    has_event = pts["censor_reason"].isin(EVENTS).to_numpy()
    n_rows = pts["last_natural"].to_numpy() + has_event
    if (n_rows > pts["last_year"].to_numpy()).any():
        raise ValueError("a reburn or management event after the last summer of data")
    rows = pts.loc[pts.index.repeat(n_rows)].reset_index(drop=True)
    rows["rel_year"] = rows.groupby("point_id").cumcount() + 1
    rows["event"] = (rows["censor_reason"].isin(EVENTS)
                     & (rows["rel_year"] == rows["last_natural"] + 1)).astype(int)
    rows["natural"] = rows["rel_year"] <= rows["last_natural"]

    # The RI of summer s is known from row s + 1 on; take the latest one.
    seen = pd.DataFrame({"point_id": observed_ri["point_id"].astype(str),
                         "from_row": observed_ri["rel_year"].astype("int64") + 1,
                         "prev_ri": observed_ri["ri"].astype(float)})
    rows = rows.assign(rel_year=rows["rel_year"].astype("int64")).sort_values("rel_year")
    rows = pd.merge_asof(rows, seen.sort_values("from_row"), left_on="rel_year",
                         right_on="from_row", by="point_id", direction="backward")
    rows["none_yet"] = rows["prev_ri"].isna().astype(int)
    rows["prev_ri"] = rows["prev_ri"].fillna(0.0)
    return (rows.drop(columns="from_row").sort_values(["point_id", "rel_year"])
            .reset_index(drop=True))


def fit_logistic(X, y, penalty, tol=1e-10, max_iter=200):
    """Logistic regression by Newton-Raphson, maximizing
    log-likelihood - 1/2 * sum(penalty * beta^2); penalty is one value per
    column (0 for unpenalized). Steps are halved when they don't improve it."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    lam = np.asarray(penalty, dtype=float)

    def objective(b):
        eta = X @ b
        return (y * eta - np.logaddexp(0, eta)).sum() - 0.5 * (lam * b ** 2).sum()

    beta = np.zeros(X.shape[1])
    obj = objective(beta)
    for _ in range(max_iter):
        p = expit(X @ beta)
        grad = X.T @ (y - p) - lam * beta
        hess = (X * (p * (1 - p))[:, None]).T @ X + np.diag(lam)
        step = np.linalg.solve(hess, grad)
        t = 1.0
        while True:
            new = beta + t * step
            new_obj = objective(new)
            if new_obj >= obj - 1e-12 or t < 1e-8:
                break
            t /= 2
        beta, obj = new, new_obj
        if np.max(np.abs(t * step)) < tol:
            return beta
    raise RuntimeError("logistic fit did not converge")


def predict(X, beta):
    return expit(np.asarray(X, dtype=float) @ beta)


def cumulative_weights(rows, h_full, h_num=None):
    """W at each row: the running product, within the point, of
    (1 - h_num) / (1 - h_full); numerator 1 when h_num is None. rows must be
    sorted by point_id and rel_year."""
    num = 1.0 if h_num is None else 1 - np.asarray(h_num)
    ratio = pd.Series(num / (1 - np.asarray(h_full)))
    return ratio.groupby(rows["point_id"].to_numpy()).cumprod().to_numpy()


def weights_from_coefficients(X, beta, Xn, beta_n, point_id, lo, hi):
    """Stabilized weights for rows the models were not fitted on: hazards from
    the given coefficients, the running product within each point, capped at
    lo and hi (caps taken from the fires the models were fitted on). Rows
    must be sorted by point and year. Used for held-out fires, whose full
    model has no fire effect (docs/model_spec.md, section 6)."""
    raw = cumulative_weights(pd.DataFrame({"point_id": np.asarray(point_id)}),
                             h_full=predict(X, beta), h_num=predict(Xn, beta_n))
    return np.clip(raw, lo, hi)


def trim(weights, lower=TRIM[0], upper=TRIM[1]):
    """Cap weights at their lower and upper percentiles (numpy's linear rule)."""
    w = np.asarray(weights, dtype=float)
    lo, hi = np.percentile(w, [lower, upper])
    return np.clip(w, lo, hi), lo, hi


# ------------------------------------------------------------- the pipeline

def full_design(rows, fires, lam):
    """The full model's columns and their penalties."""
    cols = {f"bin_{b}": rows["bin"] == b for b, _, _ in YEAR_BINS}
    cols.update({f"severity_{k}": rows["severity_class"] == k for k in (2, 3, 4)})
    cols.update({f"owner_{g}": rows["owner_group"] == g
                 for g in ("other_federal", "state_local", "private")})
    cols["shrubland"] = rows["veg_group"] == "shrubland"
    cols["slope_deg"] = rows["slope_deg"]
    cols["dist_to_edge_km"] = rows["dist_to_edge_m"] / 1000
    cols["prev_ri"] = rows["prev_ri"]
    cols["none_yet"] = rows["none_yet"]
    n_free = len(cols)
    cols.update({f"fire_{f}": rows["event_id"] == f for f in fires})
    X = pd.DataFrame(cols).astype(float)
    penalty = np.r_[np.zeros(n_free), np.full(len(fires), lam)]
    return X, penalty


def numerator_design(rows):
    return pd.DataFrame({f"bin_{b}": rows["bin"] == b for b, _, _ in YEAR_BINS}).astype(float)


def load_points(con):
    """Kept burned points with the covariates and where their record ends."""
    return con.execute("""
        SELECT m.point_id, m.event_id, m.fire_name, m.veg_group, m.severity_class,
               m.slope_deg, m.dist_to_edge_m, m.owner_group, p.censor_reason,
               coalesce(max(s.rel_year) FILTER (WHERE s.is_natural), 0) AS last_natural,
               max(s.rel_year) AS last_year
        FROM mart_point_recovery AS m
        JOIN stg_points AS p USING (point_id)
        JOIN stg_point_summer AS s USING (point_id)
        WHERE s.period = 'post'
        GROUP BY ALL
        ORDER BY m.point_id
    """).df()


def load_observed_ri(con):
    return con.execute("""
        SELECT r.point_id, r.rel_year, r.ri_nbr, r.ri_ndvi
        FROM int_point_year_ri AS r JOIN mart_point_recovery USING (point_id)
        WHERE r.period = 'post'
    """).df()


def weights_for(points, observed, idx, lam):
    """Fit both models for one index; return (natural rows with weights,
    coefficients)."""
    rows = build_rows(points, observed.rename(columns={f"ri_{idx}": "ri"})
                      [["point_id", "rel_year", "ri"]].dropna())
    rows["bin"] = year_bin(rows["rel_year"])
    fires = sorted(points["event_id"].unique())
    X, penalty = full_design(rows, fires, lam)
    Xn = numerator_design(rows)
    y = rows["event"].to_numpy()
    beta = fit_logistic(X.to_numpy(), y, penalty)
    beta_num = fit_logistic(Xn.to_numpy(), y, np.zeros(Xn.shape[1]))
    rows["weight_raw"] = cumulative_weights(rows, h_full=predict(X.to_numpy(), beta),
                                            h_num=predict(Xn.to_numpy(), beta_num))
    natural = rows[rows["natural"]].copy()
    natural["weight"], lo, hi = trim(natural["weight_raw"])
    natural["idx"] = idx
    coefs = pd.concat([pd.DataFrame({"model": "full", "term": X.columns, "coef": beta}),
                       pd.DataFrame({"model": "numerator", "term": Xn.columns, "coef": beta_num})])
    info = {"rows": len(rows), "events": int(y.sum()), "trim_lo": lo, "trim_hi": hi}
    return natural, coefs.assign(idx=idx, lam=lam), info


def weight_summary(natural, info, idx, lam):
    """One row of ipcw_summary.csv: the fit's size, the raw and trimmed
    weights' min, 1st percentile, median, 99th percentile and max, the share
    trimmed, the caps, and the smallest and largest mean trimmed weight
    across years since fire."""
    q = ("min", "p1", "median", "p99", "max")
    row = {"idx": idx, "lam": lam, "rows_at_risk": info["rows"], "events": info["events"],
           "natural_point_years": len(natural)}
    for kind, col in (("raw", "weight_raw"), ("trimmed", "weight")):
        row.update({f"{kind}_{name}": v for name, v in
                    zip(q, np.percentile(natural[col], [0, 1, 50, 99, 100]))})
    by_year = natural.groupby("rel_year")["weight"].mean()
    row.update(share_trimmed=float((natural["weight"] != natural["weight_raw"]).mean()),
               cap_lo=info["trim_lo"], cap_hi=info["trim_hi"],
               trimmed_mean_by_year_min=by_year.min(), trimmed_mean_by_year_max=by_year.max())
    return row


def summarize(natural, info, label, idx, lam):
    s = weight_summary(natural, info, idx, lam)
    print(f"\n{label}: {s['rows_at_risk']:,} rows at risk, {s['events']:,} events, "
          f"{s['natural_point_years']:,} natural point-years")
    print("              min      p1   median     p99      max")
    for kind in ("raw", "trimmed"):
        print(f"  {kind:<8}" + " ".join(f"{s[f'{kind}_{n}']:8.4f}"
                                      for n in ("min", "p1", "median", "p99", "max")))
    print(f"  share trimmed: {s['share_trimmed']:.4f} (caps {s['cap_lo']:.4f}, {s['cap_hi']:.4f})")
    return s


def main():
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    points = load_points(con)
    observed = load_observed_ri(con)
    con.close()

    saved, coefs, summaries = [], [], []
    for idx in INDICES:
        natural, c, info = weights_for(points, observed, idx, LAMBDA)
        summaries.append(summarize(natural, info, f"{idx.upper()}, lambda {LAMBDA}", idx, LAMBDA))
        by_fire = (natural.groupby("fire_name")["weight"].mean().sort_values(ascending=False))
        print("  largest mean weight by fire (trimmed): "
              + ", ".join(f"{f} {v:.3f}" for f, v in by_fire.head(5).items()))
        by_year = natural.groupby("rel_year")[["weight_raw", "weight"]].mean()
        print("  mean weight by year (raw / trimmed): "
              + ", ".join(f"{y}: {r:.3f}/{t:.3f}" for y, (r, t) in by_year.iterrows()))
        zero = points.groupby("event_id")["censor_reason"].apply(lambda s: s.isin(EVENTS).sum())
        zero = [f"fire_{e}" for e in zero[zero == 0].index]
        z = c[(c["model"] == "full") & c["term"].isin(zero)]["coef"]
        print(f"  zero-event fires' coefficients: {z.min():.2f} to {z.max():.2f}")
        saved.append(natural)
        coefs.append(c)

        check, c_check, info_check = weights_for(points, observed, idx, LAMBDA_CHECK)
        summaries.append(summarize(check, info_check, f"{idx.upper()}, check lambda {LAMBDA_CHECK}",
                                   idx, LAMBDA_CHECK))
        coefs.append(c_check)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = pd.concat(saved, ignore_index=True)[["point_id", "idx", "rel_year", "weight_raw", "weight"]]
    out.to_parquet(RESULTS / "ipcw_weights.parquet", index=False)
    pd.concat(coefs, ignore_index=True).to_csv(RESULTS / "ipcw_coefficients.csv", index=False)
    pd.DataFrame(summaries).to_csv(RESULTS / "ipcw_summary.csv", index=False)
    print(f"\nwrote {len(out):,} rows to {RESULTS / 'ipcw_weights.parquet'}")


if __name__ == "__main__":
    main()
