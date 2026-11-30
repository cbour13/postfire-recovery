"""Landsat 5 and 7 summer NDVI corrected to Landsat 8 equivalents (decided after the
first analysis results).

1. Landsat 5 to 7 line for stored NDVI, the same way as the Landsat 7 to 8
   lines: D = a + b M on the Landsat 5 and 7 pairs of extract/landsat5_check.py
   (D = stored L5 NDVI - stored L7 NDVI, M = their mean), every pair weighted
   equally, CR2 by inference cluster, t on clusters - 1 df; as a map f57:
   L7 = c + d x L5. One pooled line (used) and one per vegetation group
   (reported only). Validation leaving one inference cluster out; pass rule:
   |mean held-out gap| 0.005 or less in both vegetation groups, under 0.01 in
   every fifth of level (pooled fifths of M), and no larger than |mean raw gap|.
2. Chained maps to Landsat 8: g7 = f78 (the pooled Landsat 7 to 8 NDVI line,
   extract/ndvi_calibration.py) and g5 = f78(f57(x)).
3. Corrected summer NDVI, summers through 2012:
     only Landsat 5 scenes (including 1995 to 1998): g5(stored)
     only Landsat 7 scenes (including 2012): g7(stored)
     both: stored + w5 (g5(m5) - m5) + w7 (g7(m7) - m7), where m is that
       sensor's sampled summer median (extract/landsat5_check.py) and w its
       share of the summer's clear scenes
     both, a per-sensor median missing: w5 g5(stored) + w7 g7(stored)
4. Two checks of the shift method in 3, both must pass:
   a. simulation: per-scene values from two sensors with known linear
      offsets; mean absolute error of the shift method against the exact
      median of the mapped scenes 0.001 or less in every gating cell (below);
   b. real NBR, where both sensors share one map: the shift method against the
      exact mapped stored median c + d x stored, mean absolute error 0.001 or
      less.
   Simulation design: scene counts (n5, n7) and level drawn together from the
   stored mixed summers 1999 to 2011 (level: g7 of the stored NDVI); scene dates
   uniform over the summer; per-scene value = level + trend x (date - 0.5) +
   normal noise; each sensor sees it through the inverse of its map. Grid:
   Landsat 5 to 7 distortion 0, 1 or 2 times the fitted f57 (k), Landsat 7 to 8
   distortion 1 or 2 times the fitted f78 (j), noise SD 0.02, 0.05 or 0.10,
   trend 0 or -0.10 over the summer. Gating cells: the fitted Landsat 7 to 8
   map (j = 1) with no or the fitted Landsat 5 to 7 offset (k = 0, 1), every
   noise and trend; the doubled offsets are reported as stress cells only.

If 1 and 4 pass and every corrected value lies in -1 to 1, writes
data/raw/ndvi_correction.csv (point_id, summer_year, ndvi_stored,
ndvi_corrected, method), which run_sql.py loads behind its switch.

Run from the project folder:  .venv/bin/python -I extract/ndvi_correction.py
Reads data/interim/landsat5_check_values.csv and the warehouse (no Earth
Engine run). Writes data/interim/ndvi_correction_tables.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I leaves it off the path
import harmonization_check as hc  # noqa: E402
import landsat5_check as l5  # noqa: E402
import nbr_calibration as nc  # noqa: E402

ROOT = nc.ROOT
NDVI_TABLES = ROOT / "data" / "interim" / "ndvi_calibration_tables.csv"   # holds f78
TABLES_CSV = ROOT / "data" / "interim" / "ndvi_correction_tables.csv"
CORRECTION_CSV = ROOT / "data" / "raw" / "ndvi_correction.csv"
LAST_SUMMER = 2012
MAE_LIMIT = 0.001
SEED = 42
SIM_DRAWS = 20_000
SIGMAS = (0.02, 0.05, 0.10)
TRENDS = (0.0, -0.10)
K_SCALES = (0, 1, 2)          # Landsat 5 to 7 distortion, times the fitted
J_SCALES = (1, 2)             # Landsat 7 to 8 distortion, times the fitted
GATING = {(0, 1), (1, 1)}     # (k, j)


# ------------------------------------------------------------------ maps
def apply(f, x):
    """f = (intercept, slope)."""
    return f[0] + f[1] * np.asarray(x, dtype=float) if np.ndim(x) else f[0] + f[1] * x


def chain(f57, f78):
    """g5 = f78(f57(x)) = c78 + d78 (c57 + d57 x)."""
    return f78[0] + f78[1] * f57[0], f78[1] * f57[1]


def scaled(f, k):
    """The map with its distortion from the identity scaled k times."""
    return k * f[0], 1 + k * (f[1] - 1)


def inverse(f, y):
    return (np.asarray(y, dtype=float) - f[0]) / f[1]


# ------------------------------------------------------------------ the correction
def corrected(stored, n5, n7, m5, m7, g5, g7):
    """Corrected summer values and the method used for each (arrays)."""
    stored, m5, m7 = (np.asarray(a, dtype=float) for a in (stored, m5, m7))
    n5, n7 = np.asarray(n5, dtype=float), np.asarray(n7, dtype=float)
    total = np.where(n5 + n7 > 0, n5 + n7, 1)
    w5, w7 = n5 / total, n7 / total
    both = (n5 > 0) & (n7 > 0)
    medians = ~np.isnan(m5) & ~np.isnan(m7)
    shift = stored + w5 * (apply(g5, m5) - m5) + w7 * (apply(g7, m7) - m7)
    fallback = w5 * apply(g5, stored) + w7 * apply(g7, stored)
    value = np.select([np.isnan(stored), n7 == 0, n5 == 0, medians],
                      [np.nan, apply(g5, stored), apply(g7, stored), shift], fallback)
    method = np.select([np.isnan(stored), n7 == 0, n5 == 0, both & medians],
                       ["none", "l5_only", "l7_only", "shift"], "fallback")
    return value, method


def shift_and_exact(x5, x7, g5, g7):
    """One summer from explicit scenes: the shift method's value and the exact
    median of the mapped scenes."""
    x5, x7 = np.asarray(x5, dtype=float), np.asarray(x7, dtype=float)
    value, _ = corrected(np.median(np.concatenate([x5, x7])), len(x5), len(x7),
                         np.median(x5), np.median(x7), g5, g7)
    return float(value), float(np.median(np.concatenate([apply(g5, x5), apply(g7, x7)])))


def shared_map_error(stored, n5, n7, m5, m7, f):
    """The shift method minus the exact mapped median when both sensors share map
    f, whose exact answer is f(stored)."""
    return corrected(stored, n5, n7, m5, m7, f, f)[0] - apply(f, stored)


def simulate(rows, g5, g7, sigma, trend, rng, keep_scenes=False):
    """rows: n5, n7, level (Landsat 8 scale). One simulated summer per row: scene
    dates uniform over the summer, true value level + trend x (date - 0.5) +
    N(0, sigma), seen by each sensor through the inverse of its map. Returns the
    rows with error = shift method - exact median of mapped scenes."""
    out = rows.reset_index(drop=True).copy()
    out["error"] = np.nan
    scenes = {}
    for (a, b), idx in out.groupby(["n5", "n7"]).groups.items():
        level = out.loc[idx, "level"].to_numpy()[:, None]
        v5 = level + trend * (rng.uniform(size=(len(idx), a)) - 0.5) + rng.normal(0, sigma, (len(idx), a))
        v7 = level + trend * (rng.uniform(size=(len(idx), b)) - 0.5) + rng.normal(0, sigma, (len(idx), b))
        x5, x7 = inverse(g5, v5), inverse(g7, v7)
        stored = np.median(np.concatenate([x5, x7], axis=1), axis=1)
        value, _ = corrected(stored, np.full(len(idx), a), np.full(len(idx), b),
                             np.median(x5, axis=1), np.median(x7, axis=1), g5, g7)
        out.loc[idx, "error"] = value - np.median(np.concatenate([v5, v7], axis=1), axis=1)
        if keep_scenes:
            scenes.update({i: (x5[j], x7[j]) for j, i in enumerate(idx)})
    if keep_scenes:
        out["x5"] = [scenes[i][0] for i in out.index]
        out["x7"] = [scenes[i][1] for i in out.index]
    return out


# ------------------------------------------------------------------ main
def main():
    import duckdb
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    started = time.time()
    con = duckdb.connect(str(nc.WAREHOUSE), read_only=True)
    fires = con.sql("SELECT event_id, veg_group, cluster_id, ignition_year FROM stg_fires").df()
    stored = con.sql(f"""SELECT point_id, summer_year, ndvi, nbr, n_l5, n_l7 FROM raw_point_summer
                         WHERE summer_year <= {LAST_SUMMER}""").df()
    con.close()
    values = pd.read_csv(l5.VALUES_CSV)
    pairs, counts = nc.sensor_pairs(values, pd.read_csv(nc.POINTS_CSV), fires, "L5", "L7")
    print(f"Landsat 5 and 7 pairs: {len(pairs):,} ({counts})")
    tables = []

    # 1. The Landsat 5 to 7 line. loco_gaps maps its l7 column onto its l8 column:
    # here l7 holds Landsat 5 and l8 Landsat 7.
    p = pairs.assign(l7=pairs["ndvi_ols_l5"], l8=pairs["ndvi_ols_l7"])
    p["d"], p["m"] = p["l7"] - p["l8"], (p["l7"] + p["l8"]) / 2
    print("\n" + "=" * 78 + "\n1. LINE: D = a + b M (D = stored L5 NDVI - stored L7 NDVI, M = mean of the two), "
          "equal weight; CR2 by inference cluster, t on clusters - 1 df")
    lines = []
    for name, sub in [("pooled", p)] + [(g, s) for g, s in p.groupby("veg_group")]:
        r = nc.cr2_ols(sub["d"].to_numpy(), np.column_stack([np.ones(len(sub)), sub["m"]]),
                       sub["cluster_id"].to_numpy())
        a, b = r["beta"]
        c, d = nc.line_to_map(a, b)
        lines.append({"line": name, "n": len(sub), "clusters": sub["cluster_id"].nunique(), "df": r["df"],
                      "a": a, "a_low": r["low"][0], "a_high": r["high"][0],
                      "b": b, "b_low": r["low"][1], "b_high": r["high"][1], "c": c, "d": d})
    lines = pd.DataFrame(lines)
    tables.append(lines.assign(table="fitted_lines_l5_l7"))
    print(lines.round(5).to_string(index=False))
    f57 = tuple(lines.iloc[0][["c", "d"]])
    print(f"Map (pooled) f57: L7 = {f57[0]:.5f} + {f57[1]:.5f} x stored L5")

    p["held_pooled"] = nc.loco_gaps(p)
    p["held_group"] = nc.loco_gaps(p, by_group=True)
    p["fifth"] = hc.level_bins(p["m"], np.zeros(len(p)), 5) + 1
    cols = ["d", "held_pooled", "held_group"]
    labels = ["raw gap", "held-out, pooled line", "held-out, per-group lines"]
    by_group, by_fifth = nc.gap_table(p, "veg_group", cols), nc.gap_table(p, "fifth", cols)
    tables += [by_group.assign(table="validation_by_group"), by_fifth.assign(table="validation_by_fifth")]
    print("\nVALIDATION, leaving one inference cluster out: mean gap, L5 (mapped) minus L7 [95%, CR2 by cluster]")
    nc.show(by_group, "veg_group", cols, labels)
    print("By fifth of NDVI level (pooled fifths of M):")
    nc.show(by_fifth, "fifth", cols, labels)
    print(p.groupby("fifth")["m"].agg(["min", "max", "mean"]).round(4).to_string())
    verdicts = {}
    for name, col in (("pooled line", "held_pooled"), ("per-group lines", "held_group")):
        ok, why = nc.validation_pass(
            {r["veg_group"]: (r[f"{col}_mean"], r["d_mean"]) for _, r in by_group.iterrows()},
            by_fifth[f"{col}_mean"].tolist(), group_at_most=True)
        verdicts[name] = ok
        print(f"  {name}: {'PASS' if ok else 'FAIL'}" + ("" if ok else f" ({'; '.join(why)})"))
    gate1 = verdicts["pooled line"]

    # 2. Chained maps.
    ndvi_lines = pd.read_csv(NDVI_TABLES)
    f78 = tuple(ndvi_lines[(ndvi_lines["table"] == "fitted_lines") & (ndvi_lines["line"] == "pooled")]
                .iloc[0][["c", "d"]])
    g5, g7 = chain(f57, f78), f78
    print(f"\n2. CHAINED MAPS: f78 L8 = {f78[0]:.5f} + {f78[1]:.5f} x L7;  "
          f"g7 = f78;  g5 = f78(f57(x)) = {g5[0]:.5f} + {g5[1]:.5f} x L5")
    tables.append(pd.DataFrame([{"map": "f57", "intercept": f57[0], "slope": f57[1]},
                                {"map": "f78", "intercept": f78[0], "slope": f78[1]},
                                {"map": "g5", "intercept": g5[0], "slope": g5[1]},
                                {"map": "g7", "intercept": g7[0], "slope": g7[1]}]).assign(table="maps"))

    # Per-sensor sampled medians for the stored summers (1999 to 2011).
    med = values.pivot_table(index=["point_id", "summer"], columns="sensor",
                             values=["ndvi_ols", "nbr_raw"], aggfunc="first")
    med.columns = [f"{v}_{s.lower()}" for v, s in med.columns]
    s = stored.merge(med.reset_index().rename(columns={"summer": "summer_year"}),
                     on=["point_id", "summer_year"], how="left")
    mixed = s[(s["n_l5"] > 0) & (s["n_l7"] > 0)]

    # 4a. Simulation.
    rng = np.random.default_rng(SEED)
    draw = mixed.sample(SIM_DRAWS, replace=True, random_state=SEED)
    rows = pd.DataFrame({"n5": draw["n_l5"].to_numpy(), "n7": draw["n_l7"].to_numpy(),
                         "level": apply(g7, draw["ndvi"].to_numpy())})
    sim = []
    for k in K_SCALES:
        for j in J_SCALES:
            sg5, sg7 = chain(scaled(f57, k), scaled(f78, j)), scaled(f78, j)
            for sigma in SIGMAS:
                for trend in TRENDS:
                    e = simulate(rows, sg5, sg7, sigma, trend, rng)
                    sim.append({"k_l5_l7": k, "j_l7_l8": j, "sigma": sigma, "trend": trend,
                                "gating": (k, j) in GATING, "mae": e["error"].abs().mean(),
                                "mean_error": e["error"].mean(), "p95_abs": e["error"].abs().quantile(0.95),
                                "max_abs": e["error"].abs().max()})
                    if (k, j, sigma, trend) == (1, 1, 0.05, 0.0):
                        e["scenes"] = pd.cut(e["n5"] + e["n7"], [1, 4, 8, 12, 16, 40])
                        by_n = e.groupby("scenes", observed=True)["error"].agg(
                            n="size", mae=lambda x: x.abs().mean()).reset_index()
    sim = pd.DataFrame(sim)
    tables.append(sim.assign(table="simulation"))
    print("\n" + "=" * 78 + f"\n4a. SIMULATION: shift method minus exact median of mapped scenes, {SIM_DRAWS:,} "
          f"summers per cell (scene counts and levels from {len(mixed):,} stored mixed summers)")
    print(sim.round(5).to_string(index=False))
    print("Fitted offsets, noise 0.05, no trend, by total clear scenes:")
    print(by_n.round(5).to_string(index=False))
    gate4a = bool((sim.loc[sim["gating"], "mae"] <= MAE_LIMIT).all())
    print(f"  gating cells: largest MAE {sim.loc[sim['gating'], 'mae'].max():.5f} -> "
          f"{'PASS' if gate4a else 'FAIL'};  stress cells: largest MAE {sim.loc[~sim['gating'], 'mae'].max():.5f} "
          "(reported only)")
    # How noisy are real scenes? Both medians mapped to Landsat 8: their difference
    # is roughly normal-median noise, var ~ (pi / 2) sigma^2 (1/n5 + 1/n7), plus any
    # point-to-point spread in the sensor offset (so this is an upper bound).
    both = mixed.dropna(subset=["ndvi_ols_l5", "ndvi_ols_l7"])
    r = apply(g5, both["ndvi_ols_l5"]) - apply(g7, both["ndvi_ols_l7"])
    implied = np.sqrt(r.var() / (np.pi / 2 * (1 / both["n_l5"] + 1 / both["n_l7"]).mean()))
    print(f"  real per-scene noise implied by the two mapped medians (upper bound): SD {implied:.3f}")

    # 4b. Real NBR.
    nbr_map = pd.read_csv(nc.MAP_CSV).iloc[0]
    fn = (float(nbr_map["intercept"]), float(nbr_map["slope"]))
    nb = mixed.dropna(subset=["nbr", "nbr_raw_l5", "nbr_raw_l7"])
    err = shared_map_error(nb["nbr"], nb["n_l5"], nb["n_l7"], nb["nbr_raw_l5"], nb["nbr_raw_l7"], fn)
    gate4b = bool(np.abs(err).mean() <= MAE_LIMIT)
    nbr_check = {"summers": len(nb), "missing_medians": len(mixed) - len(nb), "mae": float(np.abs(err).mean()),
                 "mean_error": float(err.mean()), "p95_abs": float(np.quantile(np.abs(err), 0.95)),
                 "max_abs": float(np.abs(err).max())}
    tables.append(pd.DataFrame([nbr_check]).assign(table="real_nbr_check"))
    print("\n4b. REAL NBR (both sensors share the NBR map L8 = "
          f"{fn[0]:.5f} + {fn[1]:.5f} x NBR): shift method minus exact mapped stored median, "
          f"{nbr_check['summers']:,} mixed summers ({nbr_check['missing_medians']} missing a median)")
    print(f"  MAE {nbr_check['mae']:.6f}, mean {nbr_check['mean_error']:+.6f}, 95th percentile |error| "
          f"{nbr_check['p95_abs']:.6f}, largest {nbr_check['max_abs']:.6f} -> {'PASS' if gate4b else 'FAIL'}")

    # 3. The corrected values.
    value, method = corrected(s["ndvi"], s["n_l5"], s["n_l7"], s["ndvi_ols_l5"], s["ndvi_ols_l7"], g5, g7)
    s = s.assign(ndvi_corrected=value, method=method)
    s["change"] = s["ndvi_corrected"] - s["ndvi"]
    summary = s.groupby("method").agg(rows=("method", "size"), mean_stored=("ndvi", "mean"),
                                      mean_corrected=("ndvi_corrected", "mean"), mean_change=("change", "mean"),
                                      min_corrected=("ndvi_corrected", "min"),
                                      max_corrected=("ndvi_corrected", "max")).reset_index()
    tables.append(summary.assign(table="corrected_by_method"))
    print("\n3. CORRECTED SUMMERS through 2012, by method:")
    print(summary.round(4).to_string(index=False))
    out_of_range = int(((s["ndvi_corrected"] < -1) | (s["ndvi_corrected"] > 1)).sum())
    print(f"  corrected values outside -1 to 1: {out_of_range}; mixed summers that fell back "
          f"(a per-sensor median missing): {int((s['method'] == 'fallback').sum())}")

    pd.concat(tables, ignore_index=True).to_csv(TABLES_CSV, index=False)
    gates = {"1 Landsat 5 to 7 line": gate1, "4a simulation": gate4a, "4b real NBR": gate4b}
    print("\nCHECKS: " + "; ".join(f"{g} {'PASS' if ok else 'FAIL'}" for g, ok in gates.items()))
    CORRECTION_CSV.unlink(missing_ok=True)
    if not all(gates.values()):
        print("A CHECK FAILED: NDVI stays as stored (no correction file)")
    elif out_of_range:
        print("CORRECTED VALUES OUTSIDE -1 TO 1: a decision is needed (no correction file)")
    else:
        s.loc[s["method"] != "none", ["point_id", "summer_year", "ndvi", "ndvi_corrected", "method"]].rename(
            columns={"ndvi": "ndvi_stored"}).to_csv(CORRECTION_CSV, index=False)
        print(f"ALL CHECKS PASS: wrote {CORRECTION_CSV.relative_to(ROOT)}")
    print(f"Wrote {TABLES_CSV.relative_to(ROOT)}; {(time.time() - started) / 60:.1f} min in all")


if __name__ == "__main__":
    main()
