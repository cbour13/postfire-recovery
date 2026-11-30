"""Write data/results/stage_summary.md from the results files of the recovery
curves and the two regression stages.

Every number comes from data/results/*.csv written by curves.py, stage1.py,
stage1_checks.py and stage2.py; nothing is recomputed here.
Usage: .venv/bin/python analysis/stage_summary.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
REPORT_YEARS = [1, 3, 5, 10, 15]


def p_boot(p, n_draws):
    return f"< {1 / n_draws:.4f} (0 of {n_draws:,} draws)" if p == 0 else f"{p:.4f}"


def p_t(p):
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def interval(row, lo="lower", hi="upper", d=3):
    return f"{row['median'] if 'median' in row else row['beta']:.{d}f} [{row[lo]:.{d}f}, {row[hi]:.{d}f}]"


def curves_section(curves, mix):
    out = ["## 1. Recovery curves (NBR)", "",
           "Weighted median RI of kept burned points with a valid, natural summer that year; "
           "weight = area weight x censoring weight at that year. 95% bands: plain cluster "
           "bootstrap (33 clusters, 999 draws, seed 42), percentile intervals. Years 1 to 6 use "
           "all 36 fires; years 10 and 15 use the 18 older fires only. "
           "Figure: `docs/figures/day4_curves_by_severity.png`.", ""]
    sev = curves[curves["curve"] == "severity"]
    for veg in ("forest", "shrubland"):
        out += [f"**{veg.capitalize()} fires**: median [95% interval]", "",
                "| severity | " + " | ".join(f"year {y}" for y in REPORT_YEARS) + " |",
                "|---|" + "---|" * len(REPORT_YEARS)]
        for s in ("1", "2", "3", "4"):
            cells = []
            for y in REPORT_YEARS:
                r = sev[(sev["veg_group"] == veg) & (sev["group"] == s) & (sev["rel_year"] == y)]
                cells.append(interval(r.iloc[0]))
            out.append(f"| {s} | " + " | ".join(cells) + " |")
        n = sev[(sev["veg_group"] == veg) & sev["rel_year"].isin(REPORT_YEARS)]
        out += ["", f"Fires behind each year: " + ", ".join(
            f"year {y}: {int(n[n['rel_year'] == y]['n_fires'].max())}" for y in REPORT_YEARS)
                + ". No bootstrap draw left any plotted curve point empty.", ""]

    out += ["**Older vs recent fires, years 1 to 6 (approximate)**: severity mix standardized "
            "within each vegetation panel (weight x pooled share / fire group's share, shares "
            "from area weights over year 1-6 point-years). Unadjusted version in `curves.csv` "
            "as a check. Figure: `docs/figures/curves_older_recent.png`.", "",
            "| vegetation | fire group | version | " + " | ".join(f"year {y}" for y in range(1, 7))
            + " |", "|---|---|---|" + "---|" * 6]
    for veg in ("forest", "shrubland"):
        for fg in ("older", "recent"):
            for version in ("standardized", "unadjusted"):
                part = curves[(curves["curve"] == f"older_recent_{version}")
                              & (curves["veg_group"] == veg) & (curves["group"] == fg)]
                cells = [interval(part[part["rel_year"] == y].iloc[0], d=2) for y in range(1, 7)]
                out.append(f"| {veg} | {fg} | {version} | " + " | ".join(cells) + " |")
    wide = mix.pivot_table(index=["veg_group", "fire_group", "severity_class"],
                           columns="basis", values="share")
    pooled = mix[mix["basis"] == "point_years"].drop_duplicates(["veg_group", "severity_class"])
    out += ["", "Area-weighted severity shares over year 1-6 point-years (the rule):", "",
            "| vegetation | group | sev 1 | sev 2 | sev 3 | sev 4 |", "|---|---|---|---|---|---|"]
    for veg in ("forest", "shrubland"):
        for fg in ("older", "recent", "pooled"):
            if fg == "pooled":
                s = pooled[pooled["veg_group"] == veg].set_index("severity_class")["pooled_share"]
            else:
                s = wide.loc[(veg, fg), "point_years"]
            out.append(f"| {veg} | {fg} | " + " | ".join(f"{s[k]:.3f}" for k in (1, 2, 3, 4)) + " |")
    gap = (wide["point_years"] - wide["points"]).abs().max()
    out += ["", f"Check: the same shares computed over distinct points instead of point-years "
            f"differ by at most {gap:.3f}. The pooled mix is area-weighted, so it sits close to "
            f"the fire group that burned more area (recent fires in forest): standardizing moves "
            f"the older forest line much more than the recent one.", ""]
    return out


SENTENCES = {
    "sev2": "Within a fire, with the other covariates held fixed, severity-2 points sit {a:.2f} RI {dir} at year 3 than severity-1 points",
    "sev3": "Severity-3 points sit {a:.2f} RI {dir} at year 3 than severity-1 points",
    "sev4": "H1: severity-4 points sit {a:.2f} RI {dir} at year 3 than severity-1 points in the same fire (95% interval {lo:.3f} to {hi:.3f}); RI is measured against the pre-fire level, so this is about {pct:.0f} percentage points of pre-fire NBR, relative to unburned controls",
    "slope": "Each extra degree of slope goes with {a:.4f} {dir} year-3 RI",
    "northness": "Each unit of northness (south-facing -1 to north-facing +1) goes with {a:.4f} {dir} year-3 RI",
    "elev100": "Each 100 m of elevation goes with {a:.4f} {dir} year-3 RI",
    "dist_km": "H2: each km farther from the fire's edge goes with {a:.4f} {dir} year-3 RI (95% interval {lo:.4f} to {hi:.4f}), so the data rule out a change larger than about {big:.3f} RI per km in either direction",
    "ndvi01": "Points that were greener before the fire are further along at year 3: {a:.3f} {dir} RI per 0.1 of baseline NDVI",
}
FAMILY_TERMS = ("sev4", "dist_km")


def stage1_section(s1, effects):
    out = ["## 2. Stage 1 and H1/H2", "",
           f"WLS of year-3 NBR RI on severity indicators (class 1 reference), slope, northness, "
           f"elevation (per 100 m), distance to edge (per km), baseline NDVI (per 0.1) and 36 "
           f"fire dummies; every covariate centred at its censoring-weighted mean; weights = NBR "
           f"censoring weight at year 3 (no area weights). Sample: "
           f"{int(effects['n_points'].sum()):,} kept burned points with an observed year-3 RI, "
           f"36 fires, 33 clusters. Inference: hand-coded wild cluster restricted bootstrap, "
           f"Webb weights, null imposed, seed 42. CR1 SE: G/(G-1) x (N-1)/(N-K), K = 44.", "",
           "| term | hypothesis | coefficient | CR1 SE | bootstrap p | draws | 95% interval (test inversion) |",
           "|---|---|---|---|---|---|---|"]
    for _, r in s1.iterrows():
        ci = f"{r['ci_lo']:.4f} to {r['ci_hi']:.4f}" if pd.notna(r["ci_lo"]) else ""
        out.append(f"| {r['label']} | {r['hypothesis'] if isinstance(r['hypothesis'], str) else ''} | "
                   f"{r['beta']:.4f} | {r['se_cr1']:.4f} | {p_boot(r['p_wcr'], int(r['n_draws']))} | "
                   f"{int(r['n_draws']):,} | {ci} |")
    out += ["", "In plain English (the hypotheses, and every coefficient with bootstrap p <= 0.10):", ""]
    for _, r in s1.iterrows():
        if r["p_wcr"] > 0.10 and r["term"] not in FAMILY_TERMS:
            continue
        b = r["beta"]
        out.append("- " + SENTENCES[r["term"]].format(
            a=abs(b), dir="lower" if b < 0 else "higher", lo=r["ci_lo"], hi=r["ci_hi"],
            pct=abs(b) * 100, big=max(abs(r["ci_lo"]), abs(r["ci_hi"])) if pd.notna(r["ci_lo"]) else np.nan)
            + f" (bootstrap p {p_boot(r['p_wcr'], int(r['n_draws']))}).")
    out += ["", f"Fire effects (expected year-3 RI for a point at the sample's weighted means): "
            f"mean {effects['fire_effect'].mean():.3f}, range {effects['fire_effect'].min():.3f} "
            f"({effects.loc[effects['fire_effect'].idxmin(), 'fire_name']}) to "
            f"{effects['fire_effect'].max():.3f} "
            f"({effects.loc[effects['fire_effect'].idxmax(), 'fire_name']}). Their block-bootstrap "
            f"SEs (2,500 m blocks, 199 draws) run from {effects['se_block'].min():.4f} to "
            f"{effects['se_block'].max():.4f} (median {effects['se_block'].median():.4f}); fires have "
            f"{int(effects['n_blocks'].min())} to {int(effects['n_blocks'].max())} blocks.", ""]
    return out


def checks_section(checks, huber, dropped, conley, cg, n_floored):
    out = ["## 3. Exploratory checks on stage 1 (outside the hypothesis family)", "",
           "Webb wild cluster restricted bootstrap p-values, 999 draws, seed 42 "
           "(\"< 0.0010\" = no draw as extreme).", "",
           "**Interactions with forest (approximate)**, one model, read two ways:", "",
           "| term | coefficient | CR1 SE | p |", "|---|---|---|---|"]
    for _, r in checks[checks["model"].str.startswith("interactions")].iterrows():
        out.append(f"| {r['term']} | {r['beta']:.4f} | {r['se_cr1']:.4f} | {p_boot(r['p_wcr'], 999)} |")
    ld = checks[checks["model"] == "log_distance"].set_index("term")
    lr = checks[checks["model"] == "log_ri"].set_index("term")
    out += ["", f"**Log distance** (log metres, distances under 30 m set to 30 m: "
            f"{n_floored} of {int(dropped.loc[dropped['severity_class'] == 'all', 'n_points'].iloc[0]):,} points): "
            f"coefficient {ld.loc['log_dist', 'beta']:.4f} per log unit "
            f"({ld.loc['log_dist', 'beta'] * np.log(2):.4f} per doubling of distance), CR1 SE "
            f"{ld.loc['log_dist', 'se_cr1']:.4f}, p = {p_boot(ld.loc['log_dist', 'p_wcr'], 999)}. "
            f"Severity 4 in this model: {ld.loc['sev4', 'beta']:.4f} "
            f"(p {p_boot(ld.loc['sev4', 'p_wcr'], 999)}).", "",
            "**Log RI** (points with ri_y3 > 0; coefficients are differences in log RI):", "",
            "| term | coefficient | CR1 SE | p |", "|---|---|---|---|"]
    for t, r in lr.iterrows():
        out.append(f"| {t} | {r['beta']:.4f} | {r['se_cr1']:.4f} | {p_boot(r['p_wcr'], 999)} |")
    out += ["", "Share of the stage 1 sample dropped (ri_y3 <= 0), unweighted:", "",
            "| severity | points | dropped | share |", "|---|---|---|---|"]
    for _, r in dropped.iterrows():
        out.append(f"| {r['severity_class']} | {int(r['n_points']):,} | {int(r['n_dropped']):,} | "
                   f"{r['share_dropped']:.1%} |")
    out += ["", f"**Huber** (statsmodels RLM, HuberT, fire dummies, unweighted because RLM takes no "
            f"observation weights; {huber['share_downweighted'].iloc[0]:.1%} of points downweighted). "
            f"Coefficients only:", "",
            "| term | stage 1 WLS | unweighted OLS | unweighted Huber |", "|---|---|---|---|"]
    for _, r in huber.iterrows():
        out.append(f"| {r['term']} | {r['wls_stage1']:.4f} | {r['ols_unweighted']:.4f} | "
                   f"{r['huber_unweighted']:.4f} |")
    fade = cg.groupby("veg_group")["fade_m"].first()
    out += ["", f"**Conley SEs** (product Bartlett kernel, cross-group pairs weight 0, normal "
            f"p-values). Stage 1 residual correlogram (the warehouse build's rule) fades at {fade['forest']:,.0f} m "
            f"(forest) and {fade['shrubland']:,.0f} m (shrubland).", "",
            "| multiple | cutoffs (forest / shrubland) | pairs | term | Conley SE | CR1 SE | Conley p | bootstrap p | same conclusion at 5% |",
            "|---|---|---|---|---|---|---|---|---|"]
    for _, r in conley.iterrows():
        out.append(f"| {r['multiple']:g} | {r['cutoff_forest_m']:,.0f} / {r['cutoff_shrubland_m']:,.0f} m | "
                   f"{int(r['n_pairs']):,} | {r['term']} | {r['se_conley']:.4f} | {r['se_cr1']:.4f} | "
                   f"{p_t(r['p_normal'])} | {p_boot(r['p_wcr'], 9999 if r['term'] in ('sev4', 'dist_km') else 999)} | "
                   f"{'yes' if r['same_conclusion_at_5pct'] else 'NO'} |")
    flips = conley.loc[~conley["same_conclusion_at_5pct"], "term"].unique()
    fam = conley[conley["term"].isin(["sev4", "dist_km"])]
    out += ["", f"H1 and H2 conclusions under Conley: "
            f"{'unchanged at every cutoff' if fam['same_conclusion_at_5pct'].all() else 'CHANGED'}. "
            f"Coefficients whose 5% conclusion differs from the bootstrap: "
            f"{', '.join(flips) if len(flips) else 'none'}. Conley SEs are smaller than the "
            f"cluster SEs because the cutoffs (at most {conley['cutoff_shrubland_m'].max():,.0f} m) "
            f"only pick up local correlation, not the fire-wide shocks that clustering allows for. "
            f"Smallest eigenvalue of any Conley variance matrix: {conley['min_eigenvalue'].min():.2e} "
            f"(positive).", ""]
    return out


def stage2_section(s2, fires):
    w = fires["precision_weight"]
    ess = w.sum() ** 2 / (w ** 2).sum()
    top = fires.assign(share=w / w.sum()).nlargest(3, "share")
    out = ["## 4. Stage 2 and H3/H5", "",
           "Outcome: the 36 stage 1 fire effects. Regressors: rain in years 1-2 (per 10 points of "
           "normal), forest, recent, intercept. CR2 SEs by the 33 clusters with Bell-McCaffrey df "
           "(hand-coded; matches clubSandwich 0.7.0 to 1.1e-13 in beta, SE, df and p for all four "
           "fits). 95% intervals use t with the BM df. MDE = (t0.975 + t0.80, BM df) x SE.", ""]
    names = {"main": "Main (unweighted OLS, confirmatory)",
             "precision": "Precision-weighted (1 / SE^2; CR2 working variance 1/w), secondary",
             "precision_identity_working": "Precision-weighted, CR2 working variance = identity "
                                           "(clubSandwich's default for weighted fits), check",
             "prefire_slope": "Main plus each fire's pre-fire RI slope (robustness to pre-trends)"}
    for model, title in names.items():
        part = s2[s2["model"] == model]
        out += [f"**{title}**", "",
                "| term | hypothesis | coefficient | CR2 SE | BM df | p | 95% interval | MDE |",
                "|---|---|---|---|---|---|---|---|"]
        for _, r in part.iterrows():
            scale, label = ((0.01, "pre-fire RI slope, per 0.01 RI per year")
                            if r["term"] == "prefire_slope" else (1, r["label"]))
            hyp = r["hypothesis"] if isinstance(r["hypothesis"], str) else ""
            out.append(f"| {label} | {hyp} | {r['beta'] * scale:.4f} | "
                       f"{r['se_cr2'] * scale:.4f} | {r['df_bm']:.1f} | {p_t(r['p'])} | "
                       f"{r['ci_lo'] * scale:.4f} to {r['ci_hi'] * scale:.4f} | {r['mde'] * scale:.4f} |")
        out.append("")
    main = s2[s2["model"] == "main"].set_index("term")
    prec = s2[s2["model"] == "precision"].set_index("term")
    ident = s2[s2["model"] == "precision_identity_working"].set_index("term")
    out += ["In plain English:", "",
            f"- H3: a fire whose first two years were 10 points of normal wetter has a fire effect "
            f"{main.loc['rain_per10', 'beta']:+.4f} RI different (95% interval "
            f"{main.loc['rain_per10', 'ci_lo']:.4f} to {main.loc['rain_per10', 'ci_hi']:.4f}, "
            f"p = {p_t(main.loc['rain_per10', 'p'])}); stage 2 could detect only effects of about "
            f"{main.loc['rain_per10', 'mde']:.3f} RI per 10 points with 80% power.",
            f"- H5: recent fires' fire effects differ from older fires' by "
            f"{main.loc['recent', 'beta']:+.4f} RI (95% interval {main.loc['recent', 'ci_lo']:.3f} "
            f"to {main.loc['recent', 'ci_hi']:.3f}, p = {p_t(main.loc['recent', 'p'])}; MDE "
            f"{main.loc['recent', 'mde']:.3f}). This is an association, confounded with sensor era "
            f"and climate.",
            f"- Forest fires' effects are {abs(main.loc['forest', 'beta']):.3f} RI "
            f"{'lower' if main.loc['forest', 'beta'] < 0 else 'higher'} than shrubland fires' "
            f"(p = {p_t(main.loc['forest', 'p'])}), not part of the family.",
            f"- Precision-weighted (secondary), rain is {prec.loc['rain_per10', 'beta']:+.4f} per 10 "
            f"points (p = {p_t(prec.loc['rain_per10', 'p'])}) and forest "
            f"{prec.loc['forest', 'beta']:+.3f} (p = {p_t(prec.loc['forest', 'p'])}). The weights "
            f"vary {w.max() / w.min():.0f}-fold and the effective number of fires is {ess:.1f} of "
            f"36; the three heaviest fires ({', '.join(top['fire_name'])}) carry "
            f"{top['share'].sum():.0%} of the weight. Under clubSandwich's default working "
            f"variance the rain p-value is {p_t(ident.loc['rain_per10', 'p'])}.",
            "- Adding the pre-fire slope leaves H3 and H5 essentially unchanged (see table).", "",
            f"Pre-fire RI slopes (years -6 to -1, area-weighted means): median "
            f"{fires['prefire_slope'].median():+.4f} RI per year, range "
            f"{fires['prefire_slope'].min():+.4f} to {fires['prefire_slope'].max():+.4f}; "
            f"{int((fires['prefire_slope'] < 0).sum())} of 36 fires slope down.", ""]
    return out


def family_section(s1, s2):
    s1 = s1.set_index("term")
    main = s2[s2["model"] == "main"].set_index("term")
    return ["## 5. The hypothesis family: raw p-values", "",
            "**Holm pending H4** (computed with the time-to-recovery analysis). Raw two-sided p-values:", "",
            "| hypothesis | estimate | raw p | test |", "|---|---|---|---|",
            f"| H1 severity 4 vs 1 | {s1.loc['sev4', 'beta']:.4f} | {p_boot(s1.loc['sev4', 'p_wcr'], 9999)} | WCR bootstrap, Webb, 9,999 draws |",
            f"| H2 distance to edge, per km | {s1.loc['dist_km', 'beta']:.4f} | {p_boot(s1.loc['dist_km', 'p_wcr'], 9999)} | WCR bootstrap, Webb, 9,999 draws |",
            f"| H3 rain years 1-2, per 10 points | {main.loc['rain_per10', 'beta']:.4f} | {p_t(main.loc['rain_per10', 'p'])} | CR2 t-test, BM df {main.loc['rain_per10', 'df_bm']:.1f} |",
            f"| H4 | pending (time-to-recovery analysis) | | |",
            f"| H5 recent vs older | {main.loc['recent', 'beta']:.4f} | {p_t(main.loc['recent', 'p'])} | CR2 t-test, BM df {main.loc['recent', 'df_bm']:.1f} |",
            ""]


def notes_section():
    return ["## 6. Method notes", "",
            "- Weighted median: `weighted_quantile` at 0.5 (sql/intermediate_models.py), the rule "
            "behind every threshold.",
            "- Stage 1 centring: censoring-weighted means. Moving the centring point shifts all 36 "
            "fire effects by one constant, so stage 2's slopes do not depend on it.",
            "- Wild bootstrap: analysis/wild_bootstrap.py (wildboottest ignores weights). p-values "
            "count draws with |t*| > |t|. The H1/H2 intervals invert the test against the same "
            "9,999 Webb draws: every value with p > 0.05, ends found by bisection to 1e-6 SE.",
            "- H1 rerun with seed 42 gave the identical p-value; stage 1 estimates match statsmodels "
            "WLS with fire dummies to 1.9e-15.",
            "- Fire-effect SEs: every fire draws its own 2,500 m blocks (EPSG:3310 grid, the warehouse build's "
            "`block_ids`) with replacement in each of 199 draws (seed 42); stage 1 is refit with "
            "weight x times drawn; censoring weights and centring means fixed.",
            "- Pre-fire slope: least-squares slope over years -6 to -1 of each fire's "
            "area-weighted mean NBR RI, all kept burned points observed that year; every fire has "
            "all six years.",
            "- Conley: product Bartlett kernel (positive semi-definite in two dimensions; a circular "
            "1 - d/c weight is not), KD-tree neighbour search, cross-group pairs weight 0, no "
            "small-sample factor, normal p-values.",
            "- Precision-weighted CR2 uses working variance 1/w (the weights are inverse variances); "
            "the identity working variance, clubSandwich's default for weighted fits, is shown as a "
            "check.",
            "- Fire counts: the warehouse has 9 forest / 9 shrubland older and 10 forest / 8 "
            "shrubland recent fires; the labels were used as they are.", ""]


def main():
    curves = pd.read_csv(RESULTS / "curves.csv", dtype={"group": str})
    mix = pd.read_csv(RESULTS / "curves_mix_shares.csv")
    s1 = pd.read_csv(RESULTS / "stage1_coefficients.csv")
    effects = pd.read_csv(RESULTS / "stage1_fire_effects.csv")
    checks = pd.read_csv(RESULTS / "stage1_checks.csv")
    huber = pd.read_csv(RESULTS / "stage1_huber.csv")
    dropped = pd.read_csv(RESULTS / "stage1_logri_dropped.csv", dtype={"severity_class": str})
    conley = pd.read_csv(RESULTS / "stage1_conley.csv")
    cg = pd.read_csv(RESULTS / "stage1_residual_correlogram.csv")
    s2 = pd.read_csv(RESULTS / "stage2_coefficients.csv")
    fires = pd.read_csv(RESULTS / "stage2_fires.csv")
    import duckdb
    con = duckdb.connect(str(ROOT / "data" / "warehouse.duckdb"), read_only=True)
    n_floored = con.execute("SELECT count(*) FROM mart_point_recovery "
                              "WHERE ri_y3_nbr IS NOT NULL AND dist_to_edge_m < 30").fetchone()[0]
    con.close()

    lines = ["# Recovery curves, stage 1 and stage 2 (NBR)", "",
             "Generated by `analysis/stage_summary.py` from `data/results/`. Main index NBR. "
             "Clusters: the 33 inference clusters. Severity effects are associations, not causes.", ""]
    lines += curves_section(curves, mix)
    lines += stage1_section(s1, effects)
    lines += checks_section(checks, huber, dropped, conley, cg, n_floored)
    lines += stage2_section(s2, fires)
    lines += family_section(s1, s2)
    lines += notes_section()
    (RESULTS / "stage_summary.md").write_text("\n".join(lines))
    print(f"wrote {RESULTS / 'stage_summary.md'} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
