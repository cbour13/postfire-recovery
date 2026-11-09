"""Step 4 of Part 4C: Holm's adjustment across H1 to H5 (docs/hypotheses.md).

Confirmatory raw p-values: H1 and H2 from stage 1 (wild cluster restricted
bootstrap, 9,999 draws; analysis/stage1.py), H3 and H5 from the unweighted
stage 2 (CR2 t-tests with Bell-McCaffrey df; analysis/stage2.py), H4 from
analysis/h4.py (main result, upper bound).
  p_adj(k) = max over j <= k of min(1, (5 - j + 1) p(j)), p sorted ascending.
A bootstrap p-value with no draw as extreme (H1: 0 of 9,999) enters the
adjustment at its upper bound 1/9,999 and is shown as "< 0.0001" (decided
after the 4C questions, Q9).
Verdict: rejected at 5% family-wise when p_adj <= 0.05.

Writes data/results/hypotheses_results.csv.
Usage: .venv/bin/python analysis/holm.py (after analysis/h4.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results"
ALPHA = 0.05


def holm(p):
    """Holm-adjusted p-values, in the original order."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    m = len(p)
    scaled = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adj = np.empty(m)
    adj[order] = np.maximum.accumulate(scaled)
    return adj


def bootstrap_p(p, n_draws):
    """A bootstrap p of 0 enters at its upper bound 1 / n_draws."""
    return (max(p, 1.0 / n_draws), p == 0)


def family_table():
    s1 = pd.read_csv(RESULTS / "stage1_coefficients.csv").set_index("term")
    s2 = pd.read_csv(RESULTS / "stage2_coefficients.csv")
    s2 = s2[s2["model"] == "main"].set_index("term")
    h4 = pd.read_csv(RESULTS / "h4_results.csv")
    h4 = h4[(h4["version"] == "main") & (h4["bound"] == "upper")].iloc[0]
    rows = []
    for hyp, term, label in (("H1", "sev4", "year-3 RI, severity 4 minus 1 (stage 1)"),
                             ("H2", "dist_km", "year-3 RI per km from the fire's edge (stage 1)")):
        r = s1.loc[term]
        p, bound = bootstrap_p(r["p_wcr"], int(r["n_draws"]))
        rows.append({"hypothesis": hyp, "estimate_of": label, "estimate": r["beta"],
                     "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "p_raw": p, "p_is_bound": bound,
                     "test": f"WCR bootstrap, Webb, {int(r['n_draws']):,} draws, 33 clusters"})
    for hyp, term, label in (("H3", "rain_per10", "fire effect per 10 points of rain, years 1-2 "
                              "(stage 2)"),
                             ("H5", "recent", "fire effect, recent minus older (stage 2)")):
        r = s2.loc[term]
        rows.append({"hypothesis": hyp, "estimate_of": label, "estimate": r["beta"],
                     "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "p_raw": r["p"], "p_is_bound": False,
                     "test": f"CR2 t-test, Bell-McCaffrey df {r['df_bm']:.1f}, 33 clusters"})
    p, bound = bootstrap_p(h4["p"], int(h4["n_draws"]))
    rows.insert(3, {"hypothesis": "H4", "estimate_of": "share recovered by year 15, forest minus "
                    "shrubland (severity 3-4, older fires)", "estimate": h4["estimate"],
                    "ci_lo": h4["ci_lo"], "ci_hi": h4["ci_hi"], "p_raw": p, "p_is_bound": bound,
                    "test": f"WCR bootstrap, Webb, {int(h4['n_draws']):,} draws, 18 clusters"})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p_raw"])
    table["verdict"] = np.where(table["p_holm"] <= ALPHA, "reject the null", "do not reject")
    return table


def main():
    table = family_table()
    table.to_csv(RESULTS / "hypotheses_results.csv", index=False)
    print(table.drop(columns=["test"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
