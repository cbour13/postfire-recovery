"""analysis/without_seven.py: one robustness row without the seven recent
fires that fail the older fires' written screens (ALAMO, THOMAS, APPLE,
RANCH, LAKE, CARR, COUNTY; docs/without_seven_spec.md, committed first).
Written before the code.

Hand-worked:
  Membership. Fire X: recent, last post-fire year 9, not in H4's sample, no
    point marked older: passes. Y is older: fails. Z is recent but has a
    year 15: fails. W is recent with last year 6 but appears in H4's
    sample: fails. V is recent and its points are marked older in the
    model's inputs: fails.
  Fold means. Fold (0, 0) holds fires A (model 0.4, severity 0.3), B (0.6,
    0.5) and C (0.5, 0.2); fold (0, 1) holds D (0.3, 0.3) and E (0.7, 0.4).
    With every fire: fold (0, 0) model (0.4 + 0.6 + 0.5) / 3 = 0.5,
    severity (0.3 + 0.5 + 0.2) / 3 = 1/3; fold (0, 1) 0.5 and 0.35.
    Without B and E: fold (0, 0) model 0.45, severity 0.25; fold (0, 1) 0.3
    and 0.3. Leads: 0.2 and 0.0.
    Only recent shrubland (A, D and E): fold (0, 0) holds A alone, 0.4 and
    0.3; fold (0, 1) holds D and E, 0.5 and 0.35. Without E: fold (0, 1)
    holds D alone. Without A and also D and E, no recent shrubland fire is
    left in either fold: both NaN.
  The corrected resampled t-test (Nadeau and Bengio 2003). Leads 0.1, 0.2,
    0.3 in three folds and a fourth fold undefined. J = 3, mean 0.2, SD
    0.1. With ratio 0.2: SE = sqrt(1/3 + 0.2) x 0.1 = sqrt(0.53333) x 0.1
    = 0.0730297, t = 0.2 / 0.0730297 = 2.738613, df 2. With 2 df the
    t-distribution's upper tail is (1 - t / sqrt(t^2 + 2)) / 2: t^2 = 7.5,
    sqrt(9.5) = 3.0822070, t / 3.0822070 = 0.8885233, so p = 2 x 0.0557384
    = 0.1114767. t(0.975, 2) = 4.3026527, half-width 4.3026527 x
    0.0730297 = 0.3142213: interval -0.1142213 to 0.5142213.
  Each fire's own lead. Fire A's scores over two repeats: model 0.4 and
    0.6, severity 0.3 and 0.3: lead (0.4 + 0.6) / 2 - 0.3 = 0.2.
  The difference is without minus with: 0.30 without, 0.36 with: -0.06.
  The rain model's fit. x = 0, 1, 2, 3 (twice each over 12 clusters, see
    the test), y with slope 1.96 by least squares: Sxy = 9.8, Sxx = 5.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import without_seven as ws  # noqa: E402
import rain_model as rm  # noqa: E402


def test_the_seven_names():
    assert ws.SEVEN == ("ALAMO", "THOMAS", "APPLE", "RANCH", "LAKE", "CARR", "COUNTY")
    assert ws.N_DRAWS == 999 and ws.SEED == 42
    assert ws.MODELS == (("logistic", "A"), ("logistic_x", "A"), ("hgb_mono", "A"))


# ------------------------------------------------------------- membership

def test_membership_by_hand():
    fires = pd.DataFrame({"event_id": ["x", "y", "z", "w", "v"], "fire_name": ["X", "Y", "Z", "W", "V"],
                          "fire_group": ["recent", "older", "recent", "recent", "recent"]})
    last = {"x": 9, "y": 20, "z": 15, "w": 6, "v": 8}
    table = ws.membership(fires, last, h4_fires={"w", "q"}, model_older_fires={"v"}, names=("X", "Y", "Z", "W", "V"))
    assert list(table["fire_name"]) == ["X", "Y", "Z", "W", "V"]
    assert list(table["ok"]) == [True, False, False, False, False]
    assert list(table["in_h4_sample"]) == [False, False, False, True, False]
    assert list(table["older_in_model_inputs"]) == [False, False, False, False, True]
    with pytest.raises(SystemExit):
        ws.check_membership(table)
    ws.check_membership(table.iloc[:1])


# ------------------------------------------------------------- the model

def _scores():
    rows = []
    for fold, fire, veg, grp, m, s in [(0, "A", "shrubland", "recent", 0.4, 0.3), (0, "B", "forest", "older", 0.6, 0.5),
                                        (0, "C", "forest", "recent", 0.5, 0.2), (1, "D", "shrubland", "recent", 0.3, 0.3),
                                        (1, "E", "shrubland", "recent", 0.7, 0.4)]:
        for model, st, v in (("logistic", "A", m), ("severity", "-", s)):
            rows.append({"repeat": 0, "fold": fold, "model": model, "set": st, "event_id": fire, "fire_name": fire,
                         "veg_group": veg, "fire_group": grp, "score": v})
    return pd.DataFrame(rows)


def test_fold_means_by_hand():
    B = _scores()
    W = ws.fold_means(B)
    assert W[("logistic", "A")].tolist() == pytest.approx([0.5, 0.5])
    assert W[("severity", "-")].tolist() == pytest.approx([1 / 3, 0.35])
    W = ws.fold_means(B, drop=("B", "E"))
    assert W[("logistic", "A")].tolist() == pytest.approx([0.45, 0.3])
    assert W[("severity", "-")].tolist() == pytest.approx([0.25, 0.3])
    lead = W[("logistic", "A")] - W[("severity", "-")]
    assert lead.tolist() == pytest.approx([0.2, 0.0])


def test_fold_means_in_recent_shrubland_keep_every_fold():
    B = _scores()
    W = ws.fold_means(B, group=("shrubland", "recent"))
    assert W[("logistic", "A")].tolist() == pytest.approx([0.4, 0.5])
    assert W[("severity", "-")].tolist() == pytest.approx([0.3, 0.35])
    W = ws.fold_means(B, drop=("E",), group=("shrubland", "recent"))
    assert W[("logistic", "A")].tolist() == pytest.approx([0.4, 0.3])
    W = ws.fold_means(B, drop=("A", "D", "E"), group=("shrubland", "recent"))
    assert list(W.index) == [(0, 0), (0, 1)]
    assert W[("logistic", "A")].isna().all()


def test_corrected_ttest_by_hand_leaves_undefined_folds_out():
    idx = pd.MultiIndex.from_tuples([(0, 0), (0, 1), (0, 2), (0, 3)], names=["repeat", "fold"])
    sev = pd.Series([0.3, 0.3, 0.3, np.nan], index=idx)
    W = pd.DataFrame({("severity", "-"): sev, ("logistic", "A"): sev + [0.1, 0.2, 0.3, np.nan]})
    W.columns = pd.MultiIndex.from_tuples(W.columns, names=["model", "set"])
    row = ws.versus_severity(W, (("logistic", "A"),), ratio=0.2).iloc[0]
    assert row["folds"] == 3
    assert row["lead"] == pytest.approx(0.2)
    assert row["se"] == pytest.approx(0.0730297, abs=1e-7)
    assert row["t"] == pytest.approx(2.738613, abs=1e-6)
    assert row["df"] == 2
    assert row["p"] == pytest.approx(0.1114767, abs=1e-6)
    assert row["ci_lo"] == pytest.approx(-0.1142213, abs=1e-6)
    assert row["ci_hi"] == pytest.approx(0.5142213, abs=1e-6)


def test_each_fires_own_lead_by_hand():
    B = pd.DataFrame({"repeat": [0, 1, 0, 1], "fold": [2, 4, 2, 4], "model": ["logistic", "logistic", "severity", "severity"],
                      "set": ["A", "A", "-", "-"], "event_id": "A", "fire_name": "A", "veg_group": "shrubland",
                      "fire_group": "recent", "score": [0.4, 0.6, 0.3, 0.3]})
    t = ws.fire_leads(B, (("logistic", "A"),), group=("shrubland", "recent"))
    assert t.loc[0, "fire_name"] == "A"
    assert t.loc[0, "severity"] == pytest.approx(0.3)
    assert t.loc[0, "logistic_lead"] == pytest.approx(0.2)
    assert t.loc[0, "repeats"] == 2
    assert not t.loc[0, "one_of_the_seven"]


# --------------------------------------------------------- the rain model

def _rain_toy():
    rng = np.random.default_rng(7)
    rows = []
    for c in range(12):
        for x in (0.0, 1.0, 2.0, 3.0):
            rows.append({"cluster_id": f"c{c}", "event_id": f"f{c}", "point_id": f"p{c}_{x}", "x": x,
                         "d_ri": 1.0 + 1.96 * x + rng.normal(0, 0.5), "w": 1.0 + (c % 3)})
    return pd.DataFrame(rows)


def test_rain_terms_fit_and_forward_the_draws():
    f = _rain_toy()
    X = pd.DataFrame({"intercept": 1.0, "x": f["x"]})
    rows = ws.rain_terms(f, X, ["x"], n_draws=99)
    r = rows[0]
    beta = rm.wls(f["d_ri"].to_numpy(), X.to_numpy(), f["w"].to_numpy())
    assert r["estimate"] == pytest.approx(beta[1], abs=1e-12)
    want = rm.wcr_test_and_interval(f["d_ri"].to_numpy(), X.to_numpy(), f["cluster_id"].to_numpy(), 1, f["w"].to_numpy(),
                                    n_draws=99, seed=42)
    assert (r["p_wcr"], r["ci_lo"], r["ci_hi"]) == (want["p"], want["ci_lo"], want["ci_hi"])
    assert r["n_draws"] == 99 and r["clusters"] == 12 and r["point_years"] == 48


def test_rain_slope_by_hand_on_exact_data():
    f = pd.DataFrame({"cluster_id": ["a", "a", "b", "b"], "event_id": "f", "point_id": list("pqrs"),
                      "x": [0.0, 1.0, 2.0, 3.0], "d_ri": [1.0, 3.2, 4.8, 7.0], "w": 1.0})
    X = pd.DataFrame({"intercept": 1.0, "x": f["x"]})
    beta = rm.wls(f["d_ri"].to_numpy(), X.to_numpy(), f["w"].to_numpy())
    assert beta[1] == pytest.approx(9.8 / 5)


# ------------------------------------------------------------- the table

def test_difference_is_without_minus_with():
    row = ws.table_row("model, overall", "logistic", with_={"value": 0.36, "lo": 0.1, "hi": 0.5, "p": 0.01, "fires": 36,
                                                            "clusters": 33},
                       without={"value": 0.30, "lo": 0.05, "hi": 0.45, "p": 0.04, "fires": 29, "clusters": 28})
    assert row["difference"] == pytest.approx(-0.06)
    assert row["with_fires"] == 36 and row["without_clusters"] == 28


def test_check_close_stops_on_a_gap():
    ws.check_close(1.0, 1.0 + 1e-13, 1e-12, "same")
    with pytest.raises(SystemExit):
        ws.check_close(1.0, 1.0 + 1e-6, 1e-12, "different")
    with pytest.raises(SystemExit):
        ws.check_close(1.0, np.nan, 1e-12, "missing")


# -------------------------------------------------------- the real fires

WAREHOUSE = ROOT / "data" / "warehouse.duckdb"


@pytest.mark.skipif(not WAREHOUSE.exists(), reason="needs the main warehouse")
def test_the_seven_leave_29_fires_in_28_clusters():
    import duckdb
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    f = con.execute("SELECT fire_name, cluster_id, veg_group, fire_group FROM mart_fire_summary").df()
    con.close()
    assert set(ws.SEVEN) <= set(f["fire_name"])
    rest = f[~f["fire_name"].isin(ws.SEVEN)]
    assert len(rest) == 29 and rest["cluster_id"].nunique() == 28
    assert sorted(rest.loc[(rest["veg_group"] == "shrubland") & (rest["fire_group"] == "recent"), "fire_name"]) == ["BOBCAT", "HOLY"]
    assert (f.loc[f["fire_name"].isin(ws.SEVEN), "fire_group"] == "recent").all()
