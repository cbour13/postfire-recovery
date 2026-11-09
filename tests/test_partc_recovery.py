"""The 2-summer recovery rule (decided Nov 8), run as the real SQL in
sql/rules/recovery.sql on small made-up tables.

Observed summers are valid and natural; gaps (and summers after the natural
record ends) are skipped, never filled. Each summer is judged against the
threshold of its own years-since-fire bin. The recovery year is the first
observed summer at or above its threshold whose next observed summer is also
at or above its own. If the observed summer before it is not the year before
(a gap lies between), recovery is interval-censored: lower = that summer + 1
(year 1 when no observed summer comes before it; decided Nov 8). A point that
hasn't recovered is right-censored at the last summer where recovery is ruled
out; the reason is whatever ended is_natural, else end_of_data (so an event
dated after the last summer gives end_of_data; decided Nov 8). Year-15 status:
every recent-fire point is too_recent (decided Nov 8).
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sql"))
from recovery_models import run_rule, year_bin, year_bins_table  # noqa: E402

# Codes for one summer: B below (RI 0.70), A above (0.90), G gap (fewer than 3
# clear scenes), N not natural (after a reburn or management). G and N carry an
# RI of 0.95, above every threshold, so using them by mistake would show. A
# number is an observed summer with that RI.
BELOW, ABOVE, SKIPPED_RI = 0.70, 0.90, 0.95


def thresholds(event_id, by_bin):
    return [{"event_id": event_id, "idx": "nbr", "bin": b, "tau": t} for b, t in by_bin.items()]


FLAT = {b: 0.80 for b in ("1-5", "6-10", "11-15", "16+")}
THRESHOLDS = pd.DataFrame(thresholds("E", FLAT) + thresholds("O", FLAT)
                          + thresholds("H", {"1-5": 0.84, "6-10": 0.78}))


def summer_rows(point_id, event_id, codes):
    rows = []
    for rel_year, code in enumerate(codes, start=1):
        valid, natural, ri = True, True, None
        if code == "B":
            ri = BELOW
        elif code == "A":
            ri = ABOVE
        elif code == "G":
            valid, ri = False, SKIPPED_RI
        elif code == "N":
            natural, ri = False, SKIPPED_RI
        else:
            ri = float(code)
        rows.append({"point_id": point_id, "event_id": event_id, "idx": "nbr",
                     "rel_year": rel_year, "valid": valid, "is_natural": natural, "ri": ri})
    return rows


def run(cases):
    """cases: {point_id: (event_id, fire_group, natural_end_reason, codes)}.
    Returns the rule's (rec_judged, rec_result) as DataFrames."""
    summers, points = [], []
    for pid, (event_id, group, reason, codes) in cases.items():
        summers += summer_rows(pid, event_id, codes)
        points.append({"point_id": pid, "event_id": event_id, "fire_group": group,
                       "natural_end_reason": reason})
    con = duckdb.connect()
    con.register("rec_summers", pd.DataFrame(summers, columns=[
        "point_id", "event_id", "idx", "rel_year", "valid", "is_natural", "ri"]))
    con.register("rec_points", pd.DataFrame(points))
    con.register("rec_thresholds", THRESHOLDS)
    con.register("rec_bins", year_bins_table())
    run_rule(con, "recovery")
    judged = con.execute("SELECT * FROM rec_judged ORDER BY point_id, rel_year").df()
    result = con.execute("SELECT * FROM rec_result").df().set_index("point_id")
    return judged, result


NOT_RECOVERED = {"recovered": False, "recovery_lower": None, "recovery_upper": None}

# point_id: (event_id, fire_group, natural_end_reason, codes for years 1, 2, ...), expected
CASES = {
    "a": (("E", "recent", "none", "BBAA"),
          {"recovered": True, "recovery_lower": 3, "recovery_upper": 3, "censor_year": None,
           "censor_reason": None, "still_not_recovered": 0}),
    "b_one_good_summer": (("E", "recent", "none", "ABAA"),
                          {"recovered": True, "recovery_lower": 3, "recovery_upper": 3}),
    "c_gap_before": (("E", "recent", "none", "BGAA"),
                     {"recovered": True, "recovery_lower": 2, "recovery_upper": 3}),
    "d_gap_after": (("E", "recent", "none", "BAGA"),
                    {"recovered": True, "recovery_lower": 2, "recovery_upper": 2}),
    "e_last_summer": (("E", "recent", "none", "BBBBBA"),
                      {**NOT_RECOVERED, "censor_year": 5, "censor_reason": "end_of_data",
                       "still_not_recovered": 1}),
    "f_gap_then_last": (("E", "recent", "none", "BBBBGA"),
                        {**NOT_RECOVERED, "censor_year": 4, "censor_reason": "end_of_data"}),
    "g_reburn": (("E", "recent", "reburn", "BBBANN"),
                 {**NOT_RECOVERED, "censor_year": 3, "censor_reason": "reburn",
                  "still_not_recovered": None}),
    "g_management": (("E", "recent", "management", "BBBANN"),
                     {**NOT_RECOVERED, "censor_year": 3, "censor_reason": "management",
                      "still_not_recovered": None}),
    "g_event_after_last_summer": (("E", "recent", "management", "BBBBBA"),
                                  {**NOT_RECOVERED, "censor_year": 5,
                                   "censor_reason": "end_of_data", "still_not_recovered": 1}),
    "h_bin_edge": (("H", "recent", "none", ["0.5", "0.5", "0.5", "0.5", "0.80", "0.80", "0.80"]),
                   {"recovered": True, "recovery_lower": 6, "recovery_upper": 6}),
    "i_first_passage": (("E", "recent", "none", "BBAABB"),
                        {"recovered": True, "recovery_lower": 3, "recovery_upper": 3}),
    "k_all_gaps": (("E", "recent", "none", "GGGGGG"),
                   {**NOT_RECOVERED, "censor_year": 0, "censor_reason": "end_of_data",
                    "still_not_recovered": 1}),
    "k_reburn_at_once": (("E", "recent", "reburn", "NNNNNN"),
                         {**NOT_RECOVERED, "censor_year": 0, "censor_reason": "reburn"}),
    "k_no_rows": (("E", "recent", "none", ""),
                  {**NOT_RECOVERED, "censor_year": 0, "censor_reason": "end_of_data"}),
    "gaps_before_first_observed": (("E", "recent", "none", "GGAA"),
                                   {"recovered": True, "recovery_lower": 1, "recovery_upper": 3}),
    "year_1": (("E", "recent", "none", "AAB"),
               {"recovered": True, "recovery_lower": 1, "recovery_upper": 1}),
    # j) year-15 status
    "j_recovered_by_15": (("O", "older", "none", "B" * 9 + "AA" + "B" * 9),
                          {"recovery_upper": 10, "year15_status": "recovered_by_15"}),
    "j_recovered_in_15": (("O", "older", "none", "B" * 14 + "AA" + "B" * 4),
                          {"recovery_upper": 15, "year15_status": "recovered_by_15"}),
    "j_not_recovered_by_15": (("O", "older", "none", "B" * 20),
                              {**NOT_RECOVERED, "censor_year": 20,
                               "year15_status": "not_recovered_by_15"}),
    "j_recovered_after_15": (("O", "older", "none", "B" * 16 + "AAA"),
                             {"recovery_lower": 17, "year15_status": "not_recovered_by_15"}),
    "j_censored_before_15": (("O", "older", "reburn", "B" * 10 + "N" * 10),
                             {**NOT_RECOVERED, "censor_year": 10, "censor_reason": "reburn",
                              "year15_status": "censored_before_15"}),
    "j_end_of_data_before_15": (("O", "older", "none", "B" * 13 + "GGG"),
                                {**NOT_RECOVERED, "censor_year": 13,
                                 "censor_reason": "end_of_data", "still_not_recovered": 1,
                                 "year15_status": "censored_before_15"}),
    "j_spans_15": (("O", "older", "none", "B" * 13 + "GG" + "AA" + "B"),
                   {"recovery_lower": 14, "recovery_upper": 16, "year15_status": "spans_15"}),
    "j_too_recent": (("E", "recent", "none", "BBAA"),
                     {"recovered": True, "year15_status": "too_recent"}),
}


@pytest.fixture(scope="module")
def ran():
    return run({pid: inputs for pid, (inputs, _) in CASES.items()})


@pytest.mark.parametrize("point_id", list(CASES))
def test_recovery_rule(ran, point_id):
    _, result = ran
    got = result.loc[point_id]
    for column, want in CASES[point_id][1].items():
        if want is None:
            assert pd.isna(got[column]), f"{column}: expected NULL, got {got[column]}"
        else:
            assert got[column] == want, f"{column}: expected {want}, got {got[column]}"


def test_one_result_row_per_point(ran):
    _, result = ran
    assert sorted(result.index) == sorted(CASES)
    assert set(result["idx"]) == {"nbr"}


def test_each_summer_is_judged_against_its_own_bin(ran):
    judged, _ = ran
    h = judged[judged["point_id"] == "h_bin_edge"].set_index("rel_year")
    assert (h.loc[5, "bin"], h.loc[5, "tau"], bool(h.loc[5, "above"])) == ("1-5", 0.84, False)
    assert (h.loc[6, "bin"], h.loc[6, "tau"], bool(h.loc[6, "above"])) == ("6-10", 0.78, True)


def test_sql_bins_match_year_bin(ran):
    judged, _ = ran
    j = judged[judged["point_id"] == "j_not_recovered_by_15"]
    assert j["bin"].tolist() == list(year_bin(j["rel_year"]))


def test_gaps_and_unnatural_summers_are_not_judged(ran):
    judged, _ = ran
    c = judged[judged["point_id"] == "c_gap_before"].set_index("rel_year")
    assert not c.loc[2, "observed"] and pd.isna(c.loc[2, "above"])
    g = judged[judged["point_id"] == "g_reburn"].set_index("rel_year")
    assert not g.loc[5, "observed"] and pd.isna(g.loc[5, "above"])
