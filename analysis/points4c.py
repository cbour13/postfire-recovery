"""Point-level inputs shared by the time-to-recovery scripts (NBR).

Points: every kept burned point (mart_point_recovery), one row each, sorted
by point_id; its row number is its code everywhere in those scripts.
  observed summers  valid and natural post-fire summers (rel_year >= 1) with RI
  last_observed     the last observed summer (0 if none)
  last_natural      the last natural post-fire summer, observed or gap (0 if none)
  max_year          the last post-fire year of any kept burned point (from the
                    data; it was fixed at 24 before the review of the first
                    analysis)
  W                 n x max_year: area weight x NBR censoring weight at each
                    year (analysis/ipcw.py), 0 where the summer is not natural
Outcomes: a recovery result (sql/rules/recovery.sql's rec_result, or the
warehouse's) aligned to the codes, with each point's bootstrap copies.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import result_paths  # noqa: E402
RESULTS = result_paths.RESULTS
VEG_GROUPS = ("forest", "shrubland")


class Points:
    def __init__(self, con, ipcw=None):
        self.df = con.execute("""
            WITH summers AS (
                SELECT point_id,
                       max(rel_year) FILTER (WHERE valid AND is_natural) AS last_observed,
                       max(rel_year) FILTER (WHERE is_natural) AS last_natural,
                       max(rel_year) AS last_year
                FROM mart_point_year
                WHERE NOT is_control AND rel_year >= 1
                GROUP BY point_id
            )
            SELECT m.point_id, m.event_id, m.fire_name, m.cluster_id, m.fire_group,
                   m.veg_group, m.severity_class, m.area_weight, m.park_or_wilderness,
                   coalesce(s.last_observed, 0) AS last_observed,
                   coalesce(s.last_natural, 0) AS last_natural,
                   coalesce(s.last_year, 0) AS last_year
            FROM mart_point_recovery AS m LEFT JOIN summers AS s USING (point_id)
            ORDER BY m.point_id
        """).df()
        self.max_year = int(self.df.pop("last_year").max())
        self.n = len(self.df)
        self.code = pd.Series(np.arange(self.n), index=self.df["point_id"].to_numpy())
        self.veg = np.searchsorted(VEG_GROUPS, self.df["veg_group"].to_numpy())
        self.severity = self.df["severity_class"].to_numpy()
        self.older = (self.df["fire_group"] == "older").to_numpy()
        self.park = self.df["park_or_wilderness"].fillna(False).to_numpy(dtype=bool)
        self.area = self.df["area_weight"].to_numpy(dtype=float)
        self.last_observed = self.df["last_observed"].to_numpy(dtype=int)
        self.last_natural = self.df["last_natural"].to_numpy(dtype=int)

        obs = con.execute("""
            SELECT y.point_id, y.rel_year, y.ri_nbr AS ri
            FROM mart_point_year AS y JOIN mart_point_recovery USING (point_id)
            WHERE NOT y.is_control AND y.rel_year >= 1 AND y.valid AND y.is_natural
            ORDER BY y.point_id, y.rel_year
        """).df()
        self.obs_code = self.code[obs["point_id"]].to_numpy()
        self.obs_year = obs["rel_year"].to_numpy(dtype=int)
        self.obs_ri = obs["ri"].to_numpy(dtype=float)
        self.set_ipcw(ipcw if ipcw is not None else load_ipcw())

    def set_ipcw(self, ipcw):
        """ipcw: point_id, rel_year, weight (NBR). Sets W = area x weight."""
        self.ipcw = self.ipcw_matrix(ipcw)
        self.W = self.ipcw * self.area[:, None]

    def ipcw_matrix(self, ipcw):
        """n x max_year censoring weights from point_id, rel_year, weight (0 elsewhere)."""
        years = ipcw["rel_year"].to_numpy(dtype=int)
        if len(years) and (years.min() < 1 or years.max() > self.max_year):
            raise ValueError(f"censoring weights outside years 1 to {self.max_year}")
        C = np.zeros((self.n, self.max_year))
        code = self.code[ipcw["point_id"]].to_numpy()
        C[code, years - 1] = ipcw["weight"].to_numpy(dtype=float)
        return C

    def ri_at(self, year):
        """Each point's RI in that year if observed, else NaN."""
        out = np.full(self.n, np.nan)
        hit = self.obs_year == year
        out[self.obs_code[hit]] = self.obs_ri[hit]
        return out

    def outcomes(self, rec):
        """A recovery result (NBR rows; point_id, recovered, recovery_lower,
        recovery_upper, censor_year, censor_reason, still_not_recovered,
        year15_status, and optionally copies) as arrays by code. Points not
        in rec get copies 0."""
        rec = rec[rec["idx"] == "nbr"] if "idx" in rec else rec
        code = self.code[rec["point_id"]].to_numpy()
        out = {"copies": np.zeros(self.n)}
        out["copies"][code] = rec["copies"].to_numpy() if "copies" in rec else 1.0
        for col, fill in (("recovery_lower", 0), ("recovery_upper", 0), ("censor_year", 0),
                          ("still_not_recovered", -1)):
            a = np.full(self.n, fill, dtype=int)
            a[code] = rec[col].fillna(fill).to_numpy(dtype=int)
            out[col] = a
        rcv = np.zeros(self.n, dtype=bool)
        rcv[code] = rec["recovered"].to_numpy(dtype=bool)
        out["recovered"] = rcv
        for col in ("censor_reason", "year15_status"):
            a = np.full(self.n, None, dtype=object)
            a[code] = rec[col].to_numpy()
            out[col] = a
        return out


def load_ipcw():
    w = pd.read_parquet(RESULTS / "ipcw_weights.parquet")
    return w.loc[w["idx"] == "nbr", ["point_id", "rel_year", "weight"]]


def warehouse_outcomes(con):
    """The warehouse's NBR recovery outcome (int_recovery), every point once."""
    return con.execute("""
        SELECT point_id, idx, recovered, recovery_lower, recovery_upper, censor_year,
               censor_reason, still_not_recovered, year15_status
        FROM int_recovery WHERE idx = 'nbr' ORDER BY point_id
    """).df()
