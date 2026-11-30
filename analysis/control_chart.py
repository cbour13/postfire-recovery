"""Control comparison chart (first-round analysis): raw summer NDVI by
calendar year for one fire.

The fire is the older forest fire with the most kept controls. Burned points
are averaged with their area weights, controls with their control weights
(int_control_weights, the weights behind the control trend). Both lines use
valid, natural summers only: a summer with at least 3 clear scenes, inside
the point's natural record (a control drops out from the year it burns, a
burned point from its reburn or management).

Writes docs/figures/control_comparison.png.

Usage: .venv/bin/python analysis/control_chart.py
"""
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pretrend_plots import FOREST, GRID, INK, INK_2, SHRUB, SURFACE, _style  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WAREHOUSE = REPO / "data" / "warehouse.duckdb"
import result_paths  # noqa: E402
FIGURE = result_paths.FIGURES / "control_comparison.png"
BURNED, CONTROL = SHRUB, FOREST    # orange for burned land, blue for unburned controls


def pick_fire(con):
    return con.execute("""
        SELECT event_id, fire_name, ignition_date, n_controls_kept, n_burned_kept
        FROM mart_fire_summary
        WHERE fire_group = 'older' AND veg_group = 'forest'
        ORDER BY n_controls_kept DESC, event_id
        LIMIT 1
    """).df().iloc[0]


def yearly_means(con, event_id):
    return con.execute("""
        WITH kept AS (
            SELECT p.point_id, p.is_control,
                   CASE WHEN p.is_control THEN w.weight ELSE p.area_weight END AS weight
            FROM stg_points AS p
            JOIN stg_point_screen AS k USING (point_id)
            LEFT JOIN int_control_weights AS w USING (point_id)
            WHERE k.keep AND p.event_id = ?
        )
        SELECT s.summer_year, k.is_control,
               sum(k.weight * s.ndvi) / sum(k.weight) AS mean_ndvi,
               count(*) AS n_points
        FROM stg_point_summer AS s JOIN kept AS k USING (point_id)
        WHERE s.valid AND s.is_natural
        GROUP BY ALL
        ORDER BY s.summer_year, k.is_control
    """, [event_id]).df()


def main():
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    fire = pick_fire(con)
    means = yearly_means(con, fire["event_id"])
    con.close()
    if means.loc[means["is_control"], "mean_ndvi"].isna().any():
        raise ValueError("a kept control has no control weight")

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    ignition = fire["ignition_date"]
    year = ignition.year + (ignition.timetuple().tm_yday - 1) / 365
    ax.axvline(year, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(year + 0.2, 0.98, f"fire, {ignition:%b %Y}", transform=ax.get_xaxis_transform(),
            fontsize=8, color=INK_2, va="top")
    for is_control, color, label in [(True, CONTROL, "unburned controls (control weights)"),
                                     (False, BURNED, "burned points (area weights)")]:
        d = means[means["is_control"] == is_control]
        ax.plot(d["summer_year"], d["mean_ndvi"], color=color, linewidth=2, marker="o",
                markersize=4, label=label)
        last = d.iloc[-1]
        ax.text(last["summer_year"] + 0.3, last["mean_ndvi"],
                "controls" if is_control else "burned", color=INK, fontsize=8, va="center")
    ax.set_xlabel("summer (June to August)", fontsize=8, color=INK_2)
    ax.set_ylabel("mean summer NDVI (raw)", fontsize=8, color=INK_2)
    ax.set_xlim(means["summer_year"].min() - 0.5, means["summer_year"].max() + 2)
    if 6 <= ignition.month <= 8:   # the fire started inside a summer: it straddles the fire
        ax.axvspan(ignition.year - 0.4, ignition.year + 0.4, color=GRID, zorder=0)
        ax.text(ignition.year - 0.5, 0.98, "summer that straddles\nthe fire (not used)",
                transform=ax.get_xaxis_transform(), fontsize=7, color=INK_2, ha="right",
                va="top")
    ax.legend(fontsize=8, frameon=False, loc="lower right", labelcolor=INK)
    ax.set_title(f"{fire['fire_name']} (older forest fire with the most kept controls: "
                 f"{fire['n_controls_kept']:,} controls, {fire['n_burned_kept']:,} burned points)",
                 fontsize=10, loc="left", color=INK)
    fig.text(0.01, 0.01, "Dry and wet years move both lines (for example 2021); the recovery "
             "index divides the burned line by the control trend to remove that shared swing. "
             "Valid, natural summers only.", fontsize=7, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"{fire['fire_name']} ({fire['event_id']}): {fire['n_controls_kept']} controls, "
          f"{len(means)} fire-years plotted; wrote {FIGURE}")


if __name__ == "__main__":
    main()
