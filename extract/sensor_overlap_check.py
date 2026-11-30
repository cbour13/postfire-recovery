"""The sensor overlap check.

Decides whether Landsat 5 and 7 reflectance should be adjusted to match Landsat 8.
Decision rule (set before any analysis result, in my original project plan, kept
outside the repository): measure the gap between sensors in summers when both fly,
separately for burned and unburned surfaces, and adjust only if the gap is bigger
than the controls' normal year-to-year noise.
  gap   = median of paired differences (older minus newer sensor), same point, same summer
  noise = median of |value(t) - value(t-1)| for unburned control points, Landsat 8 only

Run from the project folder:  .venv/bin/python -I extract/sensor_overlap_check.py

Steps (numbered as the script's section comments below):
1. A random 20% of each fire's points (seed 42), burned and control points in proportion.
2-3. Per-scene NDVI and NBR, then per-sensor summer medians and clear-scene counts,
     sampled at the subset's points in Earth Engine.
4. Each point-summer labelled unburned, burned, or not used.
5. Paired gaps between sensors, with fire-level bootstrap intervals.
6. Year-to-year noise of unburned controls, Landsat 8 only.
7. The Landsat 7 - 8 gaps again after the tutorial's ETM+ to OLI adjustment.
8. The decision-rule table.
9. Save the pairs, the summary and a figure; then the checks and the report.
"""

import hashlib
import html
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import ee
import matplotlib
matplotlib.use("Agg")   # draw straight to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ee.Initialize(project="postfire-recovery-512320")

POINTS_CSV = "data/raw/points.csv"
PAIRS_CSV = "data/interim/sensor_overlap_pairs.csv"
SUMMARY_CSV = "data/interim/sensor_overlap_summary.csv"
FIGURE_PNG = "docs/figures/day2_sensor_overlap.png"

SEED = 42
SUBSET_FRACTION = 0.2
MIN_CLEAR = 3                   # clear scenes a sensor-summer value needs
BOOTSTRAP_DRAWS = 1000
POINTS_PER_REQUEST = 4000       # Earth Engine returns at most 5,000 features per request
PARALLEL_REQUESTS = 6
INDICES = ["nbr", "ndvi"]
SURFACES = ["unburned", "burned"]

# Surface reflectance bands per sensor, and the summers each is needed for.
SENSORS = {
    "L5": {"collection": "LANDSAT/LT05/C02/T1_L2", "red": "SR_B3", "nir": "SR_B4", "swir2": "SR_B7",
           "summers": range(1999, 2012)},
    "L7": {"collection": "LANDSAT/LE07/C02/T1_L2", "red": "SR_B3", "nir": "SR_B4", "swir2": "SR_B7",
           "summers": range(1999, 2017)},
    "L8": {"collection": "LANDSAT/LC08/C02/T1_L2", "red": "SR_B4", "nir": "SR_B5", "swir2": "SR_B7",
           "summers": range(2013, 2023)},
}
SENSOR_PAIRS = [("L5", "L7", range(1999, 2012)),   # both fly 1999 to 2011
                ("L7", "L8", range(2013, 2017))]   # stop at 2016, before Landsat 7's orbit drift
NOISE_SUMMERS = range(2014, 2023)                  # Landsat 8 alone, for the noise measure
ADJUSTED_SUMMERS = range(2013, 2017)               # Landsat 7 summers that get the adjusted values too

# ETM+ to OLI coefficients, copied from the tutorial (Roy et al. 2016, Table 2, OLS), in its
# band order. The tutorial multiplies the intercepts by 10,000 because it worked on
# reflectance stored x10,000; reflectance here is scaled to 0-1, so they are used as printed.
TUTORIAL_URL = "https://developers.google.com/earth-engine/tutorials/community/landsat-etm-to-oli-harmonization"
TUTORIAL_BANDS = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]
TUTORIAL_SLOPES = [0.8474, 0.8483, 0.9047, 0.8462, 0.8937, 0.9071]
TUTORIAL_INTERCEPTS = [0.0003, 0.0088, 0.0061, 0.0412, 0.0254, 0.0172]
ETM_TO_OLI = {  # the three bands this check uses: (slope, intercept)
    "red": (TUTORIAL_SLOPES[2], TUTORIAL_INTERCEPTS[2]),
    "nir": (TUTORIAL_SLOPES[3], TUTORIAL_INTERCEPTS[3]),
    "swir2": (TUTORIAL_SLOPES[5], TUTORIAL_INTERCEPTS[5]),
}

# Figure colors: one hue for the bars, secondary ink for the noise marks.
BAR_COLOR, NOISE_COLOR, INK, MUTED, SURFACE_COLOR = "#2a78d6", "#52514e", "#0b0b0b", "#898781", "#fcfcfb"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def reflectance(image, bands):
    """Scaled red, NIR and SWIR2 reflectance with cloudy pixels masked out.

    Scaling: multiply by 0.0000275, then add -0.2. Masked: pixels flagged in QA_PIXEL
    bits 1 to 4 (dilated cloud, cirrus, cloud, cloud shadow). Fill pixels are already
    masked in Earth Engine's Collection 2 images.
    """
    clear = image.select("QA_PIXEL").bitwiseAnd(0b11110).eq(0)
    scaled = image.select([bands["red"], bands["nir"], bands["swir2"]], ["red", "nir", "swir2"])
    return scaled.multiply(0.0000275).add(-0.2).updateMask(clear)


def with_indices(refl, suffix=""):
    """NDVI = (NIR - Red) / (NIR + Red) and NBR = (NIR - SWIR2) / (NIR + SWIR2), per scene."""
    return ee.Image.cat([
        refl.normalizedDifference(["nir", "red"]).rename("ndvi" + suffix),
        refl.normalizedDifference(["nir", "swir2"]).rename("nbr" + suffix),
    ])


def etm_to_oli(refl):
    """Landsat 7 reflectance moved to Landsat 8's scale: slope x reflectance + intercept, per band."""
    slopes = ee.Image.constant([ETM_TO_OLI[b][0] for b in ["red", "nir", "swir2"]]).rename(["red", "nir", "swir2"])
    intercepts = ee.Image.constant([ETM_TO_OLI[b][1] for b in ["red", "nir", "swir2"]]).rename(["red", "nir", "swir2"])
    return refl.multiply(slopes).add(intercepts)


def summer_composite(sensor, summer, region):
    """Per-pixel summer medians of NDVI, NBR and reflectance, plus the clear-scene count.

    Scenes from June 1 to August 31 that touch the region. For Landsat 7 in 2013 to 2016,
    NDVI and NBR from the adjusted reflectance are added as ndvi_adj and nbr_adj.
    """
    bands = SENSORS[sensor]
    adjusted = sensor == "L7" and summer in ADJUSTED_SUMMERS

    def per_scene(image):
        refl = reflectance(image, bands)
        out = refl.addBands(with_indices(refl))
        return out.addBands(with_indices(etm_to_oli(refl), "_adj")) if adjusted else out

    scenes = (ee.ImageCollection(bands["collection"]).filterBounds(region)
              .filterDate(f"{summer}-06-01", f"{summer}-09-01").map(per_scene))
    return scenes.median().addBands(scenes.select("ndvi").count().rename("clear"))


def sample(task):
    """Sample one sensor-summer composite at one chunk of points; retries temporary errors."""
    sensor, summer, chunk = task
    features = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([lon, lat]), {"point_id": pid})
        for pid, lon, lat in zip(chunk["point_id"], chunk["longitude"], chunk["latitude"])
    ])
    composite = summer_composite(sensor, summer, features)
    for attempt in range(4):
        try:
            result = composite.reduceRegions(features, ee.Reducer.first(), scale=30).getInfo()["features"]
            return [{"sensor": sensor, "summer": summer, **f["properties"]} for f in result]
        except ee.EEException as error:
            temporary = any(w in str(error).lower() for w in ("internal error", "timed out", "too many concurrent"))
            if not temporary or attempt == 3:
                raise
            retries.append(f"{sensor} {summer}: {str(error)[:60]}")
            time.sleep(10 * (attempt + 1))


def bootstrap_interval(values, fires):
    """95% interval for the median, from 1,000 draws that resample whole fires (seed 42)."""
    rng = np.random.default_rng(SEED)
    groups = [values[fires == f] for f in np.unique(fires)]
    medians = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
               for _ in range(BOOTSTRAP_DRAWS)]
    return np.percentile(medians, [2.5, 97.5])


def tutorial_coefficients():
    """The slopes and intercepts as printed on the tutorial page, read from the page itself."""
    request = urllib.request.Request(TUTORIAL_URL, headers={"User-Agent": "Mozilla/5.0"})
    page = urllib.request.urlopen(request, timeout=60).read().decode("utf-8", errors="replace")
    page = html.unescape(re.sub(r"<[^>]+>", "", page))   # drop the code-highlighting tags
    found = {}
    for name in ["itcps", "slopes"]:
        match = re.search(name + r":\s*ee\.Image\.constant\(\[([^\]]+)\]", page)
        found[name] = [float(x) for x in match.group(1).split(",")]
    return found


points_sha_before = sha256(POINTS_CSV)
retries = []   # temporary Earth Engine errors that were retried

# 1. Subset: 20% of each fire's burned points and 20% of its controls, seed 42.
points = pd.read_csv(POINTS_CSV)
subset = (points.groupby(["event_id", "is_control"], group_keys=False)
          .sample(frac=SUBSET_FRACTION, random_state=SEED))
subset_counts = subset.groupby(["fire_name", "is_control"], sort=False).size().unstack()
subset_counts.columns = ["burned" if not c else "control" for c in subset_counts.columns]
print("1. Subset:", len(subset), "points")
print(subset_counts.to_string())

# 2-3. Summer composites per sensor, sampled at the subset in chunks of nearby fires.
fire_order = list(dict.fromkeys(subset["event_id"]))
fires_per_chunk = POINTS_PER_REQUEST // subset.groupby("event_id").size().max()
chunks = [subset[subset["event_id"].isin(fire_order[i:i + fires_per_chunk])]
          for i in range(0, len(fire_order), fires_per_chunk)]
tasks = [(sensor, summer, chunk) for sensor, spec in SENSORS.items() for summer in spec["summers"] for chunk in chunks]
print(f"\n2-3. {len(tasks)} Earth Engine requests ({len(chunks)} point chunks per sensor-summer)")
with ThreadPoolExecutor(max_workers=PARALLEL_REQUESTS) as pool:
    sampled = pd.DataFrame([row for rows in pool.map(sample, tasks) for row in rows])
for column in ["ndvi", "nbr", "red", "nir", "swir2", "clear", "ndvi_adj", "nbr_adj"]:
    if column not in sampled:
        sampled[column] = np.nan
sampled["clear"] = sampled["clear"].fillna(0)
usable = sampled["clear"] >= MIN_CLEAR
values = sampled[usable & sampled["ndvi"].notna() & sampled["nbr"].notna()].copy()
print(f"Sampled point-sensor-summers: {len(sampled)}; with at least {MIN_CLEAR} clear scenes: {len(values)}")

# 4. Surface of each point-summer. Post-fire year 1 is the first summer that starts after
#    ignition; a summer that straddles the ignition date is not used.
info = subset.set_index("point_id")[["event_id", "fire_name", "is_control", "ignition_date", "reburn_year", "mgmt_year"]]
values = values.join(info, on="point_id")
ignition = pd.to_datetime(values["ignition_date"])
summer_start = pd.to_datetime(values["summer"].astype(str) + "-06-01")
summer_end = pd.to_datetime(values["summer"].astype(str) + "-08-31")
first_post_summer = np.where(ignition < pd.to_datetime(ignition.dt.year.astype(str) + "-06-01"),
                             ignition.dt.year, ignition.dt.year + 1)
post_year = values["summer"] - first_post_summer + 1
before_events = ((values["reburn_year"].isna() | (values["summer"] < values["reburn_year"]))
                 & (values["mgmt_year"].isna() | (values["summer"] < values["mgmt_year"])))
straddles = (summer_start <= ignition) & (ignition <= summer_end)
control = values["is_control"]
values["surface"] = np.select(
    [straddles,
     control & before_events,
     ~control & (summer_end < ignition),
     ~control & (summer_start > ignition) & post_year.between(1, 5) & before_events],
    ["not used", "unburned", "unburned", "burned"], default="not used")

# 5 and 7. Paired differences, older sensor minus newer, same point and summer.
pairs = []
for older, newer, summers in SENSOR_PAIRS:
    a = values[(values["sensor"] == older) & values["summer"].isin(summers) & values["surface"].isin(SURFACES)]
    b = values[(values["sensor"] == newer) & values["summer"].isin(summers)]
    merged = a.merge(b[["point_id", "summer", "ndvi", "nbr", "clear"]], on=["point_id", "summer"],
                     suffixes=("_older", "_newer"))
    merged["sensor_pair"] = f"{older}-{newer}"
    for index in INDICES:
        merged[f"{index}_diff"] = merged[f"{index}_older"] - merged[f"{index}_newer"]
        merged[f"{index}_older_adjusted"] = merged[f"{index}_adj"] if older == "L7" else np.nan
        merged[f"{index}_diff_adjusted"] = merged[f"{index}_older_adjusted"] - merged[f"{index}_newer"]
    pairs.append(merged)
pairs = pd.concat(pairs, ignore_index=True)

summary = []
for (pair, surface), group in pairs.groupby(["sensor_pair", "surface"]):
    for index in INDICES:
        for adjusted in ([False, True] if pair == "L7-L8" else [False]):
            column = f"{index}_diff_adjusted" if adjusted else f"{index}_diff"
            present = group[column].notna()
            diffs = group.loc[present, column].to_numpy()
            low, high = bootstrap_interval(diffs, group.loc[present, "event_id"].to_numpy())
            summary.append({"measure": "gap_adjusted" if adjusted else "gap", "sensor_pair": pair, "surface": surface,
                            "index": index, "n": len(diffs), "median": np.median(diffs), "mean": diffs.mean(),
                            "ci_low": low, "ci_high": high})

# 6. Noise: unburned control points, Landsat 8 only, consecutive summers 2014 to 2022 that
#    both have at least 3 clear scenes.
l8 = values[(values["sensor"] == "L8") & values["summer"].isin(NOISE_SUMMERS) & values["is_control"]
            & (values["surface"] == "unburned")].sort_values(["point_id", "summer"])
previous = l8.groupby("point_id")[["summer", "ndvi", "nbr"]].shift(1)
consecutive = l8["summer"] - previous["summer"] == 1
noise = {}
for index in INDICES:
    changes = (l8[index] - previous[index]).abs()[consecutive]
    noise[index] = changes.median()
    summary.append({"measure": "noise", "sensor_pair": "L8", "surface": "unburned controls", "index": index,
                    "n": int(consecutive.sum()), "median": changes.median(), "mean": changes.mean(),
                    "p25": changes.quantile(0.25), "p75": changes.quantile(0.75)})
summary = pd.DataFrame(summary)

# 8. The decision rule, per index.
gap = summary[summary["measure"] == "gap"].set_index(["sensor_pair", "surface", "index"])["median"]
adj = summary[summary["measure"] == "gap_adjusted"].set_index(["sensor_pair", "surface", "index"])["median"]
decision_rows, decisions = [], []
for index in INDICES:
    over = {s: abs(gap["L7-L8", s, index]) > noise[index] for s in SURFACES}
    shrinks = {s: abs(adj["L7-L8", s, index]) < abs(gap["L7-L8", s, index]) for s in SURFACES}
    for s in SURFACES:
        decision_rows.append({"sensor_pair": "L7-L8", "index": index, "surface": s,
                              "abs_gap": abs(gap["L7-L8", s, index]), "noise": noise[index],
                              "gap_above_noise": over[s], "abs_gap_adjusted": abs(adj["L7-L8", s, index]),
                              "adjustment_shrinks_gap": shrinks[s]})
    if all(over.values()) and all(shrinks.values()):
        outcome = "adjust: gap above noise on both surfaces, and the adjustment shrinks both"
    elif not any(over.values()):
        outcome = "do not adjust: gap within noise on both surfaces"
    else:
        outcome = "MIXED"
        decisions.append(f"L7-L8 {index}: gap above noise {over}; adjustment shrinks gap {shrinks}")
    decision_rows[-1]["outcome"] = decision_rows[-2]["outcome"] = outcome
    over57 = {s: abs(gap["L5-L7", s, index]) > noise[index] for s in SURFACES}
    for s in SURFACES:
        decision_rows.append({"sensor_pair": "L5-L7", "index": index, "surface": s,
                              "abs_gap": abs(gap["L5-L7", s, index]), "noise": noise[index],
                              "gap_above_noise": over57[s],
                              "outcome": "needs a decision" if over57[s] else "gap within noise"})
    if any(over57.values()):
        decisions.append(f"L5-L7 {index}: gap above noise on {[s for s in SURFACES if over57[s]]}")
decision_table = pd.DataFrame(decision_rows)
if len({r["outcome"] for r in decision_rows if r["sensor_pair"] == "L7-L8"}) > 1:
    decisions.append("L7-L8: NBR and NDVI point to different outcomes")

# 9. Save the pairs, the summary and the figure.
pair_columns = ["point_id", "event_id", "fire_name", "is_control", "summer", "sensor_pair", "surface",
                "nbr_older", "nbr_newer", "ndvi_older", "ndvi_newer", "nbr_older_adjusted", "ndvi_older_adjusted",
                "clear_older", "clear_newer"]
pairs[pair_columns].to_csv(PAIRS_CSV, index=False)
summary.to_csv(SUMMARY_CSV, index=False)

limit = np.nanpercentile(np.abs(pairs["nbr_diff"]), 99)
bins = np.linspace(-limit, limit, 61)
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, facecolor=SURFACE_COLOR)
for row, (older, newer, _) in enumerate(SENSOR_PAIRS):
    for col, surface in enumerate(SURFACES):
        ax = axes[row, col]
        diffs = pairs.loc[(pairs["sensor_pair"] == f"{older}-{newer}") & (pairs["surface"] == surface), "nbr_diff"]
        ax.hist(diffs.clip(-limit, limit), bins=bins, color=BAR_COLOR, edgecolor=SURFACE_COLOR, linewidth=0.5)
        for x in (-noise["nbr"], noise["nbr"]):
            ax.axvline(x, color=NOISE_COLOR, linestyle="--", linewidth=1)
        ax.axvline(diffs.median(), color=INK, linewidth=1.5)
        ax.set_title(f"Landsat {older[1]} minus Landsat {newer[1]}, {surface}\n"
                     f"n = {len(diffs):,}, median {diffs.median():+.4f}", loc="left", fontsize=10, color=INK)
        ax.set_facecolor(SURFACE_COLOR)
        ax.tick_params(colors=MUTED, labelsize=8)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#c3c2b7")
        if row == 1:
            ax.set_xlabel("Paired NBR difference, same point and summer", color=INK, fontsize=9)
        if col == 0:
            ax.set_ylabel("Point-summers", color=INK, fontsize=9)
axes[0, 1].text(noise["nbr"], axes[0, 1].get_ylim()[1] * 0.95, f"  noise ±{noise['nbr']:.4f}",
                color=NOISE_COLOR, fontsize=8, va="top")
fig.suptitle("NBR gaps between sensors. Dashed: control noise (median year-to-year change). Solid: median gap.\n"
             f"Differences beyond ±{limit:.2f} (the 99th percentile) are drawn in the end bins.",
             x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout()
fig.savefig(FIGURE_PNG, dpi=200, facecolor=SURFACE_COLOR)
plt.close(fig)
print(f"\nSaved {len(pairs)} pairs to {PAIRS_CSV}, the summary to {SUMMARY_CSV} and the figure to {FIGURE_PNG}")

# Checks.
def report(name, passed, detail=""):
    print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}")


print("\nChecks")
fire_sizes = points.groupby(["event_id", "is_control"]).size()
expected = (fire_sizes * SUBSET_FRACTION).round().astype(int)
got = subset.groupby(["event_id", "is_control"]).size()
report("1 subset is 20% of each fire, burned and control in proportion", got.equals(expected),
       f"{len(subset)} points; per fire {got.groupby(level=0).sum().unique().tolist()}")

percentiles = sampled.groupby("sensor")[["red", "nir", "swir2"]].quantile([0.01, 0.99]).round(3)
in_range = ((sampled[["ndvi", "nbr", "ndvi_adj", "nbr_adj"]].abs() <= 1) | sampled[["ndvi", "nbr", "ndvi_adj", "nbr_adj"]].isna()).all().all()
low_ok = (percentiles.xs(0.01, level=1) >= -0.05).all().all()
high_ok = (percentiles.xs(0.99, level=1) <= 0.7).all().all()
report("2 reflectance roughly 0 to 0.6 (1st percentile >= -0.05, 99th <= 0.7); NDVI and NBR within -1 to 1",
       low_ok and high_ok and in_range, f"indices in range: {in_range}")
print(percentiles.to_string())

report("3 no sensor-summer value with fewer than 3 clear scenes used",
       pairs[["clear_older", "clear_newer"]].min().min() >= MIN_CLEAR and (l8["clear"] >= MIN_CLEAR).all(),
       f"smallest clear count used: {int(min(pairs[['clear_older', 'clear_newer']].min().min(), l8['clear'].min()))}")

small = summary[summary["measure"].isin(["gap", "gap_adjusted"]) & (summary["n"] < 500)]
report("4 every sensor pair x surface x index has at least 500 pairs", small.empty,
       "" if small.empty else small[["measure", "sensor_pair", "surface", "index", "n"]].to_string(index=False))

try:
    page = tutorial_coefficients()
    matches = page["slopes"] == TUTORIAL_SLOPES and page["itcps"] == TUTORIAL_INTERCEPTS
    report("5 tutorial coefficients printed match the ones applied", matches,
           f"page slopes {page['slopes']}, intercepts {page['itcps']}")
except Exception as error:   # report rather than crash: this check needs the web page
    report("5 tutorial coefficients printed match the ones applied", False, f"could not read the page: {error}")

points_sha_after = sha256(POINTS_CSV)
report("6 data/raw/points.csv unchanged", points_sha_after == points_sha_before, points_sha_after)

# Report.
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
print(f"\nTutorial: {TUTORIAL_URL}")
print("ETM+ to OLI coefficients (slope, intercept), tutorial band order:")
for band, slope, intercept in zip(TUTORIAL_BANDS, TUTORIAL_SLOPES, TUTORIAL_INTERCEPTS):
    print(f"  {band:<6} slope {slope}  intercept {intercept}")
print("Applied to Landsat 7 red, NIR and SWIR2:", ETM_TO_OLI)
print("\nPairs per sensor pair and surface:")
print(pairs.groupby(["sensor_pair", "surface"]).size().to_string())
print("\nGaps (older minus newer) and noise:")
print(summary.round(5).to_string(index=False))
print("\nDecision rule:")
print(decision_table.round(5).to_string(index=False))
print("\nDecisions needed:", decisions or "none")
print("Retried temporary Earth Engine errors:", retries or "none")
