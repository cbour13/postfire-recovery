# Demo page: risk maps for the 56 fires

An interactive map of the risk maps in `data/exports/risk_maps/`, one fire at a time.

**Added after the results.** Built after the study's results, the external test and the freeze. It is not part of `docs/findings.md` or `docs/model_card.md`. Nothing was refitted for the page, and no saved result was changed.

## Open the page

The page loads its files with `fetch`, so it needs a local web server. In a terminal on the Mac, from the project folder:

```bash
python3 -m http.server 8765 --bind 127.0.0.1 -d demo & sleep 1 && open http://127.0.0.1:8765/
```

Stop the server with `kill %1` in the same terminal, or by closing it.

## Rebuild `demo/data`

```bash
.venv/bin/python -I demo/build_demo_data.py
```

The build takes about 15 seconds. It reads:
- `data/exports/risk_maps/` (the maps);
- `data/exports/tableau/fires.csv` (the fire table and the check below);
- the validation's saved folds in `data/results_v2/model/`: `packs/`, `tasks/`, `common.pkl` and `model_labels.csv`;
- the external run's `results/predictions.parquet`.

It writes `demo/data/` and `demo/manifest.json` (every file with its size, SHA-256 and source). No GeoTIFF is copied and nothing is read from a warehouse. `demo/data/` is git-ignored.

**Check inside the build.** At a 20% budget, every fire's counter must equal `recall20_logistic` and `recall20_severity` in `fires.csv`, within 1e-15. Otherwise the build stops before writing. I set this tolerance because the scoring code itself repeats its saved values only to the last bits.

Tests: `tests/test_demo_data.py` and `tests/test_demo_js.py`. Page checks in headless Chrome: `.venv/bin/python -I demo/checks/run_checks.py`. Its screenshots go to `demo/checks/screenshots/`, which is git-ignored.

## The 3.4% on the page

The training-fire note says the slow / not-slow markers use the final labels, which differ from the fold labels at 3.4% of point-repeats.

**What it is.** In the model validation, each fold re-chose the label cutoffs on its own training fires. So the label a point had when its fire was held out (its fold label) can differ from its final label.

**How it is computed** (`fold_label_disagreement` in `demo/build_demo_data.py`):
1. For each of the validation's 30 folds (`data/results_v2/model/packs/fold_<repeat>_<fold>.pkl`, label `main`), take the held-out points (`test`) and their fold labels (`y`).
2. Compare each with the point's final label, `slow_nbr` in `data/results_v2/model/model_labels.csv`.
3. Each of the 27,929 labeled points is held out once per repeat, so there are 139,645 point-repeats.
4. 4,760 of them differ: 0.0341, shown as 3.4%.

The build recomputes it and records it in `demo/manifest.json` under `fold_label_disagreement`.

## What the page shows, and how

**Predictions.**
- External fires: the frozen fit (out-of-sample).
- Training fires: the held-out risk (the mean of the validation's five fits that held the fire out). The frozen fit (in-sample) is available in the settings.

**The counter.** It is computed in Python with `model/scores.py` (`fire_table`, `budget_recall` and its tie rule) and looked up by the page. The browser computes no metric.
- External fires: the external run's labeled points with their labels and weights.
- Training fires: the validation's method. In each repeat, the fold's held-out predictions, fold labels and held-out weights are used; then the five repeats are averaged. In the frozen view the counter stays the held-out validation score.

**Image placement.**
- Each image stays on the fire's MTBS 30 m grid (EPSG:5070).
- The browser resamples it once, nearest neighbour, onto a Web Mercator grid of about the same pixel size. It uses the Albers equal-area formulas for EPSG:5070 in `demo/js/geo.mjs`; the tests and checks compare them with pyproj.
- The hover reads the original grid.

**Loading.**
- A fire's images load when it is chosen.
- The hover file loads on the first hover or tap.
- The frozen version's files load when that version is chosen.
- `demo/data/fires.json` lists each fire's sizes for each of these moments.

**Text.** Every sentence on the page is in `demo/text.json`, except the message for browsers without WebGL2. That one is in `demo/index.html`, so that it shows even when the page's scripts can't run.

## Third-party sources

| What | Source and terms |
|---|---|
| Map library | MapLibre GL JS 6.18.0, BSD-3-Clause, saved in `demo/vendor/` (see `SOURCE.txt`) |
| 3D elevation and shaded terrain | AWS Terrain Tiles (Terrarium). US data: 3DEP/NED, SRTM and GMTED2010 (USGS), and ETOPO1 (NOAA); credit as the Joerd attribution document requires |
| Satellite background | USGS The National Map, Imagery Only (USDA NAIP). Credit "USDA, USGS The National Map: Orthoimagery". No written terms of use were found for the tile service itself; its description calls the orthoimagery public domain |

The map data's own sources are listed in the page's credits and in `data/exports/risk_maps/README.md`.
