"""Checks of the demo page (Christian, Nov 28), in headless Chrome
(demo/checks/browser.mjs). Writes demo/checks/check_report.json and the
screenshots in demo/checks/screenshots/. Nothing outside demo/checks/ is
written.

  hover         20 pixels across 5 fires (3 predicted and 1 not-assessed
                per fire, drawn with seed 20261129; and the same predicted
                pixels of RANCH in its frozen version): the page's readout
                against the source rasters (data/exports/risk_maps: risk and
                reason GeoTIFFs, rank PNG) and the hover file
  placement     at the same 5 fires: the page's resampling index against
                one computed here with pyproj, and the image's coverage
                against the shipped perimeter outline at the centre of every
                Web Mercator pixel; the outline against the MTBS perimeter
  screenshots   the default view, the slider at 20%, the swipe, the 3D view,
                a mostly grey fire, and a few more
  performance   RANCH, CREEK, NORTH COMPLEX (and the default fire)
  keyboard      the focus order of 30 Tab presses
  colour        colour-blind simulation (Machado, Oliveira & Fernandes, 2009,
                severity 1) and Delta E in OKLab x 100

Usage: .venv/bin/python -I demo/checks/run_checks.py
"""
import base64
import gzip
import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for sub in ("extract", "analysis", "model", "external_test", "demo"):
    sys.path.insert(0, str(ROOT / sub))
import risk_map_pixels as rp  # noqa: E402
import risk_maps as rm  # noqa: E402
import risk_maps_all as ra  # noqa: E402

DEMO = ROOT / "demo"
CHECKS = DEMO / "checks"
SHOTS = CHECKS / "screenshots"
SCRATCH = CHECKS / "work"
PROBE_FIRES = ["CANOE", "INDIA", "WALLBRIDGE", "RANCH", "THOMAS"]
BIG_FIRES = ["RANCH", "CREEK", "NORTH COMPLEX"]
SEED = 20261129
MACHADO = {      # Machado, Oliveira & Fernandes (2009), severity 1.0, on linear RGB
    "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "tritan": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
}


# ------------------------------------------------------------------ colour
def to_linear(c):
    c = np.asarray(c, dtype=float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055) * 255


def simulate(rgb, kind):
    lin = to_linear(rgb)
    return lin if kind == "normal" else np.clip(lin @ np.array(MACHADO[kind]).T, 0, 1)


def oklab(lin):
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    return np.cbrt(lin @ m1.T) @ m2.T


def delta_e(a, b, kind):
    return 100 * np.linalg.norm(oklab(simulate(a, kind)) - oklab(simulate(b, kind)), axis=-1)


def ramp(t):
    return rm.ramp_rgb(np.atleast_1d(t)).astype(float)


def colour_checks():
    hexrgb = lambda h: [int(h[i:i + 2], 16) for i in (1, 3, 5)]   # noqa: E731
    grey = np.array(hexrgb(rm.NOT_ASSESSED), dtype=float)
    ts = np.linspace(0, 1, 1001)
    sev = {c: np.array(v, dtype=float) for c, v in ra.severity_colours().items()}
    out = {}
    for kind in ("normal", "protan", "deutan", "tritan"):
        low, high = ramp(np.linspace(0, 0.35, 141)), ramp(np.linspace(0.65, 1, 141))
        pairs = [delta_e(sev[a], sev[b], kind) for a in sev for b in sev if a < b]
        out[kind] = {
            "grey_vs_ramp_min": float(delta_e(ramp(ts), grey, kind).min()),
            "severity_classes_min": float(np.min(pairs)),
            "severity_vs_grey_min": float(min(delta_e(v, grey, kind) for v in sev.values())),
            "disagreement_lower_vs_higher_min": float(delta_e(low[:, None, :], high[None, :, :], kind).min()),
            "disagreement_vs_grey_min": float(min(delta_e(low, grey, kind).min(), delta_e(high, grey, kind).min())),
            "slow_point_vs_white": float(delta_e(ramp(1.0)[0], np.array([255.0, 255, 255]), kind)),
        }
    return out


def simulate_png(src, dst, kind):
    from PIL import Image
    a = np.asarray(Image.open(src).convert("RGB"), dtype=float)
    Image.fromarray(to_srgb(simulate(a, kind)).round().astype(np.uint8)).save(dst)


# ------------------------------------------------------------------ expected values from the sources
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def source_arrays(fire, version):
    from PIL import Image
    code, ul, px = ra.read_tif(rp.OUT / ra.file_name(fire, "none", "reason.tif"))
    risk, _, _ = ra.read_tif(rp.OUT / ra.file_name(fire, version, "risk.tif"))
    rank = np.asarray(Image.open(rp.OUT / ra.file_name(fire, version, "rank.png")))[..., 0]
    meta = json.loads((rp.OUT / ra.file_name(fire, "none", "map.json")).read_text())
    raw = gzip.decompress((rp.OUT / ra.file_name(fire, "none", "inputs.bin.gz")).read_bytes())
    hover = ra.hover_decode(raw, meta["width"], meta["height"])
    return code, risk, rank, hover, ul, px


def pick_pixels(code, rng):
    pred = np.argwhere(code == rm.REASONS["predicted"])
    na = np.argwhere((code != rm.REASONS["predicted"]) & (code != rm.OUTSIDE))
    return [tuple(map(int, pred[k])) for k in rng.choice(len(pred), 3, replace=False)] + \
           ([tuple(map(int, na[rng.integers(len(na))]))] if len(na) else [])


def expected(code, risk, rank, hover, rc):
    r, c = rc
    if code[r, c] != rm.REASONS["predicted"]:
        return {"where": "not_assessed", "reason": int(code[r, c])}
    sev_names = json.loads((DEMO / "text.json").read_text())["layers"]["severity"]["classes"]
    score = int(ra.round_half_up(100 * float(risk[r, c])))
    h = {k: int(hover[k][r, c]) for k in hover}
    return {"where": "predicted", "rank": int(rank[r, c]), "score": score, "severity": h["severity_class"],
            "elevation": h["elevation_m"], "slope": h["slope_deg"], "northness": h["northness"], "dist": h["dist_to_edge_m"],
            "ndvi": h["baseline_ndvi"], "risk_tif": float(risk[r, c]),
            "text": {"rank": f"top {int(rank[r, c])}% of this fire", "score": f"{score / 100:.2f}",
                     "severity": f"{h['severity_class']}: {sev_names[str(h['severity_class'])]}",
                     "elevation": f"{h['elevation_m']} m", "slope": f"{h['slope_deg']}°",
                     "northness": f"{h['northness'] / 10000:.2f}", "dist": f"{h['dist_to_edge_m']} m",
                     "ndvi": f"{h['baseline_ndvi'] / 10000:.2f}"}}


# ------------------------------------------------------------------ placement
def merc_centres(digest):
    X0, Y0, X1, Y1 = digest["mercBox"]
    w, h = digest["width"], digest["height"]
    s = (X1 - X0) / w
    X = X0 + (np.arange(w) + 0.5) * s
    Y = Y1 - (np.arange(h) + 0.5) * s
    R = 6378137.0
    lon = np.degrees(X / R)
    lat = np.degrees(2 * np.arctan(np.exp(Y / R)) - np.pi / 2)
    return np.meshgrid(lon, lat)


def fnv(index):
    h = 2166136261
    for v in (index.astype(np.int64) + 1).tolist():
        h = ((h ^ (v & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return h


def placement(fire, digest, page_index_b64=None):
    import geopandas as gpd
    import shapely
    from pyproj import Transformer
    slug = ra.slug(fire["fire_name"])
    meta = json.loads((DEMO / "data" / slug / "fire.json").read_text())
    lon, lat = merc_centres(digest)
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform(lon.ravel(), lat.ravel())
    ulx, uly = meta["albers_upper_left"]
    col, row = np.floor((x - ulx) / 30).astype(np.int64), np.floor((uly - y) / 30).astype(np.int64)
    ok = (col >= 0) & (col < meta["width"]) & (row >= 0) & (row < meta["height"])
    mine = np.where(ok, row * meta["width"] + col, -1).astype(np.int32)
    page = np.frombuffer(base64.b64decode(page_index_b64), dtype="<i4") if page_index_b64 else None
    out = {"grid": [digest["width"], digest["height"]], "index_identical_to_pyproj": fnv(mine) == digest["fnv1a"]}
    if page is not None:
        out["index_cells_differing_from_pyproj"] = int((page != mine).sum())
    index = page if page is not None else mine
    code, _, _ = ra.read_tif(rp.OUT / ra.file_name(fire, "none", "reason.tif"))
    flat = code.ravel()
    inside_image = (index >= 0) & (flat[np.maximum(index, 0)] != rm.OUTSIDE)
    poly = shapely.from_geojson(json.dumps(json.loads((DEMO / "data" / slug / "outline.geojson").read_text())["features"][0]["geometry"]))
    shapely.prepare(poly)
    inside_outline = shapely.contains_xy(poly, lon.ravel(), lat.ravel())
    out.update({"web_mercator_pixels": int(index.size), "inside_image": int(inside_image.sum()),
                "inside_outline": int(inside_outline.sum()),
                "image_and_outline_disagree": int((inside_image != inside_outline).sum())})
    # the shipped outline (pixels) against the MTBS perimeter, in metres
    per = gpd.read_file(ROOT / "data" / "exports" / "tableau" / "perimeters.geojson")
    mtbs = per.loc[per["event_id"] == fire["event_id"]].to_crs(5070).geometry.iloc[0]
    own = gpd.GeoSeries([poly], crs=4326).to_crs(5070).iloc[0]
    out["outline_vs_mtbs_hausdorff_m"] = round(float(own.boundary.hausdorff_distance(mtbs.boundary)), 1)
    return out


# ------------------------------------------------------------------ main
def main():
    SHOTS.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    port = free_port()
    server = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", str(DEMO)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    base = f"http://127.0.0.1:{port}/index.html"
    try:
        sources = rp.fire_sources()
        rng = np.random.default_rng(SEED)
        jobs, expect = [], {}
        for name in PROBE_FIRES:
            fire = sources.loc[name].to_dict()
            versions = ["default", "frozen"] if name == "RANCH" else ["default"]
            arrays = {v: source_arrays(fire, v) for v in versions}
            code, _, _, _, ul, px = arrays["default"]
            picks = pick_pixels(code, rng)
            from pyproj import Transformer
            to_wgs = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
            pts = [list(to_wgs.transform(ul[0] + (c + 0.5) * px, ul[1] - (r + 0.5) * px)) for r, c in picks]
            for v in versions:
                cd, risk, rank, hover, _, _ = arrays[v]
                key = f"{name}|{v}"
                expect[key] = [{"row": r, "col": c, **expected(cd, risk, rank, hover, (r, c))} for r, c in picks]
                ev = {"hover_file_loaded_before": "window.demo.inputsLoaded()",
                      "probe": f"window.demo.probe({json.dumps(pts)})",
                      "hover_file_loaded_after": "window.demo.inputsLoaded()",
                      "shown": f"{json.dumps(pts)}.map(([a, b]) => window.demo.shownAt(a, b))",
                      "digest": "window.demo.indexDigest()"}
                if v == "default":
                    ev["index"] = "window.demo.indexBase64()"
                jobs.append({"name": f"probe {key}", "url": f"{base}#fire={ra.slug(name)}&version={v}", "evaluate": ev})
        shots = {
            "1_default_view": "",
            "2_slider_20_highlight": "#fire=canoe&highlight=1&budget=20",
            "3_swipe_rank_vs_severity": "#fire=canoe&swipe=1&layer=rank&right=severity&split=50",
            "4_3d_view": "#fire=canoe&3d=1",
            "5_mostly_grey_wallbridge": "#fire=wallbridge",
            "6_phone_width": "",
            "7_disagreement_training_heldout": "#fire=thomas&layer=disagreement",
            "8_frozen_version_points": "#fire=thomas&version=frozen&points=1",
            "9_satellite_background": "#fire=canoe&bg=satellite&opacity=0.8",
            "10_no_slow_india": "#fire=india",
        }
        for n, h in shots.items():
            jobs.append({"name": f"shot {n}", "url": base + h, "screenshot": str(SHOTS / f"{n}.png"),
                         "width": 390 if n == "6_phone_width" else 1400, "height": 844 if n == "6_phone_width" else 900,
                         "mobile": n == "6_phone_width", "settleMs": 2500 if "3d" in n or "satellite" in n else 1200,
                         "evaluate": {"state": "JSON.stringify(window.demo.state)"}})
        for name in BIG_FIRES + ["CANOE"]:
            jobs.append({"name": f"perf {name}", "url": f"{base}#fire={ra.slug(name)}",
                         "evaluate": {"memory_on_choosing": "window.demo.memory()",
                                      "hover_file_loaded_on_choosing": "window.demo.inputsLoaded()",
                                      "first_hover": "window.demo.probe([]).then(() => true)",
                                      "timings": "window.demo.timings", "memory": "window.demo.memory()",
                                      "repaint_ms": "window.demo.repaintTimes([10, 20, 30, 40, 50])"}})
        jobs.append({"name": "keyboard", "url": base, "keys": 30, "evaluate": {}})
        plan = SCRATCH / "plan.json"
        res_path = SCRATCH / "results.json"
        plan.write_text(json.dumps({"jobs": jobs}))
        subprocess.run(["node", str(CHECKS / "browser.mjs"), str(plan), str(res_path)], check=True, timeout=3600)
        results = {r["name"]: r for r in json.loads(res_path.read_text())}
    finally:
        server.terminate()

    report = {"written": time.strftime("%Y-%m-%d %H:%M"), "page_errors": {k: v.get("page_errors") for k, v in results.items() if v.get("page_errors")},
              "job_errors": {k: v["error"] for k, v in results.items() if v.get("error")}}
    # hover
    rows = []
    for key, exp in expect.items():
        got = results[f"probe {key}"]
        if got.get("error"):
            rows.extend({"fire_version": key, "row": e["row"], "col": e["col"], "where": e["where"],
                         "differs": ["page did not load: " + got["error"]]} for e in exp)
            continue
        for e, p, s in zip(exp, got["probe"], got["shown"]):
            fields = ["where", "row", "col"] + (["rank", "score", "severity", "elevation", "slope", "northness", "dist", "ndvi"]
                                                 if e["where"] == "predicted" else ["reason"])
            diff = [f for f in fields if p.get(f) != e.get(f)]
            if e["where"] == "predicted":
                diff += [f"text.{k}" for k in e["text"] if (p.get("text") or {}).get(k) != e["text"][k]]
            rows.append({"fire_version": key, "row": e["row"], "col": e["col"], "where": e["where"], "differs": diff,
                         "page": {k: p.get(k) for k in fields}, "text": p.get("text") or p.get("reason_text"),
                         "risk_tif": e.get("risk_tif"),
                         "drawn_source_is_this_pixel": bool(s) and s["source"] == e["row"] * json.loads(
                             (DEMO / "data" / ra.slug(key.split("|")[0]) / "fire.json").read_text())["width"] + e["col"]})
    report["hover"] = {"pixels": len(rows), "differing": sum(bool(r["differs"]) for r in rows),
                       "base_pixels": sum(not r["fire_version"].endswith("frozen") for r in rows), "rows": rows}
    # placement
    report["placement"] = {}
    for name in PROBE_FIRES:
        g = results[f"probe {name}|default"]
        report["placement"][name] = placement(sources.loc[name].to_dict(), g["digest"], g.get("index"))
    # performance and keyboard
    sizes = {f["fire_name"]: f["download_bytes"] for f in json.loads((DEMO / "data" / "fires.json").read_text())["fires"]}
    report["performance"] = {n: {"download_mb_on_choosing": round(sizes[n]["on_choosing"] / 1e6, 2),
                                 "download_mb_first_hover": round(sizes[n]["on_first_hover"] / 1e6, 2),
                                 "download_mb_frozen": round(sizes[n]["frozen_version"] / 1e6, 2),
                                 **{k: results[f"perf {n}"].get(k) for k in ("hover_file_loaded_on_choosing", "memory_on_choosing",
                                                                            "timings", "memory", "repaint_ms", "ready_after_ms")}}
                             for n in BIG_FIRES + ["CANOE"]}
    report["hover_file_lazy"] = {k: [v.get("hover_file_loaded_before"), v.get("hover_file_loaded_after")]
                                 for k, v in results.items() if k.startswith("probe ")}
    report["keyboard_focus_order"] = results["keyboard"].get("focus")
    report["screenshots"] = {n: str(SHOTS / f"{n}.png") for n in shots}
    # colour
    report["colour"] = colour_checks()
    for kind in ("protan", "deutan", "tritan"):
        for n in ("1_default_view", "3_swipe_rank_vs_severity", "7_disagreement_training_heldout"):
            simulate_png(SHOTS / f"{n}.png", SHOTS / f"{n}_{kind}.png", kind)
    (CHECKS / "check_report.json").write_text(json.dumps(report, indent=1) + "\n")
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(json.dumps({k: report[k] for k in ("page_errors", "job_errors")}, indent=1))
    print("hover:", report["hover"]["pixels"], "pixels,", report["hover"]["differing"], "differing")
    print("hover file loaded [on choosing, after the first probe]:", report["hover_file_lazy"])
    print("placement:", json.dumps(report["placement"], indent=1))
    print("performance:", json.dumps(report["performance"], indent=1))
    print("colour:", json.dumps(report["colour"], indent=1))


if __name__ == "__main__":
    main()
