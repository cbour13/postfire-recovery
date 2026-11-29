"""The demo page's own logic (demo/js/geo.mjs, demo/js/layers.mjs), run in
Node. Written before the code. The page computes no metric: these are the
map projection, the colours and the lookups.

Hand-worked:
  Albers        EPSG:5070's origin (-96, 23) is (0, 0).
  Mercator      longitude 180 is pi x 6,378,137 = 20,037,508.342789244 m.
  ramp          position 0 is the first colour (252, 255, 164); position
                0.125 is (246, 212, 68), as the severity colours worked out
                in test_risk_maps_all.py; position 1 is the last colour.
  rank colour   rank value 1 (the top 1%) is the dark end (position 1);
                value 100 is the pale end (position 0).
  disagreement  grey 128 (inside the band) is not coloured; 163 (d = 0.35,
                model higher) is position 0.65 + 0.35 x 0.35 = 0.7725; 103
                (d = -0.25, model lower) is 0.35 + 0.35 x -0.25 = 0.2625.
  compose       a 2 x 2 grid: reason 0, 3, 255, 0; rank 1, -, -, 60; the
                rank layer with the top 20% highlighted: pixel 0 the dark
                end, opaque; pixel 1 not assessed, grey #c5c5c5; pixel 2
                outside, transparent; pixel 3 (rank 60 > 20) its colour,
                dimmed to alpha 64.
  gather        source 10, 20, 30, 40 through index 3, -1, 0: 40, 0, 10.
  counter       at budget 20 the table's 20% entry; a fire without slow
                points gives no number; 0.41372 shows as "41%".
Reference checks (not hand-worked): Albers against pyproj at three points
in California, within 1e-6 m; the resampling index against pyproj at the
centre of every Web Mercator pixel of a small grid.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
JS = ROOT / "demo" / "js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")
sys.path[:0] = [str(ROOT / "extract"), str(ROOT / "analysis")]


def run(body):
    script = f"""
import * as geo from {json.dumps((JS / 'geo.mjs').as_uri())};
import * as layers from {json.dumps((JS / 'layers.mjs').as_uri())};
const out = await (async () => {{ {body} }})();
console.log(JSON.stringify(out));
"""
    r = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise AssertionError(r.stderr)
    return json.loads(r.stdout)


def test_albers_origin():
    x, y = run("return geo.albersForward(-96, 23);")
    assert abs(x) < 1e-9 and abs(y) < 1e-9


def test_albers_against_pyproj():
    from pyproj import Transformer
    pts = [(-120.5, 37.2), (-117.1, 33.4), (-123.9, 41.6)]
    got = run(f"return {json.dumps(pts)}.map(([a, b]) => geo.albersForward(a, b));")
    t = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    for (lon, lat), (x, y) in zip(pts, got):
        ex, ey = t.transform(lon, lat)
        assert abs(x - ex) < 1e-6 and abs(y - ey) < 1e-6


def test_mercator():
    x, y0 = run("return [geo.mercX(180), geo.mercY(0)];")
    assert x == pytest.approx(20037508.342789244, abs=1e-6) and abs(y0) < 1e-9
    lon, lat = run("return [geo.lonOfMercX(geo.mercX(-120.25)), geo.latOfMercY(geo.mercY(36.5))];")
    assert lon == pytest.approx(-120.25, abs=1e-12) and lat == pytest.approx(36.5, abs=1e-12)


def test_ramp():
    import risk_maps as rm
    ramp = [[int(rm.RAMP[k][i:i + 2], 16) for i in (1, 3, 5)] for k in range(len(rm.RAMP))]
    got = run(f"const r = layers.makeRamp({json.dumps(rm.RAMP)}); return [r(0), r(0.125), r(1)];")
    assert got == [[252, 255, 164], [246, 212, 68], ramp[-1]]


def test_rank_and_disagreement_colours():
    import risk_maps as rm
    got = run(f"""const r = layers.makeRamp({json.dumps(rm.RAMP)});
      return [layers.rankColour(r, 1), r(1), layers.rankColour(r, 100), r(0),
              layers.disagreementColour(r, 128), layers.disagreementColour(r, 163), r(0.7725),
              layers.disagreementColour(r, 103), r(0.2625)];""")
    assert got[0] == got[1] and got[2] == got[3]
    assert got[4] is None and got[5] == got[6] and got[7] == got[8]


def test_compose_rank_with_highlight():
    import risk_maps as rm
    got = run(f"""const r = layers.makeRamp({json.dumps(rm.RAMP)});
      const reason = new Uint8Array([0, 3, 255, 0]);
      const rank = new Uint8Array([1, 0, 0, 60]);
      const px = layers.compose({{layer: 'rank', ramp: r, reason, rank, highlight: 20, grey: '#c5c5c5'}});
      return [Array.from(px.slice(0, 4)), Array.from(px.slice(4, 8)), Array.from(px.slice(8, 12)),
              Array.from(px.slice(12, 16)), [...r(1), 255], [...layers.rankColour(r, 60), 64]];""")
    assert got[0] == got[4]
    assert got[1] == [197, 197, 197, 255]
    assert got[2] == [0, 0, 0, 0]
    assert got[3] == got[5]


def test_compose_disagreement():
    """Added Nov 29, before the change: in the disagreement layer, inside the
    band (grey 128) is a white wash (255, 255, 255, alpha 200), so it is not
    read as not-assessed grey through the shaded terrain; 163 is the ramp at
    0.7725, opaque; a not-assessed pixel is grey."""
    import risk_maps as rm
    got = run(f"""const r = layers.makeRamp({json.dumps(rm.RAMP)});
      const reason = new Uint8Array([0, 0, 7]);
      const dis = new Uint8Array([128, 163, 0]);
      const px = layers.compose({{layer: 'disagreement', ramp: r, reason, rank: new Uint8Array([5, 5, 0]), disagreement: dis, grey: '#c5c5c5'}});
      return [Array.from(px.slice(0, 4)), Array.from(px.slice(4, 8)), Array.from(px.slice(8, 12)), [...r(0.7725), 255]];""")
    assert got[0] == [255, 255, 255, 200] and got[1] == got[3] and got[2] == [197, 197, 197, 255]


def test_gather():
    got = run("""const src = new Uint32Array([10, 20, 30, 40]); const idx = new Int32Array([3, -1, 0]);
                 return Array.from(geo.gather(src, idx));""")
    assert got == [40, 0, 10]


def test_index_against_pyproj():
    from pyproj import Transformer
    to_wgs = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    to_alb = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    ul = (-2085000.0, 1935000.0)           # a 30 m grid corner in California
    W, H = 7, 5
    corners = {k: to_wgs.transform(ul[0] + dx * 30, ul[1] - dy * 30)
               for k, (dx, dy) in {"upper_left": (0, 0), "upper_right": (W, 0), "lower_right": (W, H),
                                   "lower_left": (0, H)}.items()}
    meta = {"albers_upper_left": ul, "width": W, "height": H, "pixel_size_m": 30, "corners_wgs84": corners}
    g = run(f"const m = {json.dumps(meta)}; const g = geo.buildIndex(m); "
            "return {w: g.width, h: g.height, box: g.mercBox, index: Array.from(g.index)};")
    X0, Y0, X1, Y1 = g["box"]
    sx, sy = (X1 - X0) / g["w"], (Y1 - Y0) / g["h"]
    R = 6378137.0
    bad = 0
    for j in range(g["h"]):
        for i in range(g["w"]):
            X, Y = X0 + (i + 0.5) * sx, Y1 - (j + 0.5) * sy
            lon, lat = np.degrees(X / R), np.degrees(2 * np.arctan(np.exp(Y / R)) - np.pi / 2)
            x, y = to_alb.transform(lon, lat)
            c, r = int(np.floor((x - ul[0]) / 30)), int(np.floor((ul[1] - y) / 30))
            want = r * W + c if 0 <= c < W and 0 <= r < H else -1
            bad += want != g["index"][j * g["w"] + i]
    assert bad == 0 and (np.array(g["index"]) >= 0).sum() > W * H * 0.5


def test_source_cell():
    from pyproj import Transformer
    to_wgs = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    ul = (-2085000.0, 1935000.0)
    meta = {"albers_upper_left": ul, "width": 7, "height": 5, "pixel_size_m": 30}
    lon, lat = to_wgs.transform(ul[0] + 0.5 * 30, ul[1] - 1.5 * 30)        # centre of row 1, column 0
    got = run(f"return [geo.sourceCell({json.dumps(meta)}, {lon!r}, {lat!r}), "
              f"geo.sourceCell({json.dumps(meta)}, {lon - 0.01!r}, {lat!r})];")
    assert got == [{"row": 1, "col": 0}, None]


def test_counter_lookup():
    got = run("""const e = {budgets_pct: [5, 20, 50], model: [0.1, 0.41372, 0.9], severity: [0.05, 0.3, 0.8], no_slow: false};
                 const n = {budgets_pct: [5, 20, 50], model: [null, null, null], severity: [null, null, null], no_slow: true};
                 return [layers.counterAt(e, 20), layers.counterAt(n, 20), layers.percent(0.41372)];""")
    assert got[0] == {"model": 0.41372, "severity": 0.3} and got[1] is None and got[2] == "41%"
