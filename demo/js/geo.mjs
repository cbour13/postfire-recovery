// Map projections for the demo page: the maps' grid is EPSG:5070 (NAD83 /
// Conus Albers), and MapLibre draws in Web Mercator. Each fire's images are
// resampled once, nearest neighbour, onto a Web Mercator grid of about the
// same pixel size, so they sit exactly where they belong. The hover reads
// the original grid directly (sourceCell). Nothing here computes a metric.
//
// Albers equal-area conic on the GRS80 ellipsoid, EPSG:5070's parameters:
// latitude of origin 23, central meridian -96, standard parallels 29.5 and
// 45.5, no false easting or northing. The ellipsoidal forward formulas (q,
// m, n, C, rho, theta) are checked against pyproj in tests/test_demo_js.py
// and at every pixel of five fires in demo/checks/run_checks.py. NAD83 and
// WGS84 are taken as the same datum, as the map files' corners were
// (pyproj's EPSG:5070 to EPSG:4326).

const A = 6378137.0;
const F = 1 / 298.257222101;
const E2 = 2 * F - F * F;
const E = Math.sqrt(E2);
const rad = (d) => (d * Math.PI) / 180;
const deg = (r) => (r * 180) / Math.PI;
const LON0 = rad(-96);

function q(phi) {
  const s = Math.sin(phi);
  return (1 - E2) * (s / (1 - E2 * s * s) - (1 / (2 * E)) * Math.log((1 - E * s) / (1 + E * s)));
}

function m(phi) {
  const s = Math.sin(phi);
  return Math.cos(phi) / Math.sqrt(1 - E2 * s * s);
}

const M1 = m(rad(29.5));
const M2 = m(rad(45.5));
const Q1 = q(rad(29.5));
const Q2 = q(rad(45.5));
const N = (M1 * M1 - M2 * M2) / (Q2 - Q1);
const C = M1 * M1 + N * Q1;
const RHO0 = (A * Math.sqrt(C - N * q(rad(23)))) / N;

export const rhoOf = (latDeg) => (A * Math.sqrt(C - N * q(rad(latDeg)))) / N;
export const thetaOf = (lonDeg) => N * (rad(lonDeg) - LON0);

export function albersForward(lon, lat) {
  const r = rhoOf(lat);
  const t = thetaOf(lon);
  return [r * Math.sin(t), RHO0 - r * Math.cos(t)];
}

// Web Mercator (EPSG:3857), the sphere of radius A.
export const mercX = (lon) => A * rad(lon);
export const mercY = (lat) => A * Math.log(Math.tan(Math.PI / 4 + rad(lat) / 2));
export const lonOfMercX = (x) => deg(x / A);
export const latOfMercY = (y) => deg(2 * Math.atan(Math.exp(y / A)) - Math.PI / 2);

// The original-grid pixel under a longitude and latitude, or null outside.
export function sourceCell(meta, lon, lat) {
  const [x, y] = albersForward(lon, lat);
  const px = meta.pixel_size_m;
  const col = Math.floor((x - meta.albers_upper_left[0]) / px);
  const row = Math.floor((meta.albers_upper_left[1] - y) / px);
  if (col < 0 || row < 0 || col >= meta.width || row >= meta.height) return null;
  return { row, col };
}

// The Web Mercator grid of one fire and, for each of its pixels, the original
// pixel whose area holds that pixel's centre (-1 outside the window). The
// grid covers the window's exact Web Mercator bounds (merc_bounds, from every
// pixel corner on the window's edge) or, without them, its four corners.
// Pixel size: 30 m on the ground at the window's middle latitude. Albers is
// separable here: rho depends on the row only and theta on the column only.
export function buildIndex(meta) {
  const [ulx, uly] = meta.albers_upper_left;
  const W = meta.width;
  const H = meta.height;
  const px = meta.pixel_size_m;
  let X0, Y0, X1, Y1;
  if (meta.merc_bounds) {
    [X0, Y0, X1, Y1] = meta.merc_bounds;
  } else {
    const cs = Object.values(meta.corners_wgs84);
    X0 = Math.min(...cs.map((c) => mercX(c[0])));
    X1 = Math.max(...cs.map((c) => mercX(c[0])));
    Y0 = Math.min(...cs.map((c) => mercY(c[1])));
    Y1 = Math.max(...cs.map((c) => mercY(c[1])));
  }
  const latMid = (latOfMercY(Y0) + latOfMercY(Y1)) / 2;
  const s = px / Math.cos(rad(latMid));
  const w = Math.ceil((X1 - X0) / s);
  const h = Math.ceil((Y1 - Y0) / s);
  X1 = X0 + w * s;
  Y0 = Y1 - h * s;
  const sinT = new Float64Array(w);
  const cosT = new Float64Array(w);
  for (let i = 0; i < w; i++) {
    const t = thetaOf(lonOfMercX(X0 + (i + 0.5) * s));
    sinT[i] = Math.sin(t);
    cosT[i] = Math.cos(t);
  }
  const index = new Int32Array(w * h);
  for (let j = 0; j < h; j++) {
    const r = rhoOf(latOfMercY(Y1 - (j + 0.5) * s));
    const base = j * w;
    for (let i = 0; i < w; i++) {
      const col = Math.floor((r * sinT[i] - ulx) / px);
      const row = Math.floor((uly - (RHO0 - r * cosT[i])) / px);
      index[base + i] = col >= 0 && col < W && row >= 0 && row < H ? row * W + col : -1;
    }
  }
  const west = lonOfMercX(X0);
  const east = lonOfMercX(X1);
  const north = latOfMercY(Y1);
  const south = latOfMercY(Y0);
  return {
    width: w, height: h, index, mercBox: [X0, Y0, X1, Y1],
    coordinates: [[west, north], [east, north], [east, south], [west, south]],
  };
}

// Pixels (RGBA packed as 32-bit words) taken through the index; 0 (fully
// transparent) where the index is -1.
export function gather(src32, index) {
  const out = new Uint32Array(index.length);
  for (let i = 0; i < index.length; i++) {
    const k = index[i];
    out[i] = k >= 0 ? src32[k] : 0;
  }
  return out;
}
