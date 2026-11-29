// The demo page: one fire at a time, its files loaded only when it is
// chosen. Every sentence on the page comes from text.json. The browser
// computes no metric: the counter is looked up in each fire's counter.json,
// computed in Python (demo/build_demo_data.py).
import * as maplibregl from "../vendor/maplibre-gl-6.18.0/maplibre-gl.mjs";
import * as geo from "./geo.mjs";
import * as L from "./layers.mjs";

const TERRARIUM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png";
const USGS_IMAGERY = "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}";
const LAYERS = ["rank", "display", "severity", "disagreement"];
const OUTLINE = "#333333";
const EXAGGERATION = 1.5;
const BIG_FIRE_BYTES = 8e6;

const T = await (await fetch("text.json")).json();
const INDEX = await (await fetch("data/fires.json")).json();
const tget = (path) => path.split(".").reduce((o, k) => (o == null ? o : o[k]), T);
const fill = (s, vars) => s.replace(/\{(\w+)\}/g, (_, k) => vars[k]);
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

document.title = T.page_title;
document.querySelectorAll("[data-t]").forEach((el) => { el.textContent = tget(el.dataset.t); });

// ------------------------------------------------------------------ state and the URL
const state = { fire: INDEX.default_fire, layer: "rank", version: "default", budget: 20, highlight: false, points: false,
  swipe: false, right: "severity", split: 50, threeD: false, bg: "terrain", opacity: 1, view: null };
(function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  const flag = (k) => h.has(k) && (state[k === "3d" ? "threeD" : k] = h.get(k) === "1");
  if (INDEX.fires.some((f) => f.slug === h.get("fire"))) state.fire = h.get("fire");
  if (LAYERS.includes(h.get("layer"))) state.layer = h.get("layer");
  if (LAYERS.includes(h.get("right"))) state.right = h.get("right");
  if (["default", "frozen"].includes(h.get("version"))) state.version = h.get("version");
  if (["terrain", "satellite"].includes(h.get("bg"))) state.bg = h.get("bg");
  const b = parseInt(h.get("budget"), 10);
  if (b >= 5 && b <= 50) state.budget = b;
  const sp = parseFloat(h.get("split"));
  if (sp >= 5 && sp <= 95) state.split = sp;
  const op = parseFloat(h.get("opacity"));
  if (op >= 0.2 && op <= 1) state.opacity = op;
  ["highlight", "points", "swipe", "3d"].forEach(flag);
  if (h.get("view")) state.view = h.get("view").split(",").map(Number);
})();
function writeHash() {
  const p = new URLSearchParams({ fire: state.fire, layer: state.layer, version: state.version, budget: state.budget,
    highlight: +state.highlight, points: +state.points, swipe: +state.swipe, right: state.right, split: state.split,
    "3d": +state.threeD, bg: state.bg, opacity: state.opacity });
  history.replaceState(null, "", "#" + p.toString());
}

// ------------------------------------------------------------------ maps
function style() {
  const dem = { type: "raster-dem", tiles: [TERRARIUM], tileSize: 256, encoding: "terrarium", maxzoom: 15, attribution: T.attribution.terrain };
  return {
    version: 8,
    sources: { "dem-shade": dem, "dem-terrain": { ...dem },
      satellite: { type: "raster", tiles: [USGS_IMAGERY], tileSize: 256, maxzoom: 16, attribution: T.attribution.satellite } },
    layers: [
      { id: "bg", type: "background", paint: { "background-color": "#efeee9" } },
      { id: "satellite", type: "raster", source: "satellite", layout: { visibility: "none" } },
      { id: "shade", type: "hillshade", source: "dem-shade",
        paint: { "hillshade-exaggeration": 0.45, "hillshade-shadow-color": "#6f6f6f", "hillshade-highlight-color": "#ffffff",
                 "hillshade-accent-color": "#8f8f8f" } },
    ],
  };
}
// Each map's style-load promise is made with the map, so a later wait never
// misses the one "load" event (map.loaded() is false whenever tiles load).
const styleLoaded = new WeakMap();
function makeMap(container, interactive) {
  const map = new maplibregl.Map({ container, style: style(), center: [-120, 37.5], zoom: 6, interactive, maxPitch: 75,
    fadeDuration: 0, attributionControl: interactive ? { compact: true, customAttribution: T.attribution.data } : false });
  styleLoaded.set(map, new Promise((ok) => map.once("load", ok)));
  return map;
}
const mapA = makeMap("map-a", true);
mapA.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "top-right");
mapA.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-right");
let mapB = null;
const loaded = (map) => styleLoaded.get(map);

// ------------------------------------------------------------------ one fire's files
let F = null;
const timings = {};

async function fetchOk(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r;
}
const getJSON = async (url) => (await fetchOk(url)).json();
async function rgbaOf(url) {
  const bmp = await createImageBitmap(await (await fetchOk(url)).blob(), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
  const c = new OffscreenCanvas(bmp.width, bmp.height);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  const out = { w: bmp.width, h: bmp.height, data: ctx.getImageData(0, 0, bmp.width, bmp.height).data };
  bmp.close();
  return out;
}
function greyOf(img, missing) {        // grey value where alpha > 0, else `missing`
  const n = img.w * img.h;
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = img.data[4 * i + 3] ? img.data[4 * i] : missing;
  return out;
}
async function inputsOf(url, meta) {
  let buf = await (await fetchOk(url)).arrayBuffer();
  const b = new Uint8Array(buf, 0, 2);
  if (b[0] === 0x1f && b[1] === 0x8b) {
    buf = await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  }
  const n = meta.width * meta.height;
  const types = { "<u1": Uint8Array, "<u2": Uint16Array, "<i2": Int16Array };
  const out = {};
  let at = 0;
  for (const name of meta.hover_layout.order) {
    const Ty = types[meta.hover_layout.fields[name].dtype];
    out[name] = new Ty(buf, at, n);
    at += n * Ty.BYTES_PER_ELEMENT;
  }
  if (at !== buf.byteLength) throw new Error("the hover file's size does not match its layout");
  return out;
}
function sameGrid(meta, img, what) {
  if (img.w !== meta.width || img.h !== meta.height) throw new Error(`${what} is not on the fire's grid`);
  return img;
}
async function loadVersion(fire, v) {
  if (fire.rank[v]) return;
  const base = `data/${fire.slug}/`;
  const [rank, display, score] = await Promise.all([rgbaOf(`${base}rank_${v}.png`), rgbaOf(`${base}display_${v}.png`), rgbaOf(`${base}score_${v}.png`)]);
  fire.rank[v] = greyOf(sameGrid(fire.meta, rank, "rank"), 0);
  fire.display[v] = sameGrid(fire.meta, display, "display").data;
  fire.score[v] = greyOf(sameGrid(fire.meta, score, "score"), 255);
}
async function loadFire(slug) {
  const t0 = performance.now();
  const base = `data/${slug}/`;
  const meta = await getJSON(`${base}fire.json`);
  const [counter, outline, points, reason, severity, disagreement] = await Promise.all([
    getJSON(`${base}counter.json`), getJSON(`${base}outline.geojson`), getJSON(`${base}points.geojson`),
    rgbaOf(`${base}reason.png`), rgbaOf(`${base}severity.png`), rgbaOf(`${base}disagreement.png`)]);
  // the hover file loads on the first hover or tap (ensureInputs), not here (Christian, Nov 29)
  const fire = { slug, meta, counter, outline, points, inputs: null, inputsPromise: null, rank: {}, display: {}, score: {},
    reason: greyOf(sameGrid(meta, reason, "reason"), 255), severity: sameGrid(meta, severity, "severity").data,
    disagreement: greyOf(sameGrid(meta, disagreement, "disagreement"), 128),
    ramp: L.makeRamp(meta.colour_scale.colours) };
  await loadVersion(fire, "default");
  const t1 = performance.now();
  fire.idx = geo.buildIndex(meta);
  timings[slug] = { load_ms: Math.round(t1 - t0), index_ms: Math.round(performance.now() - t1) };
  return fire;
}

function ensureInputs(fire) {
  if (!fire.inputsPromise) {
    const t0 = performance.now();
    fire.inputsPromise = inputsOf(`data/${fire.slug}/inputs.bin.gz`, fire.meta).then((inputs) => {
      fire.inputs = inputs;
      timings[fire.slug].hover_file_ms = Math.round(performance.now() - t0);
      return inputs;
    });
  }
  return fire.inputsPromise;
}

// ------------------------------------------------------------------ drawing
const versionOf = () => (F && F.meta.sample === "training" ? state.version : "default");
function paint(map, layer) {
  const t0 = performance.now();
  const v = versionOf();
  const rgba = L.compose({ layer, ramp: F.ramp, reason: F.reason, rank: F.rank[v], display: F.display[v], severity: F.severity,
    disagreement: F.disagreement, highlight: state.highlight ? state.budget : null, grey: F.meta.colour_scale.not_assessed });
  const out = geo.gather(new Uint32Array(rgba.buffer), F.idx.index);
  const img = new ImageData(new Uint8ClampedArray(out.buffer), F.idx.width, F.idx.height);
  map.getSource("fire").updateImage({ image: img, coordinates: F.idx.coordinates });
  if (map === mapA) F.shown = img;
  (timings[F.slug].paint_ms ||= []).push(Math.round(performance.now() - t0));
}
function paintAll() {
  if (!F) return;
  paint(mapA, state.layer);
  if (mapB && state.swipe && mapB.getSource("fire")) paint(mapB, state.right);
}
function attach(map) {
  for (const id of ["points-slow", "points-not", "outline", "fire"]) if (map.getLayer(id)) map.removeLayer(id);
  for (const id of ["points", "outline", "fire"]) if (map.getSource(id)) map.removeSource(id);
  map.addSource("fire", { type: "image", coordinates: F.idx.coordinates });
  map.addLayer({ id: "fire", type: "raster", source: "fire",
    paint: { "raster-opacity": state.opacity, "raster-resampling": "nearest", "raster-fade-duration": 0 } });
  map.addSource("outline", { type: "geojson", data: F.outline });
  map.addLayer({ id: "outline", type: "line", source: "outline", paint: { "line-color": OUTLINE, "line-width": 1.6 } });
  map.addSource("points", { type: "geojson", data: F.points });
  const radius = ["interpolate", ["linear"], ["zoom"], 8, 1.2, 11, 2, 13, 3.5, 15, 6];
  const vis = state.points ? "visible" : "none";
  map.addLayer({ id: "points-not", type: "circle", source: "points", layout: { visibility: vis },
    filter: ["all", ["==", ["get", "labeled"], true], ["==", ["get", "slow"], 0]],
    paint: { "circle-radius": radius, "circle-color": "#ffffff", "circle-stroke-color": OUTLINE, "circle-stroke-width": 1.3 } });
  map.addLayer({ id: "points-slow", type: "circle", source: "points", layout: { visibility: vis },
    filter: ["all", ["==", ["get", "labeled"], true], ["==", ["get", "slow"], 1]],
    paint: { "circle-radius": radius, "circle-color": darkEnd(), "circle-stroke-color": "#ffffff", "circle-stroke-width": 1.3 } });
}
const darkEnd = () => F.meta.colour_scale.colours[F.meta.colour_scale.colours.length - 1];
function applyBackground(map) {
  map.setLayoutProperty("satellite", "visibility", state.bg === "satellite" ? "visible" : "none");
  map.setLayoutProperty("shade", "visibility", state.bg === "terrain" ? "visible" : "none");
}
function apply3D(map) { map.setTerrain(state.threeD ? { source: "dem-terrain", exaggeration: EXAGGERATION } : null); }
function applyPoints(map) {
  for (const id of ["points-slow", "points-not"]) if (map.getLayer(id)) map.setLayoutProperty(id, "visibility", state.points ? "visible" : "none");
}
function applyOpacity(map) { if (map.getLayer("fire")) map.setPaintProperty("fire", "raster-opacity", state.opacity); }

// ------------------------------------------------------------------ legend, counter, facts
function rampBar(colours) {
  return `<div class="bar" style="background:linear-gradient(to right, ${colours.join(", ")})"></div>`;
}
function legendFor(layer) {
  const cs = F.meta.colour_scale.colours;
  const ramp = F.ramp;
  const hex = (c) => `rgb(${c.join(",")})`;
  const sw = (c, label) => `<div class="row"><span class="sw" style="background:${c}"></span>${esc(label)}</div>`;
  let h = `<div><strong>${esc(T.layers[layer].name)}</strong></div>`;
  if (layer === "rank") {
    h += rampBar(cs) + `<div class="ends"><span>${esc(T.layers.rank.legend_low)}</span><span>${esc(T.layers.rank.legend_high)}</span></div>`;
  } else if (layer === "display") {
    h += rampBar(cs) + `<div class="ends"><span>${esc(T.layers.display.legend_low)}</span><span>${esc(T.layers.display.legend_high)}</span></div>`
       + `<div>${esc(T.layers.display.legend)}</div>`;
  } else if (layer === "severity") {
    h += Object.entries(F.meta.severity_colours).map(([k, c]) => sw(c, `${k}: ${T.layers.severity.classes[k]}`)).join("");
  } else {
    const grad = (a, b) => `linear-gradient(to right, ${hex(ramp(a))}, ${hex(ramp(b))})`;
    h += sw(grad(0.65, 1), T.layers.disagreement.higher) + sw(grad(0.35, 0), T.layers.disagreement.lower)
       + sw(`rgba(${L.INSIDE_BAND.slice(0, 3).join(",")},${L.INSIDE_BAND[3] / 255})`, T.layers.disagreement.inside)
       + (F.meta.sample === "training" ? `<div>${esc(T.layers.disagreement.from_default)}</div>` : "");
  }
  return h;
}
function renderLegend() {
  if (!F) return;
  const na = F.meta.colour_scale.not_assessed;
  let h = state.swipe ? `<div class="side">${esc(T.swipe.left)}</div>${legendFor(state.layer)}<div class="side">${esc(T.swipe.right)}</div>${legendFor(state.right)}`
                      : legendFor(state.layer);
  if (state.highlight) h += `<div>${esc(fill(T.budget.legend_faded, { x: state.budget }))}</div>`;
  h += `<div class="row"><span class="sw" style="background:${na}"></span>${esc(T.not_assessed)}</div>`;
  h += `<div class="row"><span class="ln"></span>${esc(T.perimeter)}</div>`;
  if (state.points) {
    h += `<div class="row"><span class="dot" style="background:${darkEnd()};border:1.3px solid #fff;box-shadow:0 0 0 1px ${OUTLINE}"></span>${esc(T.points.slow)}</div>`;
    h += `<div class="row"><span class="dot" style="background:#fff;border:1.3px solid ${OUTLINE}"></span>${esc(T.points.not_slow)}</div>`;
  }
  $("legend").innerHTML = h;
}
function renderCounter() {
  $("budget-out").textContent = fill(T.budget.value, { x: state.budget });
  if (!F) return;
  const c = L.counterAt(F.counter, state.budget);
  $("counter").innerHTML = `<div class="t">${esc(T.counter.title)}</div>` + (c === null
    ? `<div class="none">${esc(T.counter.no_slow)}</div>`
    : `<div>${esc(T.counter.model)}</div><div class="v">${L.percent(c.model)}</div><div>${esc(T.counter.severity)}</div><div class="v">${L.percent(c.severity)}</div>`);
  $("training-note").hidden = F.meta.sample !== "training";
}
function fmtValue(k, v) {
  if (v === null || v === undefined) return "";
  if (k === "sample") return T.panel.sample_values[v] || v;
  if (k === "veg_group") return T.panel.veg_values[v] || v;
  if (typeof v === "number") return Number.isInteger(v) && k !== "ignition_year" ? v.toLocaleString("en-US") : (Number.isInteger(v) ? String(v) : v.toFixed(4));
  return v;
}
function renderFacts() {
  const m = F.meta;
  const row = Object.entries(m.fire_row).map(([k, v]) => `<dt>${esc(T.panel.fields[k] || k)}</dt><dd>${esc(fmtValue(k, v))}</dd>`).join("");
  $("facts").innerHTML = `<h2>${esc(m.fire_name)}</h2><dl>`
    + `<dt>${esc(T.panel.year)}</dt><dd>${m.ignition_year}</dd>`
    + `<dt>${esc(T.panel.veg)}</dt><dd>${esc(T.panel.veg_values[m.veg_group])}</dd>`
    + `<dt>${esc(T.panel.acres)}</dt><dd>${Number(m.acres).toLocaleString("en-US")}</dd>`
    + `<dt>${esc(T.panel.sample)}</dt><dd>${esc(T.panel.sample_values[m.sample])}</dd>`
    + `<dt>${esc(T.panel.share_assessed)}</dt><dd>${L.percent(m.share_predicted)}</dd></dl>`
    + `<details><summary>${esc(T.panel.row_title)}</summary><dl>${row}</dl></details>`;
}
function renderVersionControls() {
  const training = F && F.meta.sample === "training";
  document.querySelectorAll('input[name="version"]').forEach((r) => { r.disabled = !training; r.checked = r.value === versionOf(); });
  $("version-external").hidden = training;
  $("version-banner").hidden = !(training && state.version === "frozen");
  $("frozen-note").hidden = !(training && state.version === "frozen");
}

// ------------------------------------------------------------------ hover readout
function readout(lng, lat) {
  if (!F) return null;
  const cell = geo.sourceCell(F.meta, lng, lat);
  if (!cell) return { where: "outside" };
  const k = cell.row * F.meta.width + cell.col;
  const code = F.reason[k];
  if (code === 255) return { where: "outside", ...cell };
  if (code !== 0) return { where: "not_assessed", reason: code, ...cell };
  if (!F.inputs) return { where: "loading", ...cell };
  const v = versionOf();
  const i = F.inputs;
  return { where: "predicted", ...cell, rank: F.rank[v][k], score: F.score[v][k], severity: i.severity_class[k],
    elevation: i.elevation_m[k], slope: i.slope_deg[k], northness: i.northness[k], dist: i.dist_to_edge_m[k], ndvi: i.baseline_ndvi[k] };
}
function formatted(r) {
  if (!r || r.where !== "predicted") return null;
  return { rank: fill(T.hover.rank_value, { x: r.rank }), score: (r.score / 100).toFixed(2),
    severity: `${r.severity}: ${T.layers.severity.classes[r.severity]}`, elevation: `${r.elevation} ${T.hover.metres}`,
    slope: `${r.slope}${T.hover.degrees}`, northness: (r.northness / 10000).toFixed(2), dist: `${r.dist} ${T.hover.metres}`,
    ndvi: (r.ndvi / 10000).toFixed(2) };
}
function showReadout(r) {
  const body = $("hover-body");
  if (!r) { body.innerHTML = `<p>${esc(T.hover.prompt)}</p>`; return; }
  if (r.where === "outside") { body.innerHTML = `<p>${esc(T.hover.outside)}</p>`; return; }
  if (r.where === "loading") { body.innerHTML = `<p>${esc(T.hover.loading)}</p>`; return; }
  if (r.where === "not_assessed") {
    body.innerHTML = `<p><strong>${esc(T.hover.not_assessed)}</strong></p><p>${esc(T.hover.why)}: ${esc(T.reasons[r.reason])}</p>`;
    return;
  }
  const f = formatted(r);
  body.innerHTML = "<dl>" + ["rank", "score", "severity", "elevation", "slope", "northness", "dist", "ndvi"]
    .map((k) => `<dt>${esc(T.hover[k])}</dt><dd>${esc(f[k])}</dd>`).join("") + "</dl>";
}
let hoverFrame = 0;
let lastPoint = null;
function pointAt(lng, lat) {
  lastPoint = [lng, lat];
  if (F && !F.inputs) {
    const fire = F;
    ensureInputs(fire).then(() => { if (F === fire && lastPoint) showReadout(readout(...lastPoint)); })
      .catch((err) => { window.demo.error = String(err); });
  }
  showReadout(readout(lng, lat));
}
mapA.on("mousemove", (e) => {
  cancelAnimationFrame(hoverFrame);
  hoverFrame = requestAnimationFrame(() => pointAt(e.lngLat.lng, e.lngLat.lat));
});
mapA.on("click", (e) => pointAt(e.lngLat.lng, e.lngLat.lat));

// ------------------------------------------------------------------ swipe
const wrap = $("map-wrap");
const divider = $("divider");
function placeDivider() {
  const x = (state.split / 100) * wrap.clientWidth;
  $("map-b").style.clipPath = `inset(0 0 0 ${x}px)`;
  divider.style.left = `${x}px`;
  divider.setAttribute("aria-valuenow", String(Math.round(state.split)));
  divider.setAttribute("aria-label", T.swipe.divider);
}
function syncB() {
  if (!mapB) return;
  mapB.jumpTo({ center: mapA.getCenter(), zoom: mapA.getZoom(), bearing: mapA.getBearing(), pitch: mapA.getPitch() });
}
async function setSwipe(on) {
  state.swipe = on;
  $("map-b").hidden = !on;
  divider.hidden = !on;
  $("swipe-opts").hidden = !on;
  if (on && !mapB) {
    mapB = makeMap("map-b", false);
    await loaded(mapB);
    applyBackground(mapB);
    apply3D(mapB);
  }
  if (on && F) {
    mapB.resize();
    syncB();
    if (mapB.getSource("fire") === undefined || mapB.__fire !== F.slug) { attach(mapB); mapB.__fire = F.slug; }
    paint(mapB, state.right);
  }
  placeDivider();
  renderLegend();
}
mapA.on("move", syncB);
divider.addEventListener("pointerdown", (e) => {
  divider.setPointerCapture(e.pointerId);
  const move = (ev) => {
    const r = wrap.getBoundingClientRect();
    state.split = Math.min(95, Math.max(5, ((ev.clientX - r.left) / r.width) * 100));
    placeDivider();
  };
  const up = () => { divider.removeEventListener("pointermove", move); divider.removeEventListener("pointerup", up); writeHash(); };
  divider.addEventListener("pointermove", move);
  divider.addEventListener("pointerup", up);
});
divider.addEventListener("keydown", (e) => {
  const step = e.shiftKey ? 10 : 2;
  if (e.key === "ArrowLeft") state.split = Math.max(5, state.split - step);
  else if (e.key === "ArrowRight") state.split = Math.min(95, state.split + step);
  else return;
  e.preventDefault();
  placeDivider();
  writeHash();
});
window.addEventListener("resize", placeDivider);

// ------------------------------------------------------------------ choosing a fire
const status = $("status");
async function chooseFire(slug) {
  state.fire = slug;
  const entry = INDEX.fires.find((f) => f.slug === slug);
  status.hidden = false;
  status.textContent = T.loading + (entry.download_bytes.on_choosing > BIG_FIRE_BYTES ? ` ${T.big_fire}` : "");
  window.demo.ready = false;
  try {
    const fire = await loadFire(slug);
    if (state.version === "frozen" && fire.meta.sample === "training") await loadVersion(fire, "frozen");
    F = fire;
  } catch (err) {
    status.textContent = T.load_error;
    window.demo.error = String(err);
    return;
  }
  await loaded(mapA);
  attach(mapA);
  paint(mapA, state.layer);
  const cs = Object.values(F.meta.corners_wgs84);
  const lons = cs.map((c) => c[0]);
  const lats = cs.map((c) => c[1]);
  mapA.fitBounds([[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]], { padding: 30, duration: 0 });
  if (state.view) {
    const [lng, lat, zoom, pitch = 0, bearing = 0] = state.view;
    mapA.jumpTo({ center: [lng, lat], zoom, pitch, bearing });
  }
  if (state.threeD && !state.view) mapA.jumpTo({ pitch: 60 });
  if (mapB && state.swipe) { attach(mapB); mapB.__fire = F.slug; syncB(); paint(mapB, state.right); }
  renderLegend();
  renderCounter();
  renderFacts();
  renderVersionControls();
  showReadout(null);
  status.hidden = true;
  writeHash();
  const done = () => {
    if (window.demo.ready || state.fire !== slug) return;
    window.demo.ready = true;
    timings[slug].ready_ms = Math.round(performance.now() - window.demo.chosenAt);
  };
  mapA.once("idle", done);
  mapA.triggerRepaint();
  const poll = setInterval(() => { if (state.fire !== slug || window.demo.ready) clearInterval(poll); else if (mapA.loaded()) done(); }, 500);
}

// ------------------------------------------------------------------ controls
function initControls() {
  const sel = $("fire");
  for (const [sample, label] of [["external", T.picker.external_group], ["training", T.picker.training_group]]) {
    const g = document.createElement("optgroup");
    g.label = label;
    for (const f of INDEX.fires.filter((x) => x.sample === sample)) {
      const o = document.createElement("option");
      o.value = f.slug;
      o.textContent = `${f.fire_name} (${f.ignition_year})`;
      g.appendChild(o);
    }
    sel.appendChild(g);
  }
  sel.value = state.fire;
  sel.addEventListener("change", () => { window.demo.chosenAt = performance.now(); chooseFire(sel.value); });
  document.querySelectorAll('input[name="layer"]').forEach((r) => {
    r.checked = r.value === state.layer;
    r.addEventListener("change", () => { state.layer = r.value; paintAll(); renderLegend(); writeHash(); });
  });
  const right = $("swipe-right");
  for (const l of LAYERS) {
    const o = document.createElement("option");
    o.value = l;
    o.textContent = T.layers[l].name;
    right.appendChild(o);
  }
  right.value = state.right;
  right.addEventListener("change", () => { state.right = right.value; if (mapB && F) paint(mapB, state.right); renderLegend(); writeHash(); });
  const budget = $("budget");
  budget.value = state.budget;
  let frame = 0;
  budget.addEventListener("input", () => {
    state.budget = parseInt(budget.value, 10);
    renderCounter();
    cancelAnimationFrame(frame);
    if (state.highlight) { frame = requestAnimationFrame(paintAll); renderLegend(); }
  });
  budget.addEventListener("change", writeHash);
  const hl = $("highlight");
  hl.checked = state.highlight;
  hl.addEventListener("change", () => { state.highlight = hl.checked; paintAll(); renderLegend(); writeHash(); });
  const pts = $("points");
  pts.checked = state.points;
  pts.addEventListener("change", () => { state.points = pts.checked; applyPoints(mapA); if (mapB) applyPoints(mapB); renderLegend(); writeHash(); });
  const sw = $("swipe");
  sw.checked = state.swipe;
  sw.addEventListener("change", () => { setSwipe(sw.checked); writeHash(); });
  const td = $("three-d");
  td.checked = state.threeD;
  td.addEventListener("change", () => {
    state.threeD = td.checked;
    apply3D(mapA);
    if (mapB) apply3D(mapB);
    mapA.easeTo({ pitch: state.threeD ? 60 : 0, duration: matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 600 });
    writeHash();
  });
  const op = $("opacity");
  op.value = state.opacity;
  op.addEventListener("input", () => { state.opacity = parseFloat(op.value); applyOpacity(mapA); if (mapB) applyOpacity(mapB); });
  op.addEventListener("change", writeHash);
  document.querySelectorAll('input[name="bg"]').forEach((r) => {
    r.checked = r.value === state.bg;
    r.addEventListener("change", () => { state.bg = r.value; applyBackground(mapA); if (mapB) applyBackground(mapB); writeHash(); });
  });
  document.querySelectorAll('input[name="version"]').forEach((r) => {
    r.addEventListener("change", async () => {
      state.version = r.value;
      if (F && F.meta.sample === "training") await loadVersion(F, state.version);
      paintAll();
      renderVersionControls();
      writeHash();
    });
  });
  $("how-list").innerHTML = T.how_to_read.items.map((s) => `<li>${esc(s)}</li>`).join("");
  $("credits").innerHTML = [T.attribution.data, T.attribution.terrain, T.attribution.satellite, T.attribution.reference]
    .map((s) => `<p>${esc(s)}</p>`).join("");
}

// ------------------------------------------------------------------ hooks for the checks (demo/checks/)
window.demo = {
  ready: false, chosenAt: performance.now(), timings, state,
  inputsLoaded: () => !!(F && F.inputs),
  async probe(points) {        // as a first hover: loads the hover file, then reads each point
    await ensureInputs(F);
    return points.map(([lng, lat]) => {
      const r = readout(lng, lat);
      return { ...r, text: formatted(r), reason_text: r && r.where === "not_assessed" ? T.reasons[r.reason] : null };
    });
  },
  shownAt(lng, lat) {        // the RGBA drawn on the left map at a point, from the resampled image
    const [X0, , X1, Y1] = F.idx.mercBox;
    const s = (X1 - X0) / F.idx.width;
    const i = Math.floor((geo.mercX(lng) - X0) / s);
    const j = Math.floor((Y1 - geo.mercY(lat)) / s);
    if (i < 0 || j < 0 || i >= F.idx.width || j >= F.idx.height) return null;
    const o = (j * F.idx.width + i) * 4;
    return { i, j, source: F.idx.index[j * F.idx.width + i], rgba: Array.from(F.shown.data.slice(o, o + 4)) };
  },
  indexDigest() {            // the resampling index, for the placement check
    let h = 2166136261;
    for (const v of F.idx.index) { h ^= v + 1; h = Math.imul(h, 16777619) >>> 0; }
    return { width: F.idx.width, height: F.idx.height, mercBox: F.idx.mercBox, fnv1a: h, inside: F.idx.index.reduce((a, v) => a + (v >= 0), 0) };
  },
  memory: () => (performance.memory ? { used_mb: Math.round(performance.memory.usedJSHeapSize / 1e6) } : null),
  idle: () => Promise.all([mapA, ...(mapB && state.swipe ? [mapB] : [])].map((m) => new Promise((ok) => {
    if (m.loaded() && m.areTilesLoaded() && !m.isMoving()) ok(); else m.once("idle", ok);
  }))),
  indexBase64() {
    const b = new Uint8Array(F.idx.index.buffer);
    let s = "";
    for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode.apply(null, b.subarray(i, i + 0x8000));
    return btoa(s);
  },
  async repaintTimes(budgets) {        // the slider with the highlight on: paint time per step
    const out = [];
    state.highlight = true;
    for (const b of budgets) { state.budget = b; const t = performance.now(); paintAll(); out.push(Math.round(performance.now() - t)); }
    return out;
  },
};

initControls();
await loaded(mapA);
// The credits are also in the panel's footer, so the map's attribution starts folded (its (i) button opens it).
mapA.getContainer().querySelectorAll(".maplibregl-compact-show").forEach((el) => el.classList.remove("maplibregl-compact-show"));
applyBackground(mapA);
apply3D(mapA);
if (state.swipe) await setSwipe(true);
await chooseFire(state.fire);
