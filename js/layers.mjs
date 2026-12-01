// Colours of the demo page's layers and the counter lookup. Display only:
// the browser computes no metric. Every colour is the chosen colour ramp (the
// maps' colour scale, read from each fire's files) or the not-assessed grey.

export function hexRgb(h) {
  const s = h.replace("#", "");
  return [0, 2, 4].map((i) => parseInt(s.slice(i, i + 2), 16));
}

// Linear between evenly spaced stops in sRGB, channels rounded half up, as
// analysis/risk_maps.ramp_rgb. Position 0 is the pale end, 1 the dark end.
export function makeRamp(colours) {
  const stops = colours.map(hexRgb);
  const n = stops.length - 1;
  return (t) => {
    const pos = Math.min(1, Math.max(0, t)) * n;
    const k = Math.min(Math.floor(pos), n - 1);
    const f = pos - k;
    return [0, 1, 2].map((i) => Math.floor(stops[k][i] + f * (stops[k + 1][i] - stops[k][i]) + 0.5));
  };
}

// Rank value v (1 to 100: the pixel is in the fire's top v%): dark = highest.
export const rankColour = (ramp, v) => ramp((100 - v) / 99);

// Disagreement grey g = 128 + 100 d: inside the severity band (d = 0) is not
// coloured; model higher (d > 0) runs over the ramp's dark third, from 0.65
// to 1; model lower (d < 0) over its pale third, from 0.35 down to 0. The
// middle third is left out so the two sides never share a colour.
export function disagreementColour(ramp, g) {
  const d = (g - 128) / 100;
  if (d === 0) return null;
  return ramp(d > 0 ? 0.65 + 0.35 * d : 0.35 + 0.35 * d);
}

const OUTSIDE = 255;
export const DIM_ALPHA = 64;
// Inside the severity band, the disagreement layer shows a white wash, so it
// is not read as the not-assessed grey through the shaded terrain.
export const INSIDE_BAND = [255, 255, 255, 200];

// One layer's RGBA on the original grid. reason: the reason code per pixel
// (0 predicted, 1 to 16 not assessed, 255 outside); rank, disagreement: grey
// values; display, severity: RGBA. Not-assessed land is always grey; with a
// highlight X, predicted pixels outside the top X% are dimmed.
export function compose({ layer, ramp, reason, rank, display, severity, disagreement, highlight = null, grey, dimAlpha = DIM_ALPHA }) {
  const n = reason.length;
  const out = new Uint8ClampedArray(n * 4);
  const g = hexRgb(grey);
  const lut = new Uint8ClampedArray(256 * 4);
  if (layer === "rank" || layer === "disagreement") {
    for (let v = 0; v < 256; v++) {
      const c = layer === "rank" ? (v >= 1 && v <= 100 ? rankColour(ramp, v) : null) : disagreementColour(ramp, v);
      if (c) lut.set([...c, 255], v * 4);
      else if (layer === "disagreement") lut.set(INSIDE_BAND, v * 4);
    }
  }
  for (let i = 0; i < n; i++) {
    const code = reason[i];
    const o = i * 4;
    if (code === OUTSIDE) continue;
    if (code !== 0) {
      out[o] = g[0]; out[o + 1] = g[1]; out[o + 2] = g[2]; out[o + 3] = 255;
      continue;
    }
    if (layer === "rank") {
      const v = rank[i] * 4;
      out[o] = lut[v]; out[o + 1] = lut[v + 1]; out[o + 2] = lut[v + 2]; out[o + 3] = lut[v + 3];
    } else if (layer === "disagreement") {
      const v = disagreement[i] * 4;
      out[o] = lut[v]; out[o + 1] = lut[v + 1]; out[o + 2] = lut[v + 2]; out[o + 3] = lut[v + 3];
    } else {
      const src = layer === "display" ? display : severity;
      out[o] = src[o]; out[o + 1] = src[o + 1]; out[o + 2] = src[o + 2]; out[o + 3] = src[o + 3];
    }
    if (highlight !== null && rank[i] > highlight && out[o + 3] > 0) out[o + 3] = dimAlpha;
  }
  return out;
}

// The counter's values at a budget, or null where no slow points were sampled.
export function counterAt(entry, budget) {
  if (entry.no_slow) return null;
  const k = entry.budgets_pct.indexOf(budget);
  if (k < 0) return null;
  return { model: entry.model[k], severity: entry.severity[k] };
}

export const percent = (x) => `${Math.round(100 * x)}%`;
