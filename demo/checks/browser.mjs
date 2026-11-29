// Headless Chrome for the demo page's checks, over the DevTools protocol
// (Node's built-in WebSocket; no packages). Reads a plan (JSON), writes the
// results (JSON). Each job opens the page at a URL, waits until the page says
// it is ready and the map is idle, then takes a screenshot and/or evaluates
// expressions through the page's window.demo hooks.
//   node demo/checks/browser.mjs plan.json results.json
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const plan = JSON.parse(readFileSync(process.argv[2], "utf8"));
const profile = mkdtempSync(join(tmpdir(), "demo-chrome-"));
const chrome = spawn(CHROME, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run",
  "--no-default-browser-check", "--hide-scrollbars", "--enable-unsafe-swiftshader", "--use-angle=swiftshader",
  "--enable-precise-memory-info", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const wsUrl = await new Promise((ok, fail) => {
  let buf = "";
  chrome.stderr.on("data", (d) => { buf += d; const m = buf.match(/ws:\/\/[^\s]+/); if (m) ok(m[0]); });
  setTimeout(() => fail(new Error("Chrome did not start")), 20000);
});

const ws = new WebSocket(wsUrl);
await new Promise((ok) => ws.addEventListener("open", ok));
let nextId = 1;
const pending = new Map();
const pageErrors = {};
ws.addEventListener("message", (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.method === "Runtime.exceptionThrown" || (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error")) {
    const d = msg.params.exceptionDetails;
    const text = d ? `${d.text} ${d.exception?.description || ""}` : msg.params.args.map((a) => a.value ?? a.description).join(" ");
    (pageErrors[msg.sessionId] ||= []).push(String(text).slice(0, 500));
  }
  if (msg.id && pending.has(msg.id)) {
    const { ok, fail } = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) fail(new Error(JSON.stringify(msg.error))); else ok(msg.result);
  }
});
const send = (method, params = {}, sessionId) => new Promise((ok, fail) => {
  const id = nextId++;
  pending.set(id, { ok, fail });
  ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
});
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

async function evaluate(session, expression, timeoutMs = 120000) {
  const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true, timeout: timeoutMs }, session);
  if (r.exceptionDetails) throw new Error(`${expression}: ${JSON.stringify(r.exceptionDetails).slice(0, 600)}`);
  return r.result.value;
}

async function job(j) {
  const { targetId } = await send("Target.createTarget", { url: "about:blank" });
  const { sessionId: s } = await send("Target.attachToTarget", { targetId, flatten: true });
  await send("Page.enable", {}, s);
  await send("Runtime.enable", {}, s);
  await send("Emulation.setDeviceMetricsOverride", { width: j.width || 1400, height: j.height || 900, deviceScaleFactor: 1,
    mobile: !!j.mobile }, s);
  const t0 = Date.now();
  await send("Page.navigate", { url: j.url }, s);
  const out = { name: j.name, url: j.url };
  for (;;) {
    let ready = false;
    try { ready = await evaluate(s, "!!(window.demo && window.demo.ready)", 5000); } catch { ready = false; }
    if (ready) break;
    const err = await evaluate(s, "window.demo && window.demo.error || null", 5000).catch(() => null);
    if (err) { out.error = err; break; }
    if (Date.now() - t0 > (j.timeoutMs || 180000)) { out.error = "timed out waiting for the page"; break; }
    await sleep(250);
  }
  out.ready_after_ms = Date.now() - t0;
  if (out.error) {
    out.debug = await evaluate(s, `JSON.stringify({demo: typeof window.demo, ready: document.readyState,
      status: document.getElementById('status') && document.getElementById('status').textContent,
      error: window.demo && window.demo.error, timings: window.demo && window.demo.timings,
      title: document.title, h1: document.querySelector('h1') && document.querySelector('h1').textContent})`, 10000).catch((e) => String(e));
  }
  if (!out.error) {
    await evaluate(s, "window.demo.idle()", 120000).catch(() => null);
    await sleep(j.settleMs ?? 800);
    out.idle_after_ms = Date.now() - t0;
    for (const [key, expr] of Object.entries(j.evaluate || {})) out[key] = await evaluate(s, expr);
    if (j.keys) {
      out.focus = [];
      for (let k = 0; k < j.keys; k++) {
        await send("Input.dispatchKeyEvent", { type: "keyDown", key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 }, s);
        await send("Input.dispatchKeyEvent", { type: "keyUp", key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 }, s);
        out.focus.push(await evaluate(s, `(() => { const e = document.activeElement; return e ? [e.tagName.toLowerCase(), e.id || e.name || '', e.type || '', e.value || ''].join(' ') : null; })()`));
      }
    }
    if (j.screenshot) {
      const shot = await send("Page.captureScreenshot", { format: "png" }, s);
      writeFileSync(j.screenshot, Buffer.from(shot.data, "base64"));
      out.screenshot = j.screenshot;
    }
  }
  out.page_errors = pageErrors[s] || [];
  await send("Target.closeTarget", { targetId });
  return out;
}

const results = [];
for (const j of plan.jobs) {
  try { results.push(await job(j)); } catch (e) { results.push({ name: j.name, error: String(e) }); }
  process.stderr.write(`${j.name}: ${results.at(-1).error || "ok"}\n`);
}
writeFileSync(process.argv[3], JSON.stringify(results));
ws.close();
chrome.kill();
await sleep(300);
rmSync(profile, { recursive: true, force: true });
