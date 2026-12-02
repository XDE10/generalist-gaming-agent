import { chromium } from "playwright";

const base = "http://127.0.0.1:8765";
const browser = await chromium.launch({ headless: true, args: ["--no-sandbox"] });
const results = [];

async function open(path, viewport) {
  const page = await browser.newPage({ viewport });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(base + path, { waitUntil: "domcontentloaded", timeout: 15000 });
  await page.waitForFunction(() => {
    const b = window.__GGA_BENCH__;
    return b && typeof b.getPhase === "function" && b.getPhase() !== "loading";
  }, null, { timeout: 10000 });
  const initial = await page.evaluate(() => ({
    phase: window.__GGA_BENCH__.getPhase(),
    score: window.__GGA_BENCH__.getScore(),
    meta: window.__GGA_BENCH__.getMetadata()
  }));
  if (!Number.isFinite(Number(initial.score))) throw new Error(path + ": non-finite initial score");
  return { page, errors, initial };
}

try {
  {
    const t = await open("/games/external/pulse/index.html", { width: 768, height: 768 });
    await t.page.mouse.click(384, 384);
    await t.page.waitForFunction(() => window.__GGA_BENCH__.getPhase() === "playing", null, { timeout: 5000 });
    results.push({ id: "w10_pulse", initial: t.initial.phase, phase: await t.page.evaluate(() => window.__GGA_BENCH__.getPhase()) });
    if (t.errors.length) throw new Error("PULSE page errors: " + t.errors.join("; "));
    await t.page.close();
  }
  {
    const t = await open("/games/S31_tidegrid/index.html?seed=42", { width: 640, height: 640 });
    await t.page.mouse.click(320, 320);
    await t.page.keyboard.press("ArrowRight");
    const state = await t.page.evaluate(() => ({ phase: window.__GGA_BENCH__.getPhase(), health: window.__GGA_BENCH__.getHealth() }));
    if (state.phase !== "playing" || !(state.health > 0)) throw new Error("Tidegrid did not start or has invalid health");
    results.push({ id: "s31_tidegrid", ...state });
    if (t.errors.length) throw new Error("Tidegrid page errors: " + t.errors.join("; "));
    await t.page.close();
  }
  {
    const t = await open("/games/S32_foundry_loop/index.html?seed=42", { width: 720, height: 480 });
    await t.page.click("#start");
    await t.page.click("#mine");
    await t.page.click("#sell");
    const score = await t.page.evaluate(() => window.__GGA_BENCH__.getScore());
    if (!(score > 0)) throw new Error("Foundry Loop did not produce score after mine/sell");
    results.push({ id: "s32_foundry_loop", score });
    if (t.errors.length) throw new Error("Foundry Loop page errors: " + t.errors.join("; "));
    await t.page.close();
  }
  {
    const t = await open("/games/S33_slipstream_mile/index.html?seed=42", { width: 720, height: 640 });
    await t.page.mouse.click(360, 320);
    await t.page.keyboard.down("ArrowUp");
    await t.page.waitForTimeout(450);
    await t.page.keyboard.up("ArrowUp");
    const score = await t.page.evaluate(() => window.__GGA_BENCH__.getScore());
    if (!(score > 0)) throw new Error("Slipstream Mile did not advance score");
    results.push({ id: "s33_slipstream_mile", score });
    if (t.errors.length) throw new Error("Slipstream page errors: " + t.errors.join("; "));
    await t.page.close();
  }
  {
    const t = await open("/games/S34_circuit_loom/index.html?seed=42", { width: 640, height: 640 });
    await t.page.mouse.click(320, 320);
    const path = [56,48,40,32,33,34,35,27,28,20,12,4,5,6,7];
    const point = cell => ({ x: (cell % 8) * 80 + 40, y: Math.floor(cell / 8) * 80 + 40 });
    await t.page.mouse.move(point(path[0]).x, point(path[0]).y);
    await t.page.mouse.down();
    for (const cell of path.slice(1)) {
      const p = point(cell);
      await t.page.mouse.move(p.x, p.y);
    }
    await t.page.mouse.up();
    const score = await t.page.evaluate(() => window.__GGA_BENCH__.getScore());
    if (score !== 100) throw new Error("Circuit Loom drag route did not score; got " + score);
    results.push({ id: "s34_circuit_loom", score });
    if (t.errors.length) throw new Error("Circuit Loom page errors: " + t.errors.join("; "));
    await t.page.close();
  }
  console.log(JSON.stringify({ browser_smoke: "pass", games: results }, null, 2));
} finally {
  await browser.close();
}
