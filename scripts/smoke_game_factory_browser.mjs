import assert from "node:assert/strict";
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { chromium } from "playwright";

// Interaction/adapter smoke only: this does not exercise the official GGA clock.
const base = process.env.GAME_FACTORY_BASE_URL || "http://127.0.0.1:8765";
const browser = await chromium.launch({
  headless: true, args: ["--no-sandbox"],
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH
    ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH } : {})
});
const results = [];

async function state(page) {
  return page.evaluate(() => {
    const b = window.__GGA_BENCH__;
    return { phase: b.getPhase(), score: b.getScore(), best: b.getBestScore(),
      health: b.getHealth(), dead: b.isDead(), hero: b.getHeroPos(), meta: b.getMetadata() };
  });
}
function assertScore(s, label) {
  assert.ok(Number.isFinite(s.score) && Number.isFinite(s.best), `${label}: finite scores`);
  assert.ok(s.best >= s.score, `${label}: live best ${s.best} < score ${s.score}`);
  assert.equal(s.dead, s.phase === "gameover", `${label}: terminal/death agreement`);
}
async function ready(page) {
  await page.waitForFunction(() => window.__GGA_BENCH__?.getPhase() !== undefined &&
    window.__GGA_BENCH__.getPhase() !== "loading", null, { timeout: 10000 });
}
async function open(path, viewport, seedId, reference) {
  const context = await browser.newContext({ viewport });
  const errors = [];
  // Old browser highs must not leak into a fresh benchmark page/session.
  await context.addInitScript(() => {
    for (const key of ["tidegridBest", "foundryBest", "slipstreamBest", "circuitLoomBest"])
      localStorage.setItem(key, "999999999");
    localStorage.setItem("stats", JSON.stringify([{ score: 999999999 }]));
  });
  await context.route("**/*", async route => {
    const url = new URL(route.request().url());
    if (["data:", "blob:"].includes(url.protocol)) return route.continue();
    if (url.origin !== new URL(base).origin) {
      errors.push(`unexpected external request: ${url.href}`);
      return route.abort();
    }
    // Browser-generated favicon requests are unrelated to game assets.
    if (url.pathname === "/favicon.ico") return route.fulfill({ status: 204 });
    return route.continue();
  });
  const page = await context.newPage();
  page.on("pageerror", error => errors.push(`page: ${error.message}`));
  page.on("console", message => {
    if (message.type() === "error") errors.push(`console: ${message.text()}`);
  });
  page.on("response", response => {
    if (response.status() >= 400) errors.push(`HTTP ${response.status()}: ${response.url()}`);
  });
  page.on("requestfailed", request => errors.push(`request: ${request.url()} ${request.failure()?.errorText}`));
  await page.goto(base + path, { waitUntil: "load", timeout: 15000 });
  await ready(page);
  const initial = await state(page);
  assertScore(initial, path);
  assert.equal(initial.phase, "menu", `${path}: fresh menu`);
  assert.equal(initial.score, 0, `${path}: fresh score`);
  assert.equal(initial.best, 0, `${path}: browser storage must not seed benchmark best`);
  assert.equal(initial.meta.seed_id, seedId);
  assert.equal(initial.meta.human_reference, reference);
  return { page, context, errors, initial, path };
}
async function refreshed(t) {
  await t.page.reload({ waitUntil: "load" });
  await ready(t.page);
  const s = await state(t.page);
  assertScore(s, t.path + " refreshed");
  assert.equal(s.phase, "menu");
  assert.equal(s.score, 0);
  assert.equal(s.best, 0, "refresh starts a new benchmark session");
}
async function close(t) {
  assert.deepEqual(t.errors, [], `${t.path}: browser/network errors`);
  await t.context.close();
}
async function canvasPoint(page, x, y) {
  const box = await page.locator("canvas").boundingBox();
  assert.ok(box, "canvas must have a visible bounding box");
  return { x: box.x + x * box.width / 640, y: box.y + y * box.height / 640 };
}
async function renderedCanvas(page) {
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  return page.locator("canvas").screenshot();
}
async function evidence(page, name) {
  const dir = process.env.GAME_FACTORY_SCREENSHOTS;
  if (!dir) return;
  await mkdir(dir, { recursive: true });
  await page.screenshot({ path: join(dir, name + ".png"), fullPage: true });
}

try {
  {
    const t = await open("/games/external/pulse/index.html", { width: 768, height: 768 }, "W10_PULSE", 100);
    await evidence(t.page, "pulse_menu");
    await t.page.mouse.click(384, 384);
    await t.page.waitForFunction(() => window.__GGA_BENCH__.getPhase() === "playing");
    assertScore(await state(t.page), "PULSE started");
    results.push({ id: "w10_pulse", phase: "playing", storage_isolation: "pass" });
    await refreshed(t);
    await close(t);
  }
  {
    const t = await open("/games/S31_tidegrid/index.html?seed=42", { width: 640, height: 640 }, "S31", 500);
    await t.page.keyboard.press("Enter");
    const start = await state(t.page);
    const collect = async () => {
      for (let i = 0; i < 7; i++) await t.page.keyboard.press("ArrowDown");
      for (let i = 0; i < 7; i++) await t.page.keyboard.press("ArrowRight");
    };
    await collect();
    const scored = await state(t.page);
    assertScore(scored, "Tidegrid beacon");
    assert.equal(scored.score, 100);
    assert.ok(scored.health > 0);
    assert.notDeepEqual(scored.hero, start.hero, "movement changes hero position");
    assert.equal(scored.meta.seed, 42, "metadata reports requested seed");
    const firstBoard = await renderedCanvas(t.page);
    await evidence(t.page, "tidegrid_playing");
    // Waiting in adjacent cells lets the hunter end the run through normal input.
    for (let i = 0; i < 100 && (await state(t.page)).phase === "playing"; i++)
      await t.page.keyboard.press(i % 2 === 0 ? "ArrowRight" : "ArrowLeft");
    const terminal = await state(t.page);
    assertScore(terminal, "Tidegrid terminal");
    assert.equal(terminal.phase, "gameover", "hunter can reach the player and end a run");
    await t.page.keyboard.press("Enter");
    const retry = await state(t.page);
    assert.equal(retry.score, 0);
    assert.equal(retry.best, 100, "same-page retry retains best");
    await collect();
    assert.ok(firstBoard.equals(await renderedCanvas(t.page)), "same seed and actions reproduce board on retry");
    results.push({ id: "s31_tidegrid", score: scored.score, terminal_and_retry: "pass", seeded_replay: "pass" });
    await refreshed(t);
    await close(t);
  }
  {
    const t = await open("/games/S32_foundry_loop/index.html?seed=42", { width: 720, height: 480 }, "S32", 5000);
    await t.page.click("#start");
    for (let i = 0; i < 10; i++) await t.page.click("#mine");
    await t.page.click("#sell");
    const sold = await state(t.page);
    assertScore(sold, "Foundry sale");
    assert.equal(sold.score, 20);
    await evidence(t.page, "foundry_playing");
    await t.page.click("#drill");
    const spent = await state(t.page);
    assertScore(spent, "Foundry investment");
    assert.equal(spent.score, 0);
    assert.equal(spent.best, 20, "spending does not erase the session peak");
    await t.page.click("#start");
    const retry = await state(t.page);
    assert.equal(retry.score, 0);
    assert.equal(retry.best, 20);
    await t.page.click("#mine");
    await t.page.click("#sell");
    assert.equal((await state(t.page)).score, 2, "restart resets drill/economy");
    results.push({ id: "s32_foundry_loop", sale_score: sold.score, spending_and_retry_peak: spent.best });
    await refreshed(t);
    await close(t);
  }
  {
    const t = await open("/games/S33_slipstream_mile/index.html?seed=42", { width: 720, height: 640 }, "S33", 1200);
    await evidence(t.page, "slipstream_menu");
    await t.page.keyboard.press("Enter");
    await t.page.keyboard.down("ArrowUp");
    await t.page.waitForTimeout(450);
    await t.page.keyboard.up("ArrowUp");
    const s = await state(t.page);
    assertScore(s, "Slipstream driving");
    assert.ok(s.score > 0, "throttle advances distance score");
    assert.equal(s.phase, "playing");
    assert.equal(s.meta.seed, 42);
    results.push({ id: "s33_slipstream_mile", score: s.score, live_best: s.best });
    await refreshed(t);
    await close(t);
  }
  {
    const t = await open("/games/S34_circuit_loom/index.html?seed=42", { width: 640, height: 640 }, "S34", 500);
    await t.page.keyboard.press("Enter");
    const cellPoint = cell => canvasPoint(t.page, 32 + (cell % 8) * 72 + 36, 64 + Math.floor(cell / 8) * 72 + 36);
    const drag = async cells => {
      const start = await cellPoint(cells[0]);
      await t.page.mouse.move(start.x, start.y);
      await t.page.mouse.down();
      for (const cell of cells.slice(1)) {
        const p = await cellPoint(cell);
        await t.page.mouse.move(p.x, p.y);
      }
      await t.page.mouse.up();
    };
    const validPath = [56, 48, 40, 32, 33, 34, 35, 27, 28, 20, 12, 4, 5, 6, 7];
    await drag(validPath);
    const scored = await state(t.page);
    assertScore(scored, "Circuit valid path");
    assert.equal(scored.score, 100);
    assert.equal(scored.best, 100);
    const board = await renderedCanvas(t.page);
    await evidence(t.page, "circuit_playing");
    // HUD input is ignored, incomplete and out-of-grid paths cost one life each.
    const hud = await canvasPoint(t.page, 320, 20);
    await t.page.mouse.click(hud.x, hud.y);
    assert.equal((await state(t.page)).health, 3);
    await drag([0, 1]);
    assert.equal((await state(t.page)).health, 2);
    const start = await cellPoint(0), outside = await canvasPoint(t.page, 0, 100);
    await t.page.mouse.move(start.x, start.y);
    await t.page.mouse.down();
    await t.page.mouse.move(outside.x, outside.y);
    await t.page.mouse.up();
    assert.equal((await state(t.page)).health, 1);
    await drag([0, 1]);
    const terminal = await state(t.page);
    assertScore(terminal, "Circuit terminal");
    assert.equal(terminal.phase, "gameover");
    assert.equal(terminal.score, 100, "invalid paths cannot create reward");
    await t.page.keyboard.press("Enter");
    const retry = await state(t.page);
    assert.equal(retry.score, 0);
    assert.equal(retry.best, 100);
    assert.equal(retry.health, 3);
    await drag(validPath);
    assert.ok(board.equals(await renderedCanvas(t.page)), "retry reproduces circuit/score display");
    results.push({ id: "s34_circuit_loom", score: scored.score, invalid_paths_and_retry: "pass" });
    await refreshed(t);
    await close(t);
  }
  console.log(JSON.stringify({ browser_smoke: "pass", external_requests: "blocked_and_none_observed",
    fresh_session_score_isolation: "5/5 pass", games: results,
    scope: "Chromium interactions and benchmark adapters; official GGA lockstep not exercised"
  }, null, 2));
} finally {
  await browser.close();
}
