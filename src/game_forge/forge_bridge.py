"""Bridge Game Forge __GGA_BENCH__ probes to GGA ground-truth reader protocol."""
from __future__ import annotations

from pathlib import Path

FORGE_BRIDGE_JS = r"""
globalThis.__ggaGroundTruthRead = function forgeBenchReader() {
  const b = globalThis.__GGA_BENCH__;
  if (!b) {
    return {state: 'unavailable', value: null, reason: 'missing __GGA_BENCH__'};
  }
  const phase = String(b.getPhase ? b.getPhase() : 'unavailable');
  const stateMap = {loading: 'loading', menu: 'menu', playing: 'playing', gameover: 'terminal'};
  const state = stateMap[phase] || 'setup';
  const raw = Number((b.getBestScore && b.getBestScore()) || (b.getScore && b.getScore()) || 0);
  const meta = (b.getMetadata && b.getMetadata()) || {};
  const ref = Number(meta.human_reference) || 1000;
  const value = ref > 0 ? Math.min(2.0, raw / ref) : 0;
  const details = {
    bench_phase: phase,
    bench_dead: !!(b.isDead && b.isDead()),
    bench_hp: b.getHealth ? Number(b.getHealth()) : null,
    bench_hero: b.getHeroPos ? b.getHeroPos() : null,
    seed_id: meta.seed_id || null,
  };
  return {
    state,
    value,
    best_value: value,
    best_aggregation: 'max',
    details,
  };
};
"""


def forge_entry_path(entry: str, forge_root: Path) -> Path:
    if entry.startswith("forge/"):
        return forge_root / entry.removeprefix("forge/")
    raise ValueError(f"not a forge entry: {entry!r}")


def forge_patched_bytes(entry: str, entry_path: Path) -> dict[str, bytes]:
    rel = entry.lstrip("/")
    text = entry_path.read_text(encoding="utf-8")
    if "__ggaGroundTruthRead" not in text and FORGE_BRIDGE_JS.strip() not in text:
        if "</body>" in text:
            text = text.replace("</body>", f"<script>\n{FORGE_BRIDGE_JS}\n</script>\n</body>", 1)
        else:
            text += f"\n<script>\n{FORGE_BRIDGE_JS}\n</script>\n"
    return {rel: text.encode("utf-8")}


def evaluate_bench_probe(page) -> dict:
    """Playwright/sync page or async — caller passes sync API via evaluate string."""
    raise NotImplementedError

BENCH_PROBE_JS = """() => {
  const b = globalThis.__GGA_BENCH__;
  if (!b) return {ok: false, reason: 'no_bench'};
  const out = {ok: true};
  try { out.phase = b.getPhase(); } catch (e) { out.phase_err = String(e); }
  try { out.score = Number(b.getScore()); } catch (e) { out.score_err = String(e); }
  try { out.best = Number(b.getBestScore()); } catch (e) { out.best_err = String(e); }
  try { out.dead = !!b.isDead(); } catch (e) { out.dead_err = String(e); }
  try { out.health = b.getHealth ? Number(b.getHealth()) : null; } catch (e) { out.hp_err = String(e); }
  try { out.hero = b.getHeroPos ? b.getHeroPos() : null; } catch (e) { out.hero_err = String(e); }
  try { out.meta = b.getMetadata ? b.getMetadata() : null; } catch (e) { out.meta_err = String(e); }
  try {
    const r = globalThis.__ggaGroundTruthRead ? globalThis.__ggaGroundTruthRead() : null;
    out.reader = r;
  } catch (e) { out.reader_err = String(e); }
  return out;
}"""