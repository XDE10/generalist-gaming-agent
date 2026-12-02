# PULSE — external Game Factory acquisition

- Upstream: https://github.com/js13kGames/pulse
- Pinned commit: `14d871211aab320df1d3c1e781d17590c289473d`
- Author: Marco Fernandes
- License: MIT; see adjacent `LICENSE`.
- Original browser entry and source files are retained under `index.html`, `css/`, and `js/`.
- `js/gga_adapter.js` is a local GGA-only adapter exposing score, best score, phase, health, hero position, and provenance via `window.__GGA_BENCH__`.
- Runtime source has no CDN dependency; the custom font is embedded as a data URI in the upstream CSS.
- This import is a research/test asset, not an official GGA hidden game and not a public-game-specific policy.
- Lockstep/score smoke must still be run with the official API 1.3 harness before promotion into any scored benchmark.
