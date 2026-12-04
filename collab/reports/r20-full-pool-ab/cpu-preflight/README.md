# CPU readiness for the full game pool

- Forge: 30/30 fixed-seed 40-frame idle trials completed with finite score, viewport and seed checks. This validates the browser/reader path, not agent gameplay or the 600-second GPU comparison.
- External local pool: 77 ready candidates were probed, 76 loaded and 68 yielded numeric samples. Local raw scores and Open GameWorld score sources are reported separately.
- Kaggle public four: SDK browser preflight completed for all four. The SDK score reader is unavailable in this local setup. Missing reader values must stay missing.
- Local play package: 112 bundled URL responses verified, with 34 Forge/prototype games confirmed interactive in Chromium. Public Asteroid and Cavebots retain documented browser errors. No full playthroughs were verified.
- The matched Flash-Next Forge GPU queue, score results and coverage are tracked in the parent directory.
