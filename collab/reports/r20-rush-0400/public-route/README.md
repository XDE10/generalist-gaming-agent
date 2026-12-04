# Rush 0.400 public-route package

This offline Kaggle package combines the restart-only fallback at `5a0fb53` with the exact four public-game solvers and dispatcher from the author's archived `be7b10e` Notebook. Route files, including the dispatcher, are byte-hashed in the manifest. The dispatcher uses the public game ID or a matching public description prefix. All other tested observations go to the restart-only Flash-Next agent.

The runtime gate checks the mounted Flash-Next serving identity, the exact solver file hashes and the official server entry point. CPU verification imported all four solvers, validated their actions on captured real SDK frames, tested the public description fallback and solver relaunch, and verified routing and reset behavior for an unrecognized fixture. The generic model call was stubbed. One action per captured frame is a smoke check. It supplies no a priori guarantee about full-game scores. The Asteroid solver returned a valid skip on the tested fixture.

No Kaggle submit was performed. The pure-general Colab evaluation and the original no-route candidate stay on their existing paths.
