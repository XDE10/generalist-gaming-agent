# Evidence for GGA R20 review

## Start here

Read PROMPT_6PRO.md for the detailed audit brief. ARGON_CHECKPOINT_EXCERPT.md is a proposal. Claims and thresholds in that excerpt require verification against the underlying runs.

## Results and provenance

- Official submission 59306034 scored 0.013. The three full-length Forge development diagnostic cases gave 0.466455 for the public general route and 0.333333 for R19 6Pro and old CHIMERA. See the fixed evidence links in PROMPT_6PRO.md.
- The PR #18 Colab comparison uses the public general route and PR #18, locks episode identity, seed 42 and 12,000 frames per arm, and publishes separately. Results were pending when this packet was assembled.
- CPU collection completed at 588 unique matched windows over 28 development groups. There were 438 train and 150 development-validation windows, partitioned by declared provider. The development source audit lists only selected development entries. It excludes related candidates identified by the sealed-source metadata guard. No held-out game content was loaded for this packet.
- The CPU frame ZIPs are stored in Drive under gga_game_pool/g4_stage2/cpu-action-corpus-20261204/shard-0/frames-0.zip and shard-1/frames-1.zip. The 157 local-origin windows use local-origin-frames.zip in this packet. The GitHub blind directory contains self-contained contact sheets spanning both stores. Their frame hashes were checked against the archive paths during rendering. The paired index maps every window to its GitHub or Drive frame archive.
- The 525 deduplicated earlier official receipts lacked matched counterfactual frames and are excluded from the 588. The new windows pair trusted browser input events with official protocol validation and duplicate no-input replays. Browser delivery and official game-gateway receipts remain separate evidence.

## Five checkpoint categories

checkpoint-coverage.json contains the first CPU inspection of two real PR #17 development traces and the count for each class. Two observed bootstrap waits qualify as anchors. The corresponding original-prefix action/no-op replay is still outstanding. The other four categories need frame-indexed events absent from the reviewed traces. The five-category selector is implemented against explicit event fields and exercised with synthetic input. A fixture match provides implementation coverage. An isolated action with a pixel change cannot establish controller handoff, first effect, repeated no-effect or prime-then-fail.

## Blind calibration

109 unique probe windows across 26 development groups are packed, including 25 short clicks, 25 key-input probes, 25 background-motion controls, 25 dead-zone candidates and 9 delayed-effect candidates. These are proxy sampling strata. A short key-input probe does not establish the sustained-key stratum and branch timing differs from the proposed 12-frame collection protocol. The additional 11 delayed candidates and sustained-key replays require targeted collection.

Complete labels-to-complete.jsonl by inspecting blind/ before opening review-key.json. Label the visible effect in the stated horizon. Separate confirmed action-specific effect, no visible action-specific effect and insufficient evidence. Record the apparently active arm when classifying a positive and cite the relevant frames. The two clips use the same observation before the branch. For validation, later verify action arm identity, input delivery, potential delayed/hidden changes, game-source separation and teacher state. Teacher-only columns are restricted to calibration and adjudication. The candidate pixel-score field is diagnostic.

codex-visual-pilot.jsonl records five model-assisted visual spot checks. The positive in cal-006 identified the action arm on readback. cal-010 shows why coincident background changes should be excluded from action-specific labels. These five judgments are model-assisted and excluded from independent human validation. As of this packet there are zero independent human labels. A trustworthy cross-family threshold and a decision to train an action ranker remain gated on actual human review and repeated multi-candidate evidence.

The naive frame-delta sweep on the five model-assisted examples yielded no evaluable held-out source-family fold with both positive and background-negative support. See codex-visual-threshold-pilot.json.

official-targeted-probe.json records a CPU replay at frame 16. The official gateway accepted both candidates and the skip. All branches repeated byte-identically from the same pre-frame. Click diverged from skip at frames 24 and 28. ArrowRight matched skip through frame 28. The probe measures visible response and does not establish score progress. This is a separate bootstrap probe from the two PR #17 trace anchors.

## 6Pro review output

[6pro-report.txt](outputs/6pro/6pro-report.txt) is the exact report supplied for this handoff. Its SHA-256 is c850e6b9b53db392d5a1d4970c7028fd0ff61a6446bb2a78a09ede5a2623b7c4. Its findings and reported CPU checks are attributable to 6Pro. The complete deliverables are now received under [outputs/6pro/](outputs/6pro/README.md): the Markdown report, three detailed reviews, 54-row CSV ledger, model-assisted JSONL annotations and freeze receipt, CPU and calibration outputs, reproducibility scripts, validation logs, six unapplied repair drafts, and the original ZIP. [package-manifest.json](outputs/6pro/package-manifest.json) records repository-file SHA-256 values; [repository-handoff.json](outputs/6pro/repository-handoff.json) records provenance and documentation-only adaptations. Original labels and result evidence remain byte-identical. These are 6Pro-produced findings; independent human labels remain zero.

Store review deliverables under `outputs/` in this evidence directory, grouped by producer. Store 6Pro results in `outputs/6pro/` and Argon results in `outputs/argon/`. Link the producing commit or draft PR and include paths and hashes when handing off to the next reviewer.
