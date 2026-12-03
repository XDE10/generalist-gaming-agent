# Wave 12.8 · Why Wave 12.1 failed to establish a hero

## Colab-A measurements

The two seed-42, heuristic-backend artifacts contain 28 compiler episodes and 28 paired rule episodes. The counts below use the 28 `mode == "compiler"` rows and their `compiler_stats["evidence_reject:" + reason]` counters. `mutate` is the recorded scenario flag. The last column counts non-null `decision_trace[*].agent_meta.hero_id` values over recorded decisions. [Eight, 1,200 frames](../../runs/forge_lockstep_w12/eight_1200f_w12.json.gz) · [Blindspot, 600 frames](../../runs/forge_lockstep_w12/blindspot_600f_w12.json.gz)

| Game | Mutate | `no_hero` | `no_pending_action` | `below_baseline` | `gameplay_unconfirmed` | Hero ID present |
|---|---|---:|---:|---:|---:|---:|
| s03_keel | false | 280 | 215 | 61 | 18 | 0/299 |
| s03_keel | true | 0 | 0 | 0 | 299 | 0/299 |
| s06_four_rail | true | 295 | 295 | 0 | 4 | 0/299 |
| s10_key_warden | true | 294 | 150 | 144 | 5 | 0/299 |
| s11_shutter_maze | true | 293 | 147 | 146 | 6 | 0/299 |
| s15_late_banner | false | 294 | 294 | 0 | 5 | 0/299 |
| s15_late_banner | true | 293 | 293 | 0 | 6 | 0/299 |
| s17_pend_window | true | 294 | 294 | 0 | 5 | 0/299 |
| **Eight subtotal** | | **2,043** | **1,688** | **351** | **348** | **0/2,392** |
| s21_survivor_draft | false | 0 | 0 | 0 | 145 | 0/149 |
| s21_survivor_draft | true | 128 | 69 | 58 | 21 | 0/149 |
| s22_sigil_deck | false | 144 | 144 | 0 | 5 | 0/149 |
| s22_sigil_deck | true | 129 | 129 | 0 | 20 | 0/149 |
| s23_crate_vault | false | 0 | 0 | 0 | 149 | 0/149 |
| s23_crate_vault | true | 0 | 0 | 0 | 149 | 0/149 |
| s24_gem_cascade | false | 0 | 0 | 0 | 149 | 0/149 |
| s24_gem_cascade | true | 0 | 0 | 0 | 149 | 0/149 |
| s25_coil_serpent | false | 0 | 0 | 0 | 149 | 0/149 |
| s25_coil_serpent | true | 134 | 78 | 56 | 15 | 0/149 |
| s26_prism_paddle | false | 144 | 122 | 22 | 5 | 0/149 |
| s26_prism_paddle | true | 145 | 120 | 24 | 4 | 0/149 |
| s27_scroll_bazaar | false | 0 | 0 | 0 | 149 | 0/149 |
| s27_scroll_bazaar | true | 0 | 0 | 0 | 149 | 0/149 |
| s28_lore_gate | false | 131 | 66 | 65 | 18 | 0/149 |
| s28_lore_gate | true | 0 | 0 | 0 | 149 | 0/149 |
| s29_pixel_mire | false | 0 | 0 | 0 | 149 | 0/149 |
| s29_pixel_mire | true | 0 | 0 | 0 | 149 | 0/149 |
| s30_icon_atelier | false | 138 | 73 | 69 | 7 | 9/149 |
| s30_icon_atelier | true | 100 | 52 | 48 | 49 | 0/149 |
| **Blindspot subtotal** | | **1,193** | **853** | **342** | **1,779** | **9/2,980** |
| **Total** | | **3,236** | **2,541** | **693** | **2,127** | **9/5,372** |

The decision traces put the all-null count at **27/28 episodes**, three above the initial 24/28 estimate. The sole exception is original `s30_icon_atelier`, with track 63 on nine decisions between frames 420 and 460. The extractor reached its hero check in 16 episodes. Of 3,240 admitted samples, 3,236 lacked a hero target and four had a qualifying target, all in original `s30_icon_atelier`. The other 12 episodes exited before the hero check on every sample. Across the corpus there were 2,127 `gameplay_unconfirmed` and five `unstable_scene` early exits. Both verified-control frame fields stayed null in all 28 episodes. [Eight](../../runs/forge_lockstep_w12/eight_1200f_w12.json.gz) · [Blindspot](../../runs/forge_lockstep_w12/blindspot_600f_w12.json.gz)

## Source-level failure chain

1. **`NeuralVirtualMod` requires an existing, repeatedly matched motion track.** The heavy-frame path thresholds camera-aligned frame differences at 20, applies morphological opening and dilation, and discards connected components smaller than `max(6, int(width * height * .00012))`. For a step or a narrow sprite, the changed pixels can mark separate departure and arrival edges while leaving the actor's unchanged interior outside the detection. The tracker associates a detection to a predicted position inside normalized distance `.10`. Only a matched track with speed above `.018` and a directional exposure norm above `.1` is eligible for the causal update `.92 * old + .08 * cosine`. From zero, even three ideal updates reach only `.221312`, barely past the strict `.22` hero threshold. Unknown input anywhere in the heavy-frame interval disables scoring. A localized response to a non-directional key also provides no directional evidence. The alternate route requires camera causal score above `.30` and an existing track within `.16` of screen center. If neither route yields an ID, `hero_id` stays `None`. The artifacts record the decision-time ID and input actions. They omit the per-track scores, association history, and heavy-frame exposure needed to attribute each null to one upstream gate. [Motion detections](../../src/neural_virtual_mod.py#L297) · [Track updates](../../src/neural_virtual_mod.py#L377) · [Hero selection](../../src/neural_virtual_mod.py#L476) · [Heavy-frame exposure](../../src/neural_virtual_mod.py#L655)
2. **`FrameViewBuilder` only labels an eligible native track as hero.** Stable gameplay requires a current picture, no scene cut/death, and neither active nor uncertain bootstrap. For a fresh picture, `_targets` drops tracks that are too young, missed, or outside the entity budget, then labels a surviving track `hero` only when its ID matches `state.hero_id`. Its confidence is `min(.95, .60 + .055 * age)`. Reused pictures can only carry still-current cached targets. `OnlineEvidenceExtractor` checks picture, scene, and gameplay before looking for a `hero` target with confidence at least `.75`. It increments `no_hero` for an absent hero label and `low_hero_conf` for a present label below threshold. The latter was zero throughout the corpus. [Gameplay and evidence call](../../src/game_compiler/frame_view.py#L207) · [Target admission](../../src/game_compiler/frame_view.py#L336) · [Extractor admission](../../src/game_compiler/evidence_extractor.py#L387)
3. **An applied input can reach the effect check with no observable actor.** The extractor first evaluates the previously armed action, then arms the current receipt for a later picture. An eligible matched key or pointer receipt must supply a valid source/target window and parameters. A skip leaves no new action pending. No eligible prior action means `no_pending_action`, including skip-heavy episodes and intervening observation turns. The 28 compiler episodes logged 5,344 receipt hits and zero receipt misses. A hit can be a skip and does not establish a gameplay effect. [Action evaluation order](../../src/game_compiler/evidence_extractor.py#L475) · [Pending action and exposure checks](../../src/game_compiler/evidence_extractor.py#L601)
4. **`below_baseline` includes unevaluable key effects.** After a pending key passes receipt, known-exposure, exclusivity and key-mapping checks, stationary-camera movement still needs the same actor handle in the before/after pictures and an earlier drift sample. The action delta must project at least `.009` along the mapped axis, exceed the absolute projected drift by `.006`, and have lateral motion at most half the forward motion. The moving-camera branch requires actor continuity and a measured neutral scroll baseline. Steering and jumping also require actor displacement, and ordinary action-button detection requires an actor to anchor its local pixel check. Timing controls can make a separate quiet-frame pixel comparison. When these checks leave `effect` unset, the terminal branch emits `camera_moving_uncomp` for uncompensated camera motion and `below_baseline` otherwise. In this run, `2,541 + 693 + 6 = 3,240` accounts for all admitted samples. At least **689 of the 693** `below_baseline` samples lacked a qualified actor at the endpoint because only four admitted samples had one. The aggregate counters cannot identify which, if any, of those four reached `below_baseline` or which specific effect predicate failed for them. [Actor displacement](../../src/game_compiler/evidence_extractor.py#L104) · [Effect predicates and terminal branch](../../src/game_compiler/evidence_extractor.py#L687)

The ordering creates a dependency on a tracked actor before the motion or button response can contribute control evidence. For example, mutated `s10_key_warden` and `s11_shutter_maze` sent 145 and 147 directional sequences, respectively. Their 290 combined `below_baseline` samples all lacked a native hero ID at the recorded decision endpoints. Pixel discovery can supply the missing target for admitted, receipt-backed trials. Episodes that never clear the gameplay gate and episodes without eligible key exposures require separate evidence. The artifacts identify the failure path and its frequency. They contain no per-trial pixel effects or controlled replay showing what score a fallback would achieve. [Eight](../../runs/forge_lockstep_w12/eight_1200f_w12.json.gz)

## 15-line fallback wiring blueprint

Lines 1–4 belong in the `FrameViewBuilder` import, initialization, and reset paths. Initialize before the constructor calls `reset()`. Lines 5–14 belong after `targets` and the native `hero` have been computed and before extraction. The builder's `changed` flag covers cuts and the ledger or menu generation changes on restart. Line 15 replaces the argument line in the existing `extract` call. The synthetic actor goes only to receipt-backed evidence extraction, preserving the native target list and scene safety decisions. [Builder lifecycle](../../src/game_compiler/frame_view.py#L113) · [Generation stamp](../../src/game_compiler/frame_view.py#L154) · [Builder extraction](../../src/game_compiler/frame_view.py#L207)

```python
from .hero_discovery import ActionHeroDiscoverer
self._hero_discovery = None if self._legacy_controls else ActionHeroDiscoverer()
if self._hero_discovery is not None: self._hero_discovery.on_new_game()
self._discovery_previous = self._discovery_pending = None
if changed and self._hero_discovery is not None: self._hero_discovery.on_restart()
if changed: self._discovery_previous = self._discovery_pending = None
use_pixels = self._hero_discovery is not None and self.evidence is not None and confirmed and state.hero_id is None
pair = _aligned_trial(self._discovery_previous, self._discovery_pending, stamp, state, small_bgr, ledger, cadence) if use_pixels else None
self._discovery_previous, self._discovery_pending = _next_anchors(stamp, state, small_bgr, receipt, cadence) if use_pixels else (None, None)
pixel = self._hero_discovery.observe_transition(*pair.frames, key=pair.key, stamp=stamp, is_neutral=pair.neutral, bg_dx_norm=pair.bg_dx, bg_dy_norm=pair.bg_dy) if pair else None
evidence_targets = targets
if pixel is not None and pixel.confidence >= .75 and (pixel.episode_epoch, pixel.scene_epoch) == (stamp.episode_epoch, stamp.scene_epoch):
    if 0 <= stamp.frame - pixel.source_frame <= cadence:
        evidence_targets = (TargetHandle("pixel_actor", "hero", "hero", pixel.cx, pixel.cy, pixel.w, pixel.h, pixel.confidence, pixel.source_frame + cadence, stamp.scene_epoch, stamp.episode_epoch, source_frame=pixel.source_frame), *targets)[:_EVIDENCE_BUDGET]
                stamp, state, ledger, brief=brief, move_keys=move_keys, capabilities=capabilities, targets=evidence_targets,
```

The two adapter operations in the sketch have these contracts.

- `_next_anchors` stores the current confirmed, current-picture, non-reused sample as the next before anchor. It stores a pending pulse only from a successful, matched, non-dropped, non-replaced receipt with an integer decision ID, `target_frame == stamp.frame`, `0 < target_frame - source_frame <= cadence`, and exactly one key derived with `_keydown(matched_params, matched_tool)`. It drops both anchors for missing pixels, stale/reused pictures, or cut/death/respawn. The receipt target picture is the pre-effect anchor, just as in `_note_action`. [Receipt schema](../../src/action_ledger.py#L259) · [Single-key parser](../../src/game_compiler/evidence_extractor.py#L327) · [Action arming](../../src/game_compiler/evidence_extractor.py#L601)
- `_aligned_trial` consumes each anchor pair at most once. Both endpoints must be fresh in the same generation, with the gap in `(0, min(8, 2 * cadence)]` and no invalidated action interval. Inspect `ledger.pre_input(f)` across the full interval after the before frame. For a key trial, all input rows must have known keys/buttons, zero buttons, keys either empty or the one receipt key, and at least one row holding that key. For a neutral trial, all rows must be known and empty, with no pending non-neutral action or invalid terminal receipt. Pass the measured normalized translation of background pixels over this exact pair as `bg_dx` and `bg_dy`. Zero is valid for a still camera. If the camera may have moved and the pair lacks reliable compensation, skip it. Receipt IDs and anchors belong to the current generation. [Ledger interval semantics](../../src/action_ledger.py#L354) · [Existing exposure gate](../../src/game_compiler/evidence_extractor.py#L645)

The fallback requires the existing gameplay gate and a missing native ID. The discoverer uses luminance and verifies a one-sided button burst only after observing neutral input and locating a movement-verified actor. The extractor still needs qualifying fresh before/after evidence and repeated effects for its own control calibration. Measuring control recovery and gameplay impact requires a production integration run with the fallback enabled.
