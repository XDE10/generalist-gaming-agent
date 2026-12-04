# Historical controller routing

The historical runner independently counted the post-step predicate `ctl is not None and ctl.on` in the summary. The four downloaded Survivor and Lore gzip files match their archived SHA256. Every row includes frame, policy route and action note. There is no per-row controller active flag, object identity, mounted event, stop reason or unload event. The Prism Drive directory contains `upstream.json`, `pr18.json` and `result.json`; its recorded arms have no decision trace.

In the historical policy core `mode = 'ctl'` is assigned when the controller is called. Route totals equal the active predicate totals on all four traces. A route is still a proxy: the server-unready path can temporarily use other modes with a controller installed, and a caught error or wrapper return may retain the previous route. First true mount and unload count are unknown. Grid numbers below are measured from frame / 4, with first playable observation at grid 1. Exit counts require immediately adjacent recorded grid numbers. Bands can span missing observations when no recorded non-controller route separates them. The JSON and CSV also include all strict runs of consecutive observed grids.

| Game | Arm | Active total | First observed ctl route | Observed ctl bands | Adjacent ctl to other route |
| --- | --- | ---: | ---: | --- | ---: |
| Survivor | Original | 716 | 169 | 169–221, 237–899 | 1 |
| Survivor | PR #18 | 396 | 193 | 193–218, 273–332, 520–730, 801–899 | 3 |
| Prism | Original | 682 | unavailable | unavailable | unavailable |
| Prism | PR #18 | 512 | unavailable | unavailable | unavailable |
| Lore | Original | 620 | 265 | 265–899 | 0 |
| Lore | PR #18 | 202 | 433 | 433–443, 706–899 | 1 |

Survivor's PR #18 route starts 24 grids (4.8 s) later and has observed exits at 218→219, 332→333 and 730→731, each to Actor. Original has one exit at 221→222. Lore's PR #18 route starts 168 grids (33.6 s) later and has an observed transition to Actor at 443→444, followed by no controller route until 706. Original has no observed route exit, but 15 grid observations are missing within its full band. These runs show later controller use as well as interruptions. They do not resolve whether a stop was erroneous or which condition caused it.

## Code comparison

Compared original `be7b10e28b7a3ad4dc283537bacaf25913b40908`, PR #18 `bd64619a0206bff35b330f47077058982ddb73c1`, Rush baseline `5a0fb534f4d7d7c7d46d731f76f70fccaa7a332d` and current Rush tip `c182c5aab5d725900f2f27b00ce14f560f64a59d`. The PR #18 head is not an ancestor of that Rush tip. The original reference path remains unchanged on Rush.

- PR #18 selects `ReceiptAwareQwen` and filters action-effect memory and retry using official receipts. It adds receipt lines to Coach context and adds optional `ActionEffectAudit` instrumentation and a conditional thinking configuration. The Rush baseline does not import those PR #18 mechanisms. All compared notebooks use `COACH_THINK=2000`.
- Rush retains explicit `reload`/`relaunch` and backward clock restart handling, including cancellation of the old pending Coach request and reset of controller state on restart. This is deliberate lifecycle handling.
- The upstream controller core's scene-change, input-refusal, renewal expiry, stillness, DONE, repeated-error and Coach CODE none stop logic remains in Rush. Branch comparison does not establish the cause of the prior A/B drop or prove that a false stop cannot happen. A state/reason audit on the new pair is needed for that guarantee.

Composer 2.5 was called in a task-only directory, returned exit 0, and independently checked the semantic limits of the writer and counter excerpts. Source verification, Drive hashes and route calculations were checked independently. No browser or held-out game source was used.
