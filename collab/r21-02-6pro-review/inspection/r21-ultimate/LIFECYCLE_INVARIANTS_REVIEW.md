# Independent lifecycle review: ownership, cancellation, and menu recognition

This review inspected the emitted Cell 10/13/19 methods, `r21_lifecycle.py`, `r21_refactor.py`, and the actual architecture property driver. The findings below are CPU source-entry results. They are not claims about a live inference server, SDK scheduler, or hidden game state.

## Conversation ownership and 44K trim

The ownership invariant is per `CoachConvo` instance. A worker obtains a deep copy through `snapshot`; trim operates under that instance's short memory lock; a game reset/handoff closes the old instance and replaces the agent's reference. `add` checks `closed` under the same lock. Therefore a late worker can neither append to the new instance nor append to the closed old instance. Trim cannot change a request's already detached history.

This proof assumes the SDK calls the agent's foreground lifecycle methods serially, as its lockstep contract specifies. The lock is not a general lock around arbitrary concurrent calls to `Agent.step`. The production `BACKGROUND_COACH` retains one outstanding worker; `available()` becomes true only when its Future is done. It deliberately does not free the slot merely because cancellation was requested.

The existing architecture group exercises 240 new-game races, 240 handoff races, and 240 trim races with a worker paused at the response barrier. The 44K property checks retained turns and independent request content. It does not prove a network request finishes immediately upon cancellation.

### Found and repaired: persistent server-format negotiation

The initial detached-snapshot implementation changed legacy fallback semantics. On a 400/422 rejection of `reasoning_content`, it converted only its detached request and set the global `CONVO_THINK_IN_CONTENT=True`. The stored old turns still contained `reasoning_content`. The next call sent them again but no longer entered the fallback branch, so the first call succeeded and the second failed.

`CONVO_SNAPSHOT_FALLBACK_COUNTEREXAMPLE.json` records that exact failure (`rejected_by_call = [true, false, true]`). The repair constructs every future wire snapshot in the negotiated format, while keeping the default stored snapshot unchanged. In 240 generated sequences, the repaired candidate performed exactly 240 initial retries, then completed 1,041 successful calls while retaining all 840 original stored turns. Both 400 and 422 were tested, 120 sequences each.

## Transport cancellation and response ownership

Cancellation only signals the event and shuts down a known socket. The worker owns `response.close()` and `connection.close()`. This avoids making the decision thread wait for a buffered-reader lock that its worker may hold while reading.

### Found and repaired: the response-registration gap

For a `Connection: close` response, `HTTPConnection.getresponse()` can relinquish `conn.sock` while the response still owns the live descriptor. Cancellation during the interval before `self.response` registration could observe neither socket reference, return, and then let the worker enter a blocking response read. The old implementation did not recheck the cancellation event after registration.

`TRANSPORT_REGISTRATION_CANCEL_COUNTEREXAMPLE.json` records that interleaving using a deterministic fake header registration and an actual local socket pair. The worker entered `read()` after cancellation and required an extra test byte to finish.

The repair registers the response and then checks cancellation before yielding it. If cancellation wins before that check, the worker raises and closes its response. If cancellation wins after the check, the registered response exposes its socket to cancellation, and shutdown wakes the reader. This closes the observed registration gap without closing the buffered response on the decision thread.

The new property group covers 60 sequences at each of four barriers: before registration, before the registered cancellation check, after that check has sampled its value, and in body read. All 240 responses were closed exactly once by their workers; 120 precheck reads were prevented and 120 registered socket reads were woken.

The proof is limited to owned sockets and the RTC-prefetch transport. It does not assert a server-side abort acknowledgement, instantaneous cancellation of operating-system DNS/connect work before a socket exists, or equivalent cancellation when RTC_PREFETCH is disabled and the original urllib path is used. The production URL is loopback, but no live server was contacted in this review.

## Menu recognition

The initial luminance sentinel proved return detection only for identical/near-identical small images. It did not preserve the existing `Scene.ink_match` recognition relation.

`MENU_BACKGROUND_RETURN_COUNTEREXAMPLE.json` demonstrates an unchanged opening-menu layout and colors, with only its large background changing from RGB(5,5,5) to RGB(50,50,50). At 20.2 seconds, `Scene.ink_match(opening) == 1.0` but the luminance distance is 0.166390568, exceeding the 0.025 sentinel. The initial sentinel skipped Scene and cleared `on_menu`, so the known-menu liveness failure remained for this layout-equivalent return.

The repair caches the opening-ink indices and buckets, then compares only those positions in the shared RGB frame's 96×60 NEAREST representation. These are exactly the positions, three-bit buckets, integer match count, divisor and 0.6 threshold used by `Scene.ink_match`. Consequently the cheap predicate equals the full known-opening predicate on every RGB image of this pipeline; background pixels cannot create a false negative. A positive predicate requests full Scene processing and does not directly authorize input. This preserves the Scene-recognizable known-opening relation; it does not prove that every semantically similar menu or arbitrary new menu has matching pixels.

Candidate `8167a481e1edcd5629a2498d652acba497c0827442cc6093cdabe7f5c26616d6` passed the complete seven architecture groups in normal and optimized Python. Every one of 240 menu sequences still verified exact return, finite-frame protection and bounded StartStep emission. An additional 240 oracle comparisons covered six variants (40 each): exact pixels, entirely changed background, one ink cell below the threshold, exactly at it, one above it, and random retained ink. All 180 positive and 60 negative full-Scene decisions agreed exactly. The earlier `9e9f7a55` report remains a historical report before this menu repair.

## Feature flags and scope

The 64-combination architecture matrix verifies mounted interfaces, RTC worker ownership, no audit allocation when disabled, and configuration bindings. The causality suite separately executes StartStep and finite-input protection over eight RTC_PREFETCH/OPEN_HOLD_FIX/BorrowedEyes combinations, plus active-controller menu handoff paths.

`DEFEAT_MODAL_HANDOFF` existed in the pinned source as configuration without runtime modal-handling logic. Its binding assertion is not evidence that a new defeat-modal feature was implemented. Similarly, a binding matrix must not be presented as exhaustive behavioral equivalence for every possible scene, backend, and flag setting.


## Verification files

The completed review reports are `lifecycle-ink-final/architecture.json` and `lifecycle-ink-final/architecture-optimized.json`, tied to the candidate SHA above. The corresponding agent export is `21bf0cd82360f695c91213b3269e9e492a29724219167727727c81c7c90221ff`. Earlier failure counterexamples remain preserved alongside this document. Final release attestation must rerun against the final frozen SHA after any subsequent source changes.
