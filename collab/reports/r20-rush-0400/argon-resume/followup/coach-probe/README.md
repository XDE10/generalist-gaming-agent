# E warm-SGLang snapshot gate

Uses the verified argon-g4-v2 base without changing either arm agent. The five JPGs are the approved visual inputs, not archived historical checkpoint claims. The overlay contains their exact digest and capture metadata. The two tested developer snapshots are distinct from the named Forge black-box captures. No private game state is used.

The coordinator confirms prepared E runtime and exact agent bytes, then invokes the warm Coach worker with a 29-second watchdog and a maximum 30-second measured window. The worker starts five independent conversations in parallel using the production prompt, Flash-Next backend, and COACH_THINK=2000. Per-case receipts are atomic. A pending or timed-out reply stays unverified. The batch passes only if every case yields sandbox-compilable, mounted def control(s) with at least one of ui_buttons, unblocked_dirs or step_macro referenced on the controller state. The gate reports exact APIs and does not claim live action effects. The full batch report contains raw output plus the real ControllerAudit fields, and the coordinator verifies its Drive readback before trying any full arm. Positive receipts can resume only with identical prep bytes, agent bytes and frame-manifest hash. A failed gate leaves the full arms unstarted.

The existing active-controller aggregate and timer counts are unchanged. Each observed timing row now also includes the literal post-decision controller_active Boolean. Gaps remain unmeasured.

Validation uses the actual agent's Coach prompt, sandbox and audit with mocked transport. It also exercises watchdog, pass/fail, resume identity, and earlier-than-arm placement. No live E model calls were run in this local test.
