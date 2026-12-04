# Coach and controller telemetry

Opt in per evaluation process with `GGA_CONTROLLER_AUDIT=1`. The generated
agent and notebook implement the same optional collector. Apply both
`agent.py.patch` and `g4-game.py.patch` to the pinned Borrowed Eyes agent and
matching Argon evaluation runner, or use the generated files here.

- The summary retains the latest three delivered replies as literal PLAN,
  NEXT and CODE field values. A missing field is null. The trace tags all
  observations drained during the current step under controller_events.
  The terminal drain includes completed callbacks not yet attached to a step.
- CODE classifications count replies observed by the evaluation collector.
  A returned response can be stale and receive no compile/mount event. A
  canceled or failed Future produces no response record. The episode's
  atomic finalization excludes late completions by design.
- COMPILE_ERROR and RUNTIME_ERROR count caught Python exceptions.
  Static disallowances, invalid return types and unparseable commands have
  separate rejection categories. Exception type is counted exactly and the
  last example per type includes the 120-character message and 240-character
  controller excerpt. Mounts are new controller objects. Same-code
  revalidations are recorded separately from mounts and CODE_KEEP replies.
- No request timing, action parsing, control selection, or error handling
  decision changes. Logging incurs work when enabled, so use the same
  telemetry switch in both arms if comparing latency. This local staging
  does not alter a frozen G4 overlay or claim historical data was captured.

Run `.venv/Scripts/python.exe -B test_telemetry.py` from the project root with
the absolute path to the script. The script checks exact statuses and text,
sandbox return parity, and the summary format without a browser or network.
