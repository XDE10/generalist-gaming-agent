"""Run only setup and serving from the pinned Kaggle notebook."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request


NOTEBOOK = Path(__file__).resolve().parent / "reference/gga-agent-0-429.ipynb"
SHA256 = "db9f3f0561d5f506b87dc6c257cc3241f180c9913b980fa34e1f8606a985671d"
PROFILE = dict(context_length=98304, max_mamba_cache_size=32,
               chunked_prefill_size=8192, max_running_requests=2)


def startup_cells():
    raw = NOTEBOOK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise RuntimeError("Unexpected reference notebook")
    cells = json.loads(raw)["cells"]
    setup, launch = ("".join(cells[i]["source"]) for i in (6, 8))
    # Override the reference defaults before constructing the server command.
    pos = launch.index("\nVENV =", launch.index("CFG = dict("))
    launch = launch[:pos] + (
        "\nCFG.update(CTX={context_length}, MAMBA_CACHE={max_mamba_cache_size}, "
        "CHUNK={chunked_prefill_size}, MAXREQ={max_running_requests})"
    ).format(**PROFILE) + launch[pos:]
    return setup, launch


def verify(url):
    with urllib.request.urlopen(url + "/get_server_info", timeout=10) as response:
        info = json.load(response)
    args = info.get("server_args", info)
    actual = {k: args.get(k) for k in PROFILE}
    if actual != PROFILE:
        raise RuntimeError(f"Expected {PROFILE}, got {actual}. Existing service left running.")
    print("SGLang ready", actual, flush=True)


def main():
    state = {"__name__": "__main__"}
    for source in startup_cells():
        exec(compile(source, str(NOTEBOOK), "exec"), state)
    deadline = time.monotonic() + 2700
    while not state["_flash_healthy"]():
        proc = state.get("FLASH_PROC")
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited. Check {state['LOG']}")
        if time.monotonic() >= deadline:
            raise TimeoutError("Still waiting for SGLang. Service left running.")
        time.sleep(3)
    verify(state["FLASH_URL"])


if __name__ == "__main__":
    main()
