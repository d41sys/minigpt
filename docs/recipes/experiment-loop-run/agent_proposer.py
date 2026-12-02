"""File-mediated proposer for `experiment run --arm agent --proposer-command`.

The loop passes the trial's context (the `program.md` text, current config, search space, budget,
threshold and the arm's history) as JSON on stdin. This command writes it to
`<dir>/request_<trial>.json`, then waits for `<dir>/reply_<trial>.json` (one JSON object
`{"key", "value", "rationale"}`) and prints it. A language-model agent that is not a process on the
server can therefore be the proposer: it reads the request and writes the reply. It sees only the
context the loop gives any proposer.

    python docs/recipes/agent_proposer.py runs/loop1/agent_io
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

POLL_SECONDS = 2.0
WAIT_SECONDS = 540.0  # the loop's own command timeout is 600 s


def main() -> None:
    io_dir = Path(sys.argv[1])
    io_dir.mkdir(parents=True, exist_ok=True)
    context = json.load(sys.stdin)
    trial = context["trial"]
    request, reply = io_dir / f"request_{trial}.json", io_dir / f"reply_{trial}.json"
    tmp = request.with_suffix(".tmp")
    tmp.write_text(json.dumps(context, indent=1), encoding="utf-8")
    tmp.replace(request)
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        if reply.exists():
            print(reply.read_text(encoding="utf-8"))
            return
        time.sleep(POLL_SECONDS)
    sys.exit(f"no reply for trial {trial} within {WAIT_SECONDS:g} s")


if __name__ == "__main__":
    main()
