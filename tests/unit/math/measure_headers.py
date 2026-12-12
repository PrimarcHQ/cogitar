"""Apply the header budget to the top-level inclusive Source events from Clang."""

import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

def main():
    build, include = map(Path, sys.argv[1:])
    commands = json.loads((build / "compile_commands.json").read_text())
    entry, = (item for item in commands if item["file"].endswith("/math/register_math.cpp"))
    cmd = shlex.split(entry["command"])
    out = cmd.index("-o") + 1
    root = build / "measure_headers"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        trace = Path(folder) / "trace.json"
        cmd[out] = str(Path(folder) / "trace.o")
        cmd += [f"-ftime-trace={trace}", "-ftime-trace-granularity=0"]
        # Warm the same compiler invocation once without counting its trace.
        subprocess.run(cmd, cwd=entry["directory"], check=True, timeout=30)
        trace.unlink()
        subprocess.run(cmd, cwd=entry["directory"], check=True, timeout=30)
        events = json.loads(trace.read_text())["traceEvents"]

    # Inclusive timings already contain their nested includes; count the union.
    directory = Path(entry["directory"])
    intervals = []
    for index, event in enumerate(events):
        if event.get("name") != "Source" or event["ph"] not in ("X", "b"):
            continue
        path = (directory / event["args"]["detail"]).resolve()
        if not path.is_relative_to(include):
            continue
        start_us = event["ts"]
        if event["ph"] == "X":
            end_us = start_us + event["dur"]
        else:
            # Clang records each async source as adjacent begin and end events.
            end = events[index + 1]
            if end["ph"] != "e" or any(event[k] != end[k] for k in ("name", "id", "pid", "tid")):
                raise RuntimeError("unpaired Clang Source trace event")
            end_us = end["ts"]
        intervals.append((start_us, end_us))
    if not intervals:
        raise RuntimeError("Clang emitted no math header trace events")
    total_us = end_us = 0
    for start, end in sorted(intervals):
        total_us += max(0, end - max(start, end_us))
        end_us = max(end_us, end)
    budget_ms = 25 if sys.platform == "darwin" else 20
    print(f"math headers: {total_us / 1000:.3f} ms inclusive (limit {budget_ms} ms)")
    return int(total_us > budget_ms * 1000)

if __name__ == "__main__":
    sys.exit(main())
