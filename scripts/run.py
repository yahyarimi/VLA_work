"""Run a command from the repository root and keep a local JSON record."""

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def record_run(command: list[str], output_root: Path) -> int:
    """Save the starting state before executing, even if the command later fails."""
    started = datetime.now(timezone.utc)
    record = {
        "command": command,
        "commit": git("rev-parse", "--verify", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "recorder_python": platform.python_version(),
        "platform": platform.platform(),
        "started_utc": started.isoformat(),
        "exit_code": None,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=started.strftime("%Y%m%dT%H%M%SZ-"), dir=output_root.resolve()))
    path = folder / "run.json"
    print(f"Run record: {path}", flush=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    try:
        result = subprocess.run(command, cwd=ROOT, env={**os.environ, "VLA_RUN_DIR": str(folder)})
        code = result.returncode
    except OSError as error:
        record["launch_error"] = str(error)
        print(error, file=sys.stderr)
        code = 127 if isinstance(error, FileNotFoundError) else 126

    record["exit_code"] = code
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python3 scripts/run.py COMMAND [ARG ...]")
    sys.exit(record_run(sys.argv[1:], ROOT / "runs"))
