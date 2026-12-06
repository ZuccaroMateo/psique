"""Run psique on a frozen copy of the source and keep the output with its provenance.

Each run gets its own folder under results/local/: the source snapshot it executed,
output.txt, and manifest.json with the command, exit status and source hashes.
Relative output paths (for example --csv series.csv) land inside the snapshot.

    python3 scripts/frozen_run.py run -- check --fast
    python3 scripts/frozen_run.py python -- scripts/check_toy_reduction.py
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
DOCS = ("README.md", "MODEL_BASIS.md", "RESULTS.md", "TOY_MODEL.md")
RESULTS = Path("results") / "local"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def source_files(root):
    paths = [root / name for name in DOCS if (root / name).exists()]
    if (root / "calibration_profile.json").exists():
        paths.append(root / "calibration_profile.json")
    for folder in ("psique", "tests", "scripts"):
        paths += [p for p in (root / folder).rglob("*")
                  if p.is_file() and p.suffix in (".py", ".html")
                  and "__pycache__" not in p.parts]
    return {p.relative_to(root).as_posix(): p for p in paths}


def run(arguments, python_command=False, root=ROOT):
    """Snapshot the source, run the command inside the snapshot, return (exit code, run folder)."""
    files = source_files(root)
    hashes = {name: digest(path) for name, path in files.items()}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = root / RESULTS / f"{stamp}-{uuid4().hex[:8]}"
    source_dir = run_dir / "source"
    for name, path in files.items():
        target = source_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        if digest(target) != hashes[name]:
            raise ValueError(f"Source changed during snapshot: {name}")
    prefix = [sys.executable, "-X", "utf8", "-B"]
    command = prefix + (arguments if python_command else ["-m", "psique", "--color", "never"] + arguments)
    meta = {"host": socket.gethostname(), "python": sys.executable,
            "python_version": sys.version, "command": command, "cwd": str(source_dir),
            "started_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": hashes}
    write_json(run_dir / "manifest.json", meta)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    with (run_dir / "output.txt").open("w", encoding="utf-8") as output:
        with subprocess.Popen(command, cwd=source_dir, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8") as process:
            for line in process.stdout:
                output.write(line)
                output.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
            code = process.wait()
    meta.update(exit_code=code, finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(run_dir / "manifest.json", meta)
    print(f"Results: {run_dir}", flush=True)
    return code, run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "python"),
                        help="run: a psique command; python: any Python arguments")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    if not arguments:
        parser.error("a command is needed; for example: run -- check --fast")
    code, _ = run(arguments, python_command=args.action == "python")
    return code


if __name__ == "__main__":
    sys.exit(main())
