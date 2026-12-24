"""Install the project in its own virtual environment and run a smoke check."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent


def write_if_missing(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as file:
            file.write(text)
    except FileExistsError:
        pass


def client_examples(python):
    mode = ROOT / "private" / "demo"
    args = ["-m", "cat_observer.mcp_server", "--demo", "--history-dir", str(mode / "history")]
    spec = {"command": python, "args": args}
    def dump(value):
        return json.dumps(value, ensure_ascii=False)

    write_if_missing(ROOT / "private/mcp.codex.toml", "[mcp_servers.cat-observation]\n"
                     f"command = {dump(python)}\nargs = {dump(args)}\n")
    write_if_missing(ROOT / "private/mcp.hermes.yaml", f"mcp_servers:\n  cat-observation: {dump(spec)}\n")


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def install(extra):
    target = ROOT / ".venv"
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(target)
    run(str(python), "-m", "pip", "install", "-e", f".[{extra}]")
    return str(python)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("demo", "nas", "workstation"), default="demo")
    args = parser.parse_args()
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        parser.error("Run this installer with Python 3.11–3.13.")
    if args.role == "nas" and not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        parser.error("The NAS role needs FFmpeg and FFprobe on PATH.")
    extra = {"demo": "agent", "nas": "agent,nas", "workstation": "gpu"}[args.role]
    python = install(extra)
    if args.role in ("demo", "nas"):
        run(python, "-m", "cat_observer.mcp_server", "--self-test")
        run(python, "examples/smoke_mcp.py")
        client_examples(python)
        print("MCP examples: private/mcp.codex.toml, private/mcp.hermes.yaml")
    if args.role == "nas":
        run(python, "nas/realtime_service.py", "--help")
        run(python, "nas/trajectory_job.py", "--help")
        run(python, "examples/smoke_trajectory.py")
        write_if_missing(ROOT / "config/realtime.json", (ROOT / "config/realtime.example.json").read_text(encoding="utf-8"))
        (ROOT / "private/knowledge").mkdir(parents=True, exist_ok=True)
        print("Optional private tools: see INSTALL.md for camera mapping and knowledge files.")
        print("To use live data, fill config/realtime.json before starting the NAS services.")
    if args.role == "workstation":
        run(python, "examples/smoke_training.py")
    if args.role != "demo":
        write_if_missing(ROOT / "config/detection-classes.json",
                         (ROOT / "config/detection-classes.example.json").read_text(encoding="utf-8"))
    print(f"Ready: {python}")


if __name__ == "__main__":
    main()
