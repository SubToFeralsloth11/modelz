"""Activity log: each build/view/snap/restore writes a small JSON record under ~/.modelz/activity so the
Modelz app can show which coding agents are working on which models. Recording never breaks a command."""
from __future__ import annotations

import contextlib
import functools
import json
import os
import subprocess
import time

ACTIVITY_DIR = os.path.expanduser(os.environ.get("MODELZ_ACTIVITY_DIR", "~/.modelz/activity"))
KEEP_SECONDS = 24 * 3600

# executable name -> display name. Keep in sync with AGENTS in app/Modelz.swift.
AGENTS = {"omp": "omp", "claude": "Claude Code", "codex": "Codex", "gemini": "Gemini CLI", "opencode": "opencode",
          "cursor-agent": "Cursor Agent", "aider": "Aider", "goose": "Goose", "amp": "Amp"}
INTERPRETERS = ("node", "bun", "deno", "python", "python3")


def agent_kind(args: str) -> str | None:
    """Which agent a process command line belongs to, or None."""
    toks = args.split()
    if not toks:
        return None
    exe = os.path.basename(toks[0])
    if exe in AGENTS:
        return exe
    if exe in INTERPRETERS or exe.startswith("python"):
        for t in toks[1:3]:
            low = t.lower()
            if "claude-code" in low:
                return "claude"
            if "@openai/codex" in low:
                return "codex"
            name = os.path.splitext(os.path.basename(low))[0]
            if name in AGENTS:
                return name
    return None


@functools.lru_cache(maxsize=1)
def detect_agent() -> dict | None:
    """Nearest ancestor process that is a coding agent: {kind, name, pid}."""
    try:
        out = subprocess.run(["ps", "-axww", "-o", "pid=,ppid=,args="], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    procs = {}
    for line in out.splitlines():
        f = line.split(None, 2)
        if len(f) == 3 and f[0].isdigit() and f[1].isdigit():
            procs[int(f[0])] = (int(f[1]), f[2])
    pid, seen = os.getppid(), set()
    while pid > 1 and pid in procs and pid not in seen:
        seen.add(pid)
        ppid, args = procs[pid]
        kind = agent_kind(args)
        if kind:
            return {"kind": kind, "name": AGENTS[kind], "pid": pid}
        pid = ppid
    for env, kind in (("OMPCODE", "omp"), ("CLAUDECODE", "claude"), ("CODEX_SANDBOX", "codex")):
        if os.environ.get(env):
            return {"kind": kind, "name": AGENTS[kind], "pid": None}
    return None


def _save(rec: dict) -> None:
    try:
        os.makedirs(ACTIVITY_DIR, exist_ok=True)
        tmp = rec["_path"] + ".tmp"
        with open(tmp, "w") as f:
            json.dump({k: v for k, v in rec.items() if not k.startswith("_")}, f)
        os.replace(tmp, rec["_path"])
    except OSError:
        pass


def _prune() -> None:
    cutoff = time.time() - KEEP_SECONDS
    try:
        with os.scandir(ACTIVITY_DIR) as it:
            for e in it:
                if e.stat().st_mtime < cutoff:
                    os.remove(e.path)
    except OSError:
        pass


@contextlib.contextmanager
def track(cmd: str, script: str | None = None):
    """Record one modelz command. Yields the record dict; set fields like ok/status on it."""
    now = time.time()
    rec = {"v": 1, "pid": os.getpid(), "cmd": cmd, "script": os.path.realpath(script) if script else None,
           "cwd": os.getcwd(), "agent": detect_agent(), "session_file": os.environ.get("PI_SESSION_FILE"),
           "state": "running", "started": now,
           "_path": os.path.join(ACTIVITY_DIR, f"{int(now * 1000)}-{os.getpid()}.json")}
    _prune()
    _save(rec)
    try:
        yield rec
    except BaseException as e:
        rec["ok"] = False
        rec.setdefault("error", f"{type(e).__name__}: {e}")
        raise
    finally:
        rec["state"] = "finished"
        rec["finished"] = time.time()
        _save(rec)


def record_build(rec: dict, res: dict) -> None:
    rec.update(ok=res["ok"], status=res["status"], warnings=res["warnings"], failed=res["failed"],
               parts=res["parts"], tris=res["tris"], images=res["images"], report=res["report_path"], out=res["out"],
               error=res["error"])
