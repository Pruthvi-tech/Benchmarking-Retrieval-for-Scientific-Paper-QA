"""Cross-path-safe Windows launcher & shutdown helper for ResearchQA.

Invoked by Start_Project.bat and Stop_Project.bat. Never triggers bulk experiments,
never invokes Gemini APIs, never reinstalls dependencies, and tracks owned PIDs strictly.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from typing import Optional, Tuple

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000
FRONTEND_HOST = "127.0.0.1"
FRONTEND_PORT = 5173

BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"
FRONTEND_URL = f"http://{FRONTEND_HOST}:{FRONTEND_PORT}"


def _is_port_open(host: str, port: int, timeout: float = 0.8) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def _check_backend_identity() -> Tuple[bool, str]:
    """Verifies that 127.0.0.1:8000 is specifically our ResearchQA FastAPI backend."""
    url = f"{BACKEND_URL}/api/v1/health"
    try:
        with urllib.request.urlopen(url, timeout=2.5) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            data = json.loads(resp.read().decode("utf-8"))
        if (
            isinstance(data, dict)
            and "database_available" in data
            and "bulk_experiments_auto_start" in data
            and "embeddings_and_indices" in data
        ):
            return True, f"ResearchQA FastAPI OK (papers={data.get('database_counts', {}).get('papers', '?')})"
        return False, "Unexpected JSON payload (not ResearchQA FastAPI)"
    except Exception as exc:
        return False, str(exc)


def _check_frontend_identity() -> Tuple[bool, str]:
    """Verifies that 127.0.0.1:5173 serves our built ResearchQA frontend."""
    try:
        with urllib.request.urlopen(FRONTEND_URL, timeout=2.5) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            body = resp.read().decode("utf-8", errors="ignore")
        if "ResearchQA" in body:
            return True, "ResearchQA Frontend OK"
        return False, "Unexpected HTML content (not ResearchQA Frontend)"
    except Exception as exc:
        return False, str(exc)


def _find_node_exe(hint: Optional[str] = None) -> Optional[Path]:
    candidates = []
    if hint:
        candidates.append(Path(hint))
    for base_env in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData"):
        val = os.environ.get(base_env)
        if val:
            if base_env == "LocalAppData":
                candidates.append(Path(val) / "Programs" / "nodejs" / "node.exe")
            else:
                candidates.append(Path(val) / "nodejs" / "node.exe")
    for path_dir in os.environ.get("PATH", "").split(os.pathsep):
        if path_dir.strip():
            candidates.append(Path(path_dir.strip().strip('"')) / "node.exe")

    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand.resolve()
    return None


def _get_process_cmdline_windows(pid: int) -> Optional[str]:
    """Queries Win32_Process CommandLine safely via PowerShell CIM (works on Windows 10/11)."""
    ps_cmd = (
        f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}' -ErrorAction SilentlyContinue; "
        f"if ($p) {{ $p.CommandLine }}"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=5,
        )
        out = (res.stdout or "").strip()
        return out if out else None
    except Exception:
        return None


def _is_pid_running_owned(pid: int, expected_markers: Tuple[str, ...]) -> Tuple[bool, str]:
    cmdline = _get_process_cmdline_windows(pid)
    if cmdline is None:
        return False, "not_running"
    low = cmdline.lower()
    if any(m.lower() in low for m in expected_markers):
        return True, cmdline
    return False, f"pid_reused_unrelated: {cmdline}"


def _spawn_detached(cmd: list[str], cwd: Path, log_path: Path, env: dict[str, str]) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    creationflags = 0
    if sys.platform == "win32":
        creationflags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
    with open(log_path, "ab") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
            close_fds=True,
        )
    return proc.pid


def cmd_start(root: Path, node_hint: Optional[str], open_browser: bool) -> int:
    python_exe = root / ".venv" / "Scripts" / "python.exe"
    backend_dir = root / "backend"
    frontend_dir = root / "frontend"
    db_path = backend_dir / "data" / "scientific_qa.db"
    dist_index = frontend_dir / "dist" / "index.html"
    vite_bin = frontend_dir / "node_modules" / "vite" / "bin" / "vite.js"
    runtime_dir = root / ".runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pre-flight asset & dependency validation (never reinstall or rebuild automatically)
    missing = []
    if not python_exe.exists():
        missing.append(f"Python virtual environment missing: {python_exe}")
    if not (backend_dir / "app" / "main.py").exists():
        missing.append(f"FastAPI entrypoint missing: {backend_dir / 'app' / 'main.py'}")
    if not db_path.exists():
        missing.append(f"SQLite benchmark database missing: {db_path}")
    node_exe = _find_node_exe(node_hint)
    if node_exe is None:
        missing.append("Node.js (node.exe) not found on PATH or standard install directories.")
    if not dist_index.exists():
        missing.append(
            f"Production frontend build missing: {dist_index} (run 'npm.cmd --prefix frontend run build' once first)."
        )
    if not vite_bin.exists():
        missing.append(
            f"Frontend dependencies missing: {vite_bin} (run 'npm.cmd --prefix frontend install' once first)."
        )
    if missing:
        print("[ERROR] Cannot start ResearchQA due to missing prerequisites:")
        for item in missing:
            print(f"  - {item}")
        return 1

    # 2. Check / start FastAPI backend (127.0.0.1:8000)
    backend_pid_file = runtime_dir / "backend.pid"
    if _is_port_open(BACKEND_HOST, BACKEND_PORT):
        ok, msg = _check_backend_identity()
        if not ok:
            print(
                f"[ERROR] Port {BACKEND_PORT} is already occupied by another service and failed ResearchQA health check ({msg})."
            )
            print("        Stop that process or free port 8000 before launching ResearchQA.")
            return 1
        print(f"[OK] Backend already running and verified at {BACKEND_URL} ({msg}). Reusing existing instance.")
    else:
        print(f"[INFO] Starting FastAPI backend on {BACKEND_URL} ...")
        be_env = os.environ.copy()
        be_pid = _spawn_detached(
            [
                str(python_exe),
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                BACKEND_HOST,
                "--port",
                str(BACKEND_PORT),
            ],
            cwd=backend_dir,
            log_path=runtime_dir / "backend.log",
            env=be_env,
        )
        backend_pid_file.write_text(str(be_pid), encoding="utf-8")

        ready = False
        last_err = "timeout"
        for _ in range(40):
            time.sleep(0.4)
            ok, msg = _check_backend_identity()
            if ok:
                ready = True
                last_err = msg
                break
            last_err = msg
        if not ready:
            print(f"[ERROR] FastAPI backend failed readiness check on {BACKEND_URL}: {last_err}")
            print(f"        Check log: {runtime_dir / 'backend.log'}")
            return 1
        print(f"[OK] FastAPI backend ready (PID {be_pid}): {last_err}")

    # 3. Check / start Production Vite preview server (127.0.0.1:5173)
    frontend_pid_file = runtime_dir / "frontend.pid"
    if _is_port_open(FRONTEND_HOST, FRONTEND_PORT):
        ok, msg = _check_frontend_identity()
        if not ok:
            print(
                f"[ERROR] Port {FRONTEND_PORT} is already occupied by another application ({msg})."
            )
            return 1
        print(f"[OK] Frontend already running and verified at {FRONTEND_URL}. Reusing existing instance.")
    else:
        print(f"[INFO] Starting production frontend server on {FRONTEND_URL} ...")
        fe_env = os.environ.copy()
        fe_env["PATH"] = str(node_exe.parent) + os.pathsep + fe_env.get("PATH", "")
        fe_pid = _spawn_detached(
            [
                str(node_exe),
                str(vite_bin),
                "preview",
                "--host",
                FRONTEND_HOST,
                "--port",
                str(FRONTEND_PORT),
                "--strictPort",
            ],
            cwd=frontend_dir,
            log_path=runtime_dir / "frontend.log",
            env=fe_env,
        )
        frontend_pid_file.write_text(str(fe_pid), encoding="utf-8")

        ready = False
        last_err = "timeout"
        for _ in range(30):
            time.sleep(0.35)
            ok, msg = _check_frontend_identity()
            if ok:
                ready = True
                last_err = msg
                break
            last_err = msg
        if not ready:
            print(f"[ERROR] Frontend preview server failed readiness check on {FRONTEND_URL}: {last_err}")
            print(f"        Check log: {runtime_dir / 'frontend.log'}")
            return 1
        print(f"[OK] Frontend ready (PID {fe_pid}): {last_err}")

    if open_browser:
        print(f"[INFO] Opening browser at {FRONTEND_URL} ...")
        webbrowser.open(FRONTEND_URL)
    else:
        print(f"[INFO] Skipping browser launch (--no-browser). Open {FRONTEND_URL} manually.")

    return 0


def _stop_owned_service(name: str, pid_file: Path, expected_markers: Tuple[str, ...]) -> None:
    if not pid_file.exists():
        print(f"[INFO] {name}: no tracked PID file ({pid_file.name}); already stopped or externally managed.")
        return

    raw = pid_file.read_text(encoding="utf-8").strip()
    if not raw.isdigit():
        print(f"[WARN] {name}: invalid PID file content '{raw}'. Removing stale PID file.")
        pid_file.unlink(missing_ok=True)
        return

    pid = int(raw)
    owned, detail = _is_pid_running_owned(pid, expected_markers)
    if not owned:
        if detail == "not_running":
            print(f"[INFO] {name} (PID {pid}) is already stopped.")
        else:
            print(f"[WARN] {name}: refusing to terminate PID {pid} ({detail}).")
        pid_file.unlink(missing_ok=True)
        return

    res = subprocess.run(
        ["taskkill", "/PID", str(pid), "/T", "/F"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if res.returncode == 0:
        print(f"[OK] Stopped {name} (PID {pid}). Data and logs preserved.")
        pid_file.unlink(missing_ok=True)
    else:
        print(f"[ERROR] Failed to stop {name} (PID {pid}): {res.stderr.strip() or res.stdout.strip()}")


def cmd_stop(root: Path) -> int:
    runtime_dir = root / ".runtime"
    _stop_owned_service("Frontend", runtime_dir / "frontend.pid", ("vite", "frontend", "5173"))
    _stop_owned_service("Backend", runtime_dir / "backend.pid", ("uvicorn", "app.main:app", "8000"))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ResearchQA one-click launcher helper")
    parser.add_argument("action", choices=["start", "stop"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--node-exe", default=None)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    if args.action == "start":
        return cmd_start(root=root, node_hint=args.node_exe, open_browser=not args.no_browser)
    return cmd_stop(root=root)


if __name__ == "__main__":
    raise SystemExit(main())
