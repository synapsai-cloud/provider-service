"""Start, stop, and restart the provider service process."""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from provider_service.paths import LOG_NAME, PID_NAME, log_path, pid_path, service_home
from provider_service.server import load_env_file

_STARTUP_TIMEOUT = 60.0
_STOP_TIMEOUT = 10.0
_HEALTH_TIMEOUT = 2.0


def require_token() -> None:
    load_env_file()
    if (os.getenv("PROVIDER_SERVICE_TOKEN") or "").strip() == "":
        raise SystemExit("PROVIDER_SERVICE_TOKEN is required")


def listen_address() -> tuple[str, int]:
    # Bind every interface so the infra container can reach this host process.
    # Loopback-only would accept callers on this machine and refuse Docker.
    host = (os.getenv("PROVIDER_SERVICE_HOST") or "0.0.0.0").strip()
    port = int((os.getenv("PROVIDER_SERVICE_PORT") or "8091").strip())
    return host, port


def start(directory: Path | None = None) -> None:
    """Run the service in the background."""
    directory = _directory(directory)
    require_token()
    host, port = listen_address()
    holders = _provider_listeners(port)
    recorded = _read_pid(directory)
    if recorded is not None and process_alive(recorded):
        raise SystemExit(f"provider service is already running (pid {recorded})")
    if holders:
        raise SystemExit(
            f"provider service is already running (pid {holders[0]}); "
            f"pid file is stale or missing. Run provider-service stop."
        )
    if _port_accepts_tcp(host, port):
        raise SystemExit(f"port {port} is already in use")
    _clear_pid(directory)
    log_file = log_path(directory)
    command = [sys.executable, "-m", "provider_service", "run"]
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with log_file.open("ab") as log:
        log.write(f"\n--- provider-service start {stamp} ---\n".encode("utf-8"))
        log.flush()
        proc = subprocess.Popen(
            command,
            cwd=directory,
            env=os.environ.copy(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            **_detach_kwargs(),
        )
    _write_pid(directory, proc.pid)
    if not _wait_until_listening(proc, host, port):
        code = proc.poll()
        terminate_process(proc.pid)
        _clear_pid(directory)
        detail = f" ({code})" if code is not None else ""
        raise SystemExit(f"provider service failed to start{detail}; see {log_file}")
    print(f"provider service started (pid {proc.pid})")


def stop(directory: Path | None = None) -> None:
    """Stop the background service, including a listener the pid file lost track of."""
    directory = _directory(directory)
    load_env_file()
    _host, port = listen_address()
    targets = _stop_targets(directory, port)
    if not targets:
        _clear_pid(directory)
        print("provider service is not running")
        return
    for pid in targets:
        _stop_pid(pid)
    _clear_pid(directory)
    print("provider service stopped")


def restart(directory: Path | None = None) -> None:
    stop(directory)
    start(directory)


def status(directory: Path | None = None) -> None:
    """Print the pid file, the live listener, and whether /health answers."""
    directory = _directory(directory)
    load_env_file()
    host, port = listen_address()
    recorded = _read_pid(directory)
    holders = listening_pids(port)
    health = _health_ok(host, port)
    print(f"home: {directory}")
    print(f"pid file: {pid_path(directory)} -> {recorded if recorded is not None else 'missing'}")
    if recorded is not None:
        print(f"pid file process: {'alive' if process_alive(recorded) else 'dead'}")
    print(f"listen {host}:{port}: {', '.join(str(pid) for pid in holders) or 'none'}")
    print(f"health: {'ok' if health else 'unreachable'}")
    if recorded is not None and holders and recorded not in holders:
        print("pid file does not match the process listening on the service port")
    if holders and not health:
        print("listener is up and /health is not answering")


def dispatch(argv: list[str] | None, serve: Callable[[], None]) -> None:
    parser = argparse.ArgumentParser(prog="provider-service")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("start", help="Start the service in the background.")
    commands.add_parser("stop", help="Stop the background service.")
    commands.add_parser("restart", help="Stop the service, then start it again.")
    commands.add_parser("status", help="Show the pid file, listener, and health.")
    commands.add_parser("run", help="Run the service in the foreground.")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "start":
        start()
    elif args.command == "stop":
        stop()
    elif args.command == "restart":
        restart()
    elif args.command == "status":
        status()
    else:
        serve()


def process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        return _windows_process_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def terminate_process(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return


def listening_pids(port: int) -> list[int]:
    if os.name == "nt":
        return _windows_listening_pids(port)
    return _linux_listening_pids(port)


def _directory(directory: Path | None) -> Path:
    return (directory or service_home()).resolve()


def _stop_targets(directory: Path, port: int) -> list[int]:
    found: list[int] = []
    recorded = _read_pid(directory)
    if recorded is not None and process_alive(recorded):
        found.append(recorded)
    for pid in _provider_listeners(port):
        if pid not in found:
            found.append(pid)
    return found


def _provider_listeners(port: int) -> list[int]:
    return [pid for pid in listening_pids(port) if _is_provider_process(pid)]


def _stop_pid(pid: int) -> None:
    terminate_process(pid)
    if _wait_until_stopped(pid):
        return
    if os.name != "nt":
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    if not _wait_until_stopped(pid, timeout=2):
        raise SystemExit(f"provider service did not stop (pid {pid})")


def _read_pid(directory: Path) -> int | None:
    path = pid_path(directory)
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8").strip()
    if not text.isdigit():
        return None
    return int(text)


def _write_pid(directory: Path, pid: int) -> None:
    pid_path(directory).write_text(f"{pid}\n", encoding="utf-8")


def _clear_pid(directory: Path) -> None:
    pid_path(directory).unlink(missing_ok=True)


def _detach_kwargs() -> dict[str, int | bool]:
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        return {"creationflags": flags}
    return {"start_new_session": True}


def _probe_host(host: str) -> str:
    if host in {"0.0.0.0", "::", ""}:
        return "127.0.0.1"
    return host


def _port_accepts_tcp(host: str, port: int) -> bool:
    try:
        with socket.create_connection((_probe_host(host), port), timeout=0.5):
            return True
    except OSError:
        return False


def _health_ok(host: str, port: int) -> bool:
    url = f"http://{_probe_host(host)}:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=_HEALTH_TIMEOUT) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def _wait_until_listening(proc: subprocess.Popen[bytes], host: str, port: int) -> bool:
    deadline = time.monotonic() + _STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        owners = listening_pids(port)
        if proc.pid in owners and _health_ok(host, port):
            return True
        if not owners and process_alive(proc.pid) and _health_ok(host, port):
            # Port listing can fail under a restricted /proc. Recheck the child
            # after the health reply so a stranger on the port cannot count.
            time.sleep(0.2)
            if proc.poll() is None and _health_ok(host, port):
                return True
        time.sleep(0.2)
    return False


def _wait_until_stopped(pid: int, timeout: float = _STOP_TIMEOUT) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        if not process_alive(pid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)


def _is_provider_process(pid: int) -> bool:
    command = _process_command(pid).lower()
    return "provider_service" in command or "provider-service" in command


def _process_command(pid: int) -> str:
    if os.name == "nt":
        return _windows_process_command(pid)
    path = Path(f"/proc/{pid}/cmdline")
    try:
        return path.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


def _linux_listening_pids(port: int) -> list[int]:
    inodes = _linux_listen_inodes(port)
    if not inodes:
        return []
    found: list[int] = []
    proc = Path("/proc")
    try:
        entries = list(proc.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        fd_dir = entry / "fd"
        try:
            descriptors = list(fd_dir.iterdir())
        except OSError:
            continue
        for descriptor in descriptors:
            try:
                target = os.readlink(descriptor)
            except OSError:
                continue
            if target.startswith("socket:[") and target[8:-1] in inodes:
                found.append(int(entry.name))
                break
    return found


def _linux_listen_inodes(port: int) -> set[str]:
    wanted = f"{port:04X}"
    inodes: set[str] = set()
    for table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        try:
            lines = table.read_text(encoding="utf-8").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 10:
                continue
            local = parts[1]
            state = parts[3]
            inode = parts[9]
            if state != "0A":
                continue
            _addr, _, hex_port = local.partition(":")
            if hex_port.upper() == wanted:
                inodes.add(inode)
    return inodes


def _windows_listening_pids(port: int) -> list[int]:
    try:
        output = subprocess.check_output(
            ["netstat", "-ano", "-p", "tcp"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    found: list[int] = []
    suffix = f":{port}"
    for line in output.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0].upper() != "TCP":
            continue
        local, state, pid_text = parts[1], parts[3], parts[4]
        if state.upper() != "LISTENING" or not local.endswith(suffix):
            continue
        if pid_text.isdigit():
            pid = int(pid_text)
            if pid not in found:
                found.append(pid)
    return found


def _windows_process_command(pid: int) -> str:
    try:
        output = subprocess.check_output(
            ["wmic", "process", "where", f"ProcessId={pid}", "get", "CommandLine", "/value"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    for line in output.splitlines():
        if line.startswith("CommandLine="):
            return line.split("=", 1)[1]
    return ""


def _windows_process_alive(pid: int) -> bool:
    import ctypes

    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    kernel.GetExitCodeProcess.restype = ctypes.c_int
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    code = ctypes.c_ulong()
    ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel.CloseHandle(handle)
    return bool(ok) and code.value == 259
