"""Fixed locations for the provider service process files."""

from __future__ import annotations

import os
from pathlib import Path

PID_NAME = ".provider-service.pid"
LOG_NAME = ".provider-service.log"
PROD_HOME = Path("/opt/synapsai/provider-service")


def package_root() -> Path:
    return Path(__file__).resolve().parents[2]


def service_home() -> Path:
    """Directory that owns ``.env``, the pid file, and the log.

    The CLI used to key these off the current working directory, so
    ``provider-service stop`` from ``/opt/synapsai`` missed the process
    started in ``/opt/synapsai/provider-service``.
    """
    configured = (os.getenv("PROVIDER_SERVICE_HOME") or "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    root = package_root()
    if (root / "pyproject.toml").is_file() or (root / ".env").is_file():
        return root
    synapsai_root = (os.getenv("SYNAPSAI_ROOT") or "").strip()
    if synapsai_root:
        candidate = Path(synapsai_root) / "provider-service"
        if candidate.is_dir():
            return candidate.resolve()
    if PROD_HOME.is_dir():
        return PROD_HOME.resolve()
    return Path.cwd().resolve()


def pid_path(home: Path | None = None) -> Path:
    return (home or service_home()) / PID_NAME


def log_path(home: Path | None = None) -> Path:
    return (home or service_home()) / LOG_NAME
