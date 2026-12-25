"""HTTP front for Beam.

One process holds the Beam adapter. Callers send ``backend=beam`` and an
operation. Beam credentials are read from this process environment.
"""

from __future__ import annotations

import asyncio
import inspect
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse

from provider_service.paths import service_home
from provider_service.providers.schema import (
    ApplicationLogs,
    InferenceRoute,
    InstanceHealth,
    ModelStatusSummary,
    ProviderInstance,
)
from provider_service.settings import InferenceBackendError

app = FastAPI(title="Provider service")

# GNU AGPL section 13: anyone interacting with this process over the network
# must be able to obtain the corresponding source. A modified deployment sets
# PROVIDER_SERVICE_SOURCE_URL to the network location of that modified source.
DEFAULT_SOURCE_URL = "https://github.com/synapsai-cloud/provider-service"

_ADAPTERS: dict[str, Any] = {}
# Deploy and checkpoint waits run for minutes. Status polls must not queue
# behind them: infra treats a 120s /v1 timeout as the service being down.
_OP_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="provider-op")
_BACKENDS = ("beta9", "beam")
_OPS = {
    "base_url",
    "request_api_key",
    "remember_url",
    "model_inference_url",
    "openai_api_base",
    "footprint_url",
    "list_functions",
    "list_instances",
    "summarize_instances",
    "summarize_models",
    "deploy_model",
    "deploy_custom_function",
    "deploy_vllm_function",
    "deployment_storage_gb",
    "upsert_scaling_policy",
    "delete_function",
    "delete_pod",
    "get_model_logs",
    "check_persistent_instances",
    "assign_request",
    "release_request",
    "read_application_logs",
}
_TYPES = {
    "ApplicationLogs": ApplicationLogs,
    "InferenceRoute": InferenceRoute,
    "InstanceHealth": InstanceHealth,
    "ModelStatusSummary": ModelStatusSummary,
    "ProviderInstance": ProviderInstance,
}


def load_env_file() -> None:
    """Load ``.env`` without overriding variables already set in the process."""
    candidates = (
        service_home() / ".env",
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    )
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        for raw in resolved.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line == "" or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)


def _canonical_backend(name: str) -> str:
    if name == "beam":
        return "beta9"
    return name


def _adapter(name: str) -> Any:
    name = _canonical_backend(name)
    if name != "beta9":
        raise InferenceBackendError(
            "backend must be one of: " + ", ".join(_BACKENDS) + f" (got {name!r})"
        )
    cached = _ADAPTERS.get(name)
    if cached is not None:
        return cached
    from provider_service.providers.beta9.adapter import Beta9Adapter

    cached = Beta9Adapter()
    _ADAPTERS[name] = cached
    return cached


def _special(backend: str, op: str, args: dict[str, Any]) -> Any:
    backend = _canonical_backend(backend)
    if backend == "beta9" and op == "infra_usage":
        from provider_service.providers.beta9.usage import fetch_usage_report

        return fetch_usage_report()
    if backend == "beta9" and op == "gpu_inventory":
        from provider_service.providers.beta9.inventory import worker_gpu_rows

        rows = worker_gpu_rows()
        if rows is None:
            return None
        return [
            {"gpu": row[1], "vram_mb": row[0], "usd_per_hour": row[2], "max_count": row[3]}
            for row in rows
        ]
    if backend == "beta9" and op == "split_capacity":
        from provider_service.providers.beta9.capacity import split_capacity

        return list(split_capacity(int(args.get("min_instances") or 0), int(args.get("max_instances") or 0)))
    if backend == "beta9" and op == "checkpoint_enabled":
        from provider_service.settings import beam_checkpoint_enabled

        return beam_checkpoint_enabled()
    if backend == "beta9" and op == "wait_for_checkpoint":
        from provider_service.providers.beta9.app import wait_for_checkpoint

        wait_for_checkpoint(
            str(args.get("model_id") or ""),
            timeout_s=args.get("timeout_s"),
            poll_s=float(args.get("poll_s") or 5.0),
        )
        return None
    if backend == "beta9" and op == "edge_headers":
        from provider_service.providers.beta9.guest_gate import edge_headers
        from provider_service.settings import beam_api_token

        return edge_headers(str(args.get("model_id") or ""), beam_api_token())
    raise KeyError(op)


def dispatch(backend: str, op: str, args: dict[str, Any]) -> Any:
    try:
        return _special(backend, op, args)
    except KeyError:
        pass
    if op not in _OPS:
        raise InferenceBackendError(f"Unknown provider operation {op!r}")
    target = _adapter(backend)
    if op == "base_url":
        return target.base_url
    method = getattr(target, op, None)
    if not callable(method):
        raise InferenceBackendError(f"{backend} does not implement {op}")
    return method(**args)


def encode(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        payload = {"__type__": type(value).__name__}
        for field in fields(value):
            payload[field.name] = encode(getattr(value, field.name))
        return payload
    if isinstance(value, tuple):
        return [encode(item) for item in value]
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {str(key): encode(item) for key, item in value.items()}
    return value


def _authorized(authorization: str | None) -> bool:
    expected = (os.getenv("PROVIDER_SERVICE_TOKEN") or "").strip()
    if expected == "":
        return False
    presented = (authorization or "").strip()
    prefix = "Bearer "
    if presented.startswith(prefix):
        presented = presented[len(prefix):].strip()
    return presented == expected


def source_url() -> str:
    configured = (os.getenv("PROVIDER_SERVICE_SOURCE_URL") or "").strip()
    return configured or DEFAULT_SOURCE_URL


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "license": "AGPL-3.0-only", "source": source_url()}


@app.post("/v1")
async def invoke(body: dict[str, Any], authorization: str | None = Header(default=None)) -> JSONResponse:
    if not _authorized(authorization):
        return JSONResponse({"ok": False, "error": "Unauthorized", "type": "AuthError"}, status_code=401)
    backend = str(body.get("backend") or "").strip().lower()
    op = str(body.get("op") or "").strip()
    args = body.get("args") or {}
    if not isinstance(args, dict):
        return JSONResponse(
            {"ok": False, "error": "args must be an object", "type": "InferenceBackendError"},
            status_code=400,
        )
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            _OP_EXECUTOR,
            _run_dispatch,
            backend,
            op,
            args,
        )
    except Exception as exc:
        known = isinstance(exc, InferenceBackendError)
        return JSONResponse(
            {"ok": False, "error": str(exc) or type(exc).__name__, "type": type(exc).__name__},
            status_code=400 if known else 500,
        )
    return JSONResponse({"ok": True, "result": encode(result)})


def _run_dispatch(backend: str, op: str, args: dict[str, Any]) -> Any:
    result = dispatch(backend, op, args)
    if inspect.iscoroutine(result):
        return asyncio.run(result)
    return result
