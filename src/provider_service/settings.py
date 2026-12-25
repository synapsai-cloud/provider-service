"""Beam settings for the provider service.

This process only runs Beam. InferX, Modal, and Runpod live in ``modules``.
``INFERENCE_BACKEND`` must be ``beam``.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Any

from provider_service.providers.beta9.gpus import (
    BEAM_ONDEMAND_GPUS,
    BEAM_POD_GPUS,
    MAX_GPU_COUNT,
)

INFERENCE_BACKENDS = ("beta9",)
_V3_BACKENDS = frozenset({"beta9"})
_BACKEND_LABELS = {"beta9": "beta9", "beam": "beta9"}
_APP_PREFIX = "synapsai-"
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

DEFAULT_LISTEN_PORT = 8000


class InferenceBackendError(Exception):
    pass


class OutOfCapacityError(InferenceBackendError):
    """Beam cannot place this workload because it has no compute capacity."""


def _first_nonempty(*values: str | None) -> str:
    for value in values:
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return ""


def inference_backend_setting() -> str:
    """Return ``INFERENCE_BACKEND``. An empty value is an error."""
    raw = _first_nonempty(os.getenv("INFERENCE_BACKEND"))
    if raw.startswith("="):
        raw = raw[1:].strip()
    if raw == "":
        raise InferenceBackendError(
            "INFERENCE_BACKEND must be set to one provider "
            "(beta9)"
        )
    return raw


def resolve_inference_backend(name: str | None = None) -> str:
    """Return one known provider.

    ``name`` is that provider. With no name, ``INFERENCE_BACKEND`` must itself
    be a single provider. A route list is not a provider name.
    """
    if name is not None and str(name).strip() != "":
        resolved = str(name).strip().lower()
    else:
        resolved = inference_backend_setting().lower()
    if resolved == "beam":
        resolved = "beta9"
    if resolved not in INFERENCE_BACKENDS:
        allowed = ", ".join(INFERENCE_BACKENDS)
        raise InferenceBackendError(
            "INFERENCE_BACKEND must name one provider "
            f"({allowed}) "
            f"(got {resolved!r})"
        )
    return resolved


@dataclass(frozen=True)
class BackendRoute:
    """One scaling rule. ``op`` is ``=``, ``>=``, ``>``, ``<=``, ``<``, ``warm``, or ``burst``."""

    op: str
    value: int
    backend: str


_ROUTE_RE = re.compile(
    r"^(?:min_workers|min_instances)\s*(>=|<=|>|<|=)\s*(\d+)\s*[=:]\s*([a-z0-9_-]+)$",
    re.IGNORECASE,
)
_ROLE_ROUTE_RE = re.compile(r"^(warm|burst)\s*[=:]\s*([a-z0-9_-]+)$", re.IGNORECASE)


def parse_backend_routes(raw: str | None = None) -> list[BackendRoute]:
    """Parse ``INFERENCE_BACKEND`` when it is a route list.

    A single provider such as ``beam`` has no routes. Rules are comma,
    semicolon, or newline separated and evaluated in order.
    A scaling rule names ``beam`` only. Other providers run in ``modules``.
    A scaling policy that matches no rule is an error.
    """
    if raw is None:
        text = inference_backend_setting()
    else:
        text = str(raw or "").strip()
        if text.startswith("="):
            text = text[1:].strip()
    if text == "" or text.lower() in INFERENCE_BACKENDS or text.lower() == "beam":
        return []
    routes: list[BackendRoute] = []
    for part in re.split(r"[,;\n]+", text):
        piece = part.strip()
        if piece == "":
            continue
        if piece.startswith("="):
            piece = piece[1:].strip()
        role_match = _ROLE_ROUTE_RE.fullmatch(piece)
        if role_match is not None:
            backend = role_match.group(2).lower()
            if backend == "beam":
                backend = "beta9"
            _require_backend_name(backend, piece)
            routes.append(BackendRoute(op=role_match.group(1).lower(), value=0, backend=backend))
            continue
        match = _ROUTE_RE.fullmatch(piece)
        if match is None:
            raise InferenceBackendError(
                "INFERENCE_BACKEND is one provider, or rules like "
                f"min_workers>=1=beam (got {piece!r})"
            )
        backend = match.group(3).lower()
        if backend == "beam":
            backend = "beta9"
        _require_backend_name(backend, piece)
        routes.append(BackendRoute(op=match.group(1), value=int(match.group(2)), backend=backend))
    return routes


def _require_backend_name(backend: str, piece: str) -> None:
    if backend not in INFERENCE_BACKENDS:
        allowed = ", ".join(INFERENCE_BACKENDS)
        raise InferenceBackendError(
            f"INFERENCE_BACKEND provider must be one of: {allowed} (got {piece!r})"
        )


def _route_matches(route: BackendRoute, min_workers: int) -> bool:
    if route.op in {"warm", "burst"}:
        return False
    if route.op == "=":
        return min_workers == route.value
    if route.op == ">=":
        return min_workers >= route.value
    if route.op == ">":
        return min_workers > route.value
    if route.op == "<=":
        return min_workers <= route.value
    if route.op == "<":
        return min_workers < route.value
    return False


def select_inference_backend(*, min_workers: int, routes: str | None = None) -> str:
    """Pick a provider from ``INFERENCE_BACKEND``.

    A single provider always wins. ``min_workers`` rules are evaluated in
    order. ``warm`` and ``burst`` apply when those are the only rules.
    A policy that matches nothing raises.
    """
    workers = int(min_workers or 0)
    parsed = parse_backend_routes(routes)
    for route in parsed:
        if _route_matches(route, workers):
            return route.backend
    if not parsed:
        if routes is not None and str(routes).strip() != "":
            return resolve_inference_backend(str(routes).strip())
        return resolve_inference_backend()
    warm = next((route.backend for route in parsed if route.op == "warm"), None)
    burst = next((route.backend for route in parsed if route.op == "burst"), None)
    if workers > 0 and warm:
        return warm
    if workers <= 0 and burst:
        return burst
    if warm or burst:
        return warm or burst
    raise InferenceBackendError("INFERENCE_BACKEND has no provider for this scaling policy")


def backend_names_in_use() -> list[str]:
    """Providers named by ``INFERENCE_BACKEND``. Nothing else is added."""
    routes = parse_backend_routes()
    if not routes:
        return [resolve_inference_backend()]
    names: list[str] = []
    for route in routes:
        if route.backend not in names:
            names.append(route.backend)
    return names


def uses_inference_v3(backend: Any) -> bool:
    name = getattr(backend, "backend_name", None)
    if not name:
        name = resolve_inference_backend()
    return name in _V3_BACKENDS


def backend_label(backend: Any = None) -> str:
    name = getattr(backend, "backend_name", None) if backend is not None else None
    if not name:
        name = resolve_inference_backend()
    return _BACKEND_LABELS.get(name, name or "provider")


def _sanitized_model_id(model_id: str) -> str:
    name = str(model_id or "").strip()
    if name == "":
        raise InferenceBackendError("model_id is required")
    if _MODEL_ID_RE.fullmatch(name):
        return name
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._")
    if sanitized == "" or not _MODEL_ID_RE.fullmatch(sanitized):
        raise InferenceBackendError(f"model_id {model_id!r} cannot be used as an app name")
    return sanitized


def synapsai_app_name(model_id: str) -> str:
    """Stable lowercase Beam app name for a SynapsAI model."""
    raw = _sanitized_model_id(model_id).lower()
    cleaned = re.sub(r"[^a-z0-9.-]+", "-", raw).strip("-.")
    if cleaned == "":
        raise InferenceBackendError(f"model_id {model_id!r} cannot be used as an app name")
    name = f"{_APP_PREFIX}{cleaned}"
    return name[:63].strip("-.")


def function_name_from_app(app_name: str) -> str:
    name = str(app_name or "").strip()
    if name.startswith(_APP_PREFIX):
        return name[len(_APP_PREFIX):]
    return name


def cuda_visible_devices_value(gpu_count: int) -> str:
    """Logical CUDA ids for a container that was given ``gpu_count`` GPUs.

    Providers expose those GPUs to the process as ``0..N-1``. Setting this
    explicitly avoids a load failure when the host leaves ``CUDA_VISIBLE_DEVICES``
    unset.
    """
    count = int(gpu_count or 1)
    if count < 1:
        raise InferenceBackendError("gpu_count must be a positive integer")
    return ",".join(str(index) for index in range(count))


@dataclass(frozen=True)
class GpuCard:
    """One provider GPU. ``usd_per_hour`` is the provider list price for a single card."""

    name: str
    vram_mb: int
    usd_per_hour: float


def gpu_catalog(backend: str, *, warm: bool = False, gpu_count: int = 1) -> tuple:
    """Beam card rows. Burst pods are the default. ``warm`` is the reserved list.

    A custom control plane replaces both lists with the GPUs on its workers.
    ``gpu_count`` drops a card that does not have that many copies on one worker.
    """
    name = str(backend or "").strip().lower()
    if name == "beam":
        name = "beta9"
    if name != "beta9":
        raise InferenceBackendError(
            f"{name} is not served here. This process only prices Beam GPUs."
        )
    from provider_service.providers.beta9.inventory import worker_gpu_rows

    live = worker_gpu_rows()
    if live is not None:
        return _cards_for_count(live, gpu_count)
    if max(1, int(gpu_count or 1)) > MAX_GPU_COUNT:
        return ()
    return BEAM_ONDEMAND_GPUS if warm else BEAM_POD_GPUS


def _cards_for_count(catalog: tuple, gpu_count: int) -> tuple:
    count = max(1, int(gpu_count or 1))
    return tuple(row for row in catalog if len(row) < 4 or int(row[3]) >= count)


def _card_price(row: tuple) -> float:
    if len(row) >= 3:
        return float(row[2])
    for item in BEAM_ONDEMAND_GPUS:
        if item[1] == row[1]:
            return float(item[2])
    raise InferenceBackendError(f"No hourly price for GPU {row[1]}")


def _fit_card(catalog: tuple, needed_mb: int, *, backend: str) -> tuple:
    fitting = [row for row in catalog if needed_mb <= row[0]]
    if not fitting:
        largest = max(catalog, key=lambda row: row[0])
        raise InferenceBackendError(
            f"{backend} GPUs cover up to {largest[0] // 1024} GB each ({largest[1]}). "
            "Split the model across gpu_count instead of requesting more VRAM on one GPU."
        )
    fitting.sort(key=lambda row: (row[0], _card_price(row)))
    return fitting[0]


def gpu_card(backend: str, vram_mb: int, *, warm: bool = False, gpu_count: int = 1) -> GpuCard:
    """Smallest priced Beam card that covers ``vram_mb`` for one GPU.

    Same-VRAM ties take the cheaper list price. Nothing is clamped onto a
    smaller card: the caller splits the model across ``gpu_count``.
    """
    name = str(backend or "").strip().lower()
    needed = int(vram_mb or 0)
    if needed <= 0:
        raise InferenceBackendError("vram_mb must be a positive integer")
    catalog = gpu_catalog(name, warm=warm, gpu_count=gpu_count)
    if not catalog:
        raise InferenceBackendError(f"{name} has no GPU cards.")
    row = _fit_card(catalog, needed, backend=name)
    return GpuCard(name=row[1], vram_mb=row[0], usd_per_hour=_card_price(row))


@dataclass(frozen=True)
class GpuPlan:
    """How many whole cards a memory total needs, and the card each GPU is."""

    gpu_count: int
    vram_mb: int
    card: GpuCard


# Tensor-parallel counts. Eight is not a price option: it is used only when
# four of the largest card still cannot hold the model.
_PLAN_GPU_COUNTS = (1, 2, 4, 8)


def max_gpu_count() -> int:
    """Most GPUs of one type Beam places on a single replica.

    A custom control plane uses the most copies of one GPU on any worker.
    The public gateway uses ``MAX_GPU_COUNT``.
    """
    from provider_service.providers.beta9.inventory import worker_gpu_rows

    live = worker_gpu_rows()
    if live is not None:
        if not live:
            return 0
        return max(int(row[3]) for row in live)
    return int(MAX_GPU_COUNT)


def plan_gpus(total_vram_mb: int, backend: str, *, warm: bool = False) -> GpuPlan:
    """Pick the cheapest 1, 2, or 4 GPU config that fits ``total_vram_mb``.

    Each count takes the smallest card whose memory covers that GPU's share
    of the total. The config with the lowest list price (card rate times
    count) wins. Same price keeps fewer GPUs. Eight GPUs are used only when
    four of the largest card still cannot hold the model.
    """
    name = str(backend or "").strip().lower()
    total = int(total_vram_mb or 0)
    if total <= 0:
        raise InferenceBackendError("vram_mb must be a positive integer")
    limit = max_gpu_count()
    candidates: list[tuple[float, int, int, tuple]] = []
    saw_catalog = False
    four_of_upper_fits = False
    for count in _PLAN_GPU_COUNTS:
        if count > limit:
            continue
        catalog = gpu_catalog(name, warm=warm, gpu_count=count)
        if not catalog:
            continue
        saw_catalog = True
        largest = max(row[0] for row in catalog)
        per_gpu = (total + count - 1) // count
        fits = per_gpu <= largest
        if count == 4 and fits:
            four_of_upper_fits = True
        if count == 8 and four_of_upper_fits:
            break
        if not fits:
            continue
        row = _fit_card(catalog, per_gpu, backend=name)
        candidates.append((_card_price(row) * count, count, per_gpu, row))
    if not saw_catalog:
        raise InferenceBackendError(f"{name} has no GPU cards.")
    if not candidates:
        raise InferenceBackendError(
            f"{name} cannot cover {total // 1024} GB even split across {limit} GPUs."
        )
    _price, count, per_gpu, row = min(candidates, key=lambda item: (item[0], item[1]))
    return GpuPlan(
        gpu_count=count,
        vram_mb=per_gpu,
        card=GpuCard(name=row[1], vram_mb=row[0], usd_per_hour=_card_price(row)),
    )


def beam_api_token() -> str:
    return _first_nonempty(os.getenv("BETA9_TOKEN"), os.getenv("BEAM_TOKEN"))


def beta9_control_plane() -> tuple[str, int, str] | None:
    """Gateway for this install, or None to keep the SDK's public default.

    Set ``BETA9_GATEWAY_HOST`` (``GATEWAY_HOST`` is the same value). Port
    defaults to 1993, or 443 for a ``*.beam.cloud`` host. ``BETA9_API_URL``
    is the control plane's HTTP API; when it is omitted the API host and
    port are ``BETA9_API_HOST`` / ``BETA9_API_PORT``, then the gateway itself.
    """
    host = _first_nonempty(os.getenv("BETA9_GATEWAY_HOST"), os.getenv("GATEWAY_HOST"))
    if host == "":
        return None
    api_url = _first_nonempty(os.getenv("BETA9_API_URL")).rstrip("/")
    port_raw = _first_nonempty(os.getenv("BETA9_GATEWAY_PORT"), os.getenv("GATEWAY_PORT"))
    if port_raw == "":
        port = 443 if host.endswith("beam.cloud") or api_url.startswith("https://") else 1993
    else:
        try:
            port = int(port_raw)
        except ValueError as exc:
            raise InferenceBackendError("BETA9_GATEWAY_PORT must be an integer") from exc
        if port <= 0:
            raise InferenceBackendError("BETA9_GATEWAY_PORT must be a positive integer")
    if api_url == "":
        api_host = _first_nonempty(os.getenv("BETA9_API_HOST"), os.getenv("API_HOST"), host)
        api_port_raw = _first_nonempty(os.getenv("BETA9_API_PORT"), os.getenv("API_PORT"))
        if api_port_raw == "":
            api_port = port
        else:
            try:
                api_port = int(api_port_raw)
            except ValueError as exc:
                raise InferenceBackendError("BETA9_API_PORT must be an integer") from exc
        scheme = "https" if api_port == 443 else "http"
        api_url = f"{scheme}://{api_host}:{api_port}"
    return host, port, api_url


def beam_server_unauthenticated() -> bool:
    raw = _first_nonempty(os.getenv("BEAM_SERVER_UNAUTHENTICATED"), "0")
    return raw == "1"


def beam_checkpoint_enabled() -> bool:
    raw = _first_nonempty(os.getenv("BEAM_CHECKPOINT_ENABLED"), "1")
    return raw == "1"


def beam_ondemand_only() -> bool:
    """When true, every replica is a reserved on-demand machine.

    ``min_instances`` 0 still reserves ``max_instances`` machines. Nothing
    is placed on a serverless Pod.
    """
    raw = _first_nonempty(os.getenv("BEAM_ONDEMAND_ONLY"), "0")
    return raw == "1"


def beam_gpu(vram_mb: int, gpu_count: int = 1) -> str:
    """Map one GPU's VRAM onto a serverless Beam GPU (``RTX4090``, ``H100``, ``H200``, ``B200``, ``B300``).

    ``gpu_count`` is not folded into the name. The Pod requests that many of
    the chosen type on one machine.
    """
    count = int(gpu_count or 1)
    if count <= 0:
        raise InferenceBackendError("gpu_count must be a positive integer")
    override = _first_nonempty(os.getenv("BEAM_GPU"))
    if override != "":
        return override
    return gpu_card("beta9", vram_mb, warm=False, gpu_count=count).name


def beam_ondemand_gpu(vram_mb: int, gpu_count: int = 1) -> str:
    """Map one GPU's VRAM onto a reserved on-demand machine.

    Picks the smallest card that fits. Two cards with the same VRAM use the
    cheaper published rate. ``BEAM_ONDEMAND_GPU`` overrides the choice.
    """
    count = int(gpu_count or 1)
    if count <= 0:
        raise InferenceBackendError("gpu_count must be a positive integer")
    override = _first_nonempty(os.getenv("BEAM_ONDEMAND_GPU"))
    if override != "":
        return override
    return gpu_card("beam", vram_mb, warm=True, gpu_count=count).name


def beam_pod_cpu() -> float:
    raw = _first_nonempty(os.getenv("BEAM_POD_CPU"), "4")
    try:
        return float(raw)
    except ValueError as exc:
        raise InferenceBackendError("BEAM_POD_CPU must be a number") from exc


# Burst pods pay for host RAM by the GiB. Anything smaller than this still
# reserves 16 GiB, which is the published 4090 pod example.
BEAM_MIN_POD_MEMORY_GIB = 16


def beam_pod_ram_gib(vram_mb: int, gpu_count: int = 1, weight_gb: float = 0.0) -> int:
    """Host RAM in GiB: requested VRAM across the pod, and at least 16 GiB.

    A checkpoint sleep offloads the weights into this RAM, so ``weight_gb`` is
    added on top of that floor.
    """
    requested = max(1, (int(vram_mb or 0) * int(gpu_count or 1)) // 1024)
    base = max(BEAM_MIN_POD_MEMORY_GIB, requested)
    extra = float(weight_gb or 0.0)
    if extra <= 0:
        return base
    return int(math.ceil(base + extra))


def beam_pod_memory(vram_mb: int, gpu_count: int = 1, weight_gb: float = 0.0) -> str:
    """Host RAM for a Beam pod. ``BEAM_POD_MEMORY`` overrides the 16 GiB minimum."""
    override = _first_nonempty(os.getenv("BEAM_POD_MEMORY"))
    if override != "":
        return override
    return f"{beam_pod_ram_gib(vram_mb, gpu_count, weight_gb)}Gi"


def beam_registry_secret_names(image: str) -> list[str] | None:
    """Workspace secret names for pulling a private registry image on Beam."""
    if not str(image).startswith("ghcr.io/"):
        return None
    username, password = registry_credentials()
    if username == "" or password == "":
        return None
    return ["GITHUB_USERNAME", "GITHUB_TOKEN"]


def _positive_limit(value: int | str, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise InferenceBackendError(f"{name} must be a positive integer") from exc
    if parsed <= 0:
        raise InferenceBackendError(f"{name} must be a positive integer")
    return parsed


def beam_target_concurrency(
    scale_up_threshold: float | None = None,
    *,
    request_limit: int | None = None,
) -> int:
    """In-flight requests per container before Beam adds another replica.

    A caller-supplied ``request_limit`` wins. Otherwise ``BEAM_TARGET_CONCURRENCY``
    overrides the default of 16.
    """
    del scale_up_threshold
    if request_limit is not None:
        return _positive_limit(request_limit, "request_limit")
    from provider_service.limits import DEFAULT_REQUEST_LIMIT

    raw = _first_nonempty(os.getenv("BEAM_TARGET_CONCURRENCY"))
    if raw == "":
        return DEFAULT_REQUEST_LIMIT
    return _positive_limit(raw, "BEAM_TARGET_CONCURRENCY")


def registry_credentials() -> tuple[str, str]:
    username = _first_nonempty(os.getenv("GHCR_INFERENCE_IMAGE_USERNAME"))
    password = _first_nonempty(os.getenv("GHCR_INFERENCE_IMAGE_READ_TOKEN"))
    return username, password
