"""GPUs installed on a custom beta9 control plane.

The public gateway keeps the published card list. A deployment named with
``BETA9_GATEWAY_HOST`` reports the workers: one row per GPU, its VRAM, and
the most copies of that GPU on any single worker.
"""

from __future__ import annotations

import time
from typing import Any

from provider_service.providers.beta9.gpus import BEAM_ONDEMAND_GPUS, BEAM_POD_GPUS

_CACHE_SECONDS = 15.0
_cached_rows: tuple | None = None
_cached_at = 0.0
_cached_public = False


def worker_gpu_rows() -> tuple | None:
    """Catalog rows, or None when this process still uses the public gateway.

    A custom plane with no GPU workers returns an empty tuple.
    """
    global _cached_rows, _cached_at, _cached_public
    from provider_service.settings import beta9_control_plane

    if beta9_control_plane() is None:
        return None
    now = time.monotonic()
    if _cached_public is False and now - _cached_at < _CACHE_SECONDS and _cached_at > 0:
        return _cached_rows
    rows = _fetch_rows()
    _cached_rows = rows
    _cached_at = now
    _cached_public = False
    return rows


def rows_from_payload(payload: Any) -> tuple:
    items = payload.get("gpus") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return ()
    rows = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("gpu") or "").strip()
        try:
            vram = int(item.get("vram_mb") or 0)
            count = int(item.get("max_count") or 0)
        except (TypeError, ValueError):
            continue
        if name == "" or vram <= 0 or count <= 0:
            continue
        rows.append((vram, name, _published_price(name), count))
    rows.sort(key=lambda row: (row[0], row[2], row[1]))
    return tuple(rows)


def _published_price(name: str) -> float:
    folded = name.casefold()
    for catalog in (BEAM_ONDEMAND_GPUS, BEAM_POD_GPUS):
        for row in catalog:
            if str(row[1]).casefold() == folded:
                return float(row[2])
    return 0.0


def _fetch_rows() -> tuple:
    from beta9.channel import ServiceClient

    from provider_service.providers.beta9.app import _config_context
    from provider_service.settings import InferenceBackendError

    context = _config_context()
    client = ServiceClient(config=context)
    try:
        payload = client.http.json("GET", "/api/v1/machine/{ws}/gpus")
    except Exception as exc:
        raise InferenceBackendError(
            f"Could not read GPUs from the beta9 control plane: {exc}"
        ) from exc
    finally:
        client.close()
    return rows_from_payload(payload)
