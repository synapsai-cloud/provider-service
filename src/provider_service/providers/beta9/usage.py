"""Which model is using GPUs on each worker.

A container records a GPU count and a worker id, not a physical device.
The worker record has the GPU total for that host.
"""

from __future__ import annotations

from typing import Any

_INACTIVE = frozenset({
    "STOPPING",
    "STOPPED",
    "TERMINATING",
    "TERMINATED",
    "DELETED",
    "FAILED",
    "ERROR",
})


def _field(item: Any, name: str, default: Any = "") -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def usage_line(gpus: int, worker_id: str, total: int, model_id: str) -> str:
    """Sentence for one model on one worker."""
    held = "gpu" if gpus == 1 else "gpus"
    installed = "gpu" if total == 1 else "gpus"
    verb = "is" if gpus == 1 else "are"
    return (
        f"{gpus} {held} on worker {worker_id} that has {total} {installed} "
        f"{verb} used by model {model_id}"
    )


def usage_report(
    workers: list[Any],
    containers: list[Any],
    deployments: list[Any],
) -> dict[str, Any]:
    """Join workers, live containers, and deployments into per-model GPU rows."""
    from provider_service.providers.beta9.capacity import function_name_for_app
    from provider_service.settings import function_name_from_app

    model_by_stub: dict[str, str] = {}
    for deployment in deployments:
        stub_id = str(_field(deployment, "stub_id") or "").strip()
        name = str(_field(deployment, "name") or "").strip()
        if stub_id == "" or not name.startswith("synapsai-"):
            continue
        model_by_stub[stub_id] = function_name_for_app(name, function_name_from_app)

    by_worker: dict[str, dict[str, Any]] = {}
    for worker in workers:
        worker_id = str(_field(worker, "id") or "").strip()
        total = _int(_field(worker, "total_gpu_count", 0))
        if worker_id == "" or total <= 0:
            continue
        by_worker[worker_id] = {
            "worker_id": worker_id,
            "gpu": str(_field(worker, "gpu") or "").strip(),
            "total_gpus": total,
            "free_gpus": _int(_field(worker, "free_gpu_count", 0)),
            "holders": {},
        }

    for container in containers:
        status = str(_field(container, "status") or "").strip().upper()
        if status in _INACTIVE:
            continue
        gpus = _int(_field(container, "gpu_count", 0))
        worker_id = str(_field(container, "worker_id") or "").strip()
        stub_id = str(_field(container, "stub_id") or "").strip()
        if gpus <= 0 or worker_id == "" or stub_id == "":
            continue
        model_id = model_by_stub.get(stub_id, "")
        if model_id == "":
            continue
        worker = by_worker.get(worker_id)
        if worker is None:
            worker = {
                "worker_id": worker_id,
                "gpu": str(_field(container, "gpu") or "").strip(),
                "total_gpus": gpus,
                "free_gpus": 0,
                "holders": {},
            }
            by_worker[worker_id] = worker
        holders: dict[str, int] = worker["holders"]
        holders[model_id] = holders.get(model_id, 0) + gpus

    rows = []
    lines = []
    for worker_id in sorted(by_worker):
        worker = by_worker[worker_id]
        holders = [
            {"model_id": model_id, "gpus": count}
            for model_id, count in sorted(worker["holders"].items())
        ]
        for holder in holders:
            lines.append(
                usage_line(holder["gpus"], worker_id, worker["total_gpus"], holder["model_id"])
            )
        rows.append(
            {
                "worker_id": worker_id,
                "gpu": worker["gpu"],
                "total_gpus": worker["total_gpus"],
                "free_gpus": worker["free_gpus"],
                "holders": holders,
            }
        )
    return {"lines": lines, "workers": rows}


def fetch_usage_report() -> dict[str, Any]:
    """Read workers, containers, and deployments from the beta9 gateway."""
    from beta9.channel import ServiceClient
    from beta9.clients.gateway import ListWorkersRequest

    from provider_service.providers.beta9.app import _config_context, list_deployments
    from provider_service.settings import InferenceBackendError

    context = _config_context()
    client = ServiceClient(config=context)
    try:
        listed = client.gateway.list_workers(ListWorkersRequest())
        if not getattr(listed, "ok", False):
            raise InferenceBackendError(
                getattr(listed, "err_msg", None) or "Could not list workers"
            )
        containers = client.http.json("GET", "/api/v1/container/{ws}")
    except InferenceBackendError:
        raise
    except Exception as exc:
        raise InferenceBackendError(
            f"Could not read GPU usage from the beta9 control plane: {exc}"
        ) from exc
    finally:
        client.close()
    if not isinstance(containers, list):
        containers = []
    return usage_report(list(listed.workers or []), containers, list_deployments())
