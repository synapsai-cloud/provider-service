"""beta9 inference provider adapter."""

from __future__ import annotations


def build_inference_backend(name: str | None = None):
    """Construct the beta9 adapter. ``beam`` is the previous name of this adapter."""
    from provider_service.providers.beta9.adapter import Beta9Adapter

    return Beta9Adapter()


def build_inference_backends() -> dict:
    adapter = build_inference_backend()
    return {"beta9": adapter, "beam": adapter}
