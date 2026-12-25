"""Beam operations must not block GET /health."""

import asyncio
import time

from fastapi.testclient import TestClient

from provider_service import server


def test_health_answers_while_a_slow_operation_runs(monkeypatch):
    def slow_dispatch(backend, op, args):
        time.sleep(1.0)
        return {"ok": True}

    monkeypatch.setenv("PROVIDER_SERVICE_TOKEN", "token")
    monkeypatch.setattr(server, "dispatch", slow_dispatch)
    client = TestClient(server.app)

    async def _run():
        slow = asyncio.create_task(
            asyncio.to_thread(
                client.post,
                "/v1",
                json={"backend": "beam", "op": "list_instances", "args": {}},
                headers={"Authorization": "Bearer token"},
            )
        )
        await asyncio.sleep(0.1)
        started = time.monotonic()
        health = client.get("/health")
        elapsed = time.monotonic() - started
        response = await slow
        assert health.status_code == 200
        assert elapsed < 0.5
        assert response.status_code == 200

    asyncio.run(_run())
