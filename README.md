# Provider service

HTTP control plane for Beam. It is the process that loads `beam-client` and `beta9`. Those packages are AGPL-3.0, and so is this service. See `LICENSE`.

InferX, Modal, Runpod, and Cerebrium run inside `modules`. Only Beam stays here.

Callers send one JSON request:

```json
{"backend": "beam", "op": "deploy_model", "args": {"model_id": "m1"}}
```

`backend` must be `beam`. The service keeps the Beam adapter in this process, including Beam's in-flight route book.

## Run

```bash
pip install -e .
cp .env.example .env
# set PROVIDER_SERVICE_TOKEN and the provider credentials you use
provider-service start
```

`start` runs the service in the background. `provider-service stop` stops it, and `provider-service restart` stops it and starts it again. `provider-service status` prints the pid file, the process listening on the service port, and whether `/health` answers.

The service home is independent of the current directory. It is `PROVIDER_SERVICE_HOME` when that is set, otherwise the checkout that contains this package, otherwise `/opt/synapsai/provider-service` when that directory exists. The pid file is `<home>/.provider-service.pid`, the log is `<home>/.provider-service.log`, and settings come from `<home>/.env`. `start` appends to the log. `stop` kills the recorded pid and any `provider_service` process still listening on the service port.

`provider-service run` and `python -m provider_service` run the service in the foreground.

The listen address is `PROVIDER_SERVICE_HOST` and `PROVIDER_SERVICE_PORT` (default `0.0.0.0:8091`). The infra server runs in Docker and reaches this host process through `host.docker.internal`, so the service cannot bind loopback only. Every `/v1` call must send `Authorization: Bearer <PROVIDER_SERVICE_TOKEN>`. `GET /health` does not.

Callers authenticate with the same `PROVIDER_SERVICE_TOKEN`. Provider credentials stay in this service's `.env`.

## Source

This service is [AGPL-3.0-only](LICENSE). `GET /health` returns a `source` URL so anyone reaching the process over the network can obtain the corresponding source (GNU AGPL section 13).

https://github.com/synapsai-cloud/provider-service

A modified deployment sets `PROVIDER_SERVICE_SOURCE_URL` to the network location of that modified source. `/health` then offers that URL instead.
