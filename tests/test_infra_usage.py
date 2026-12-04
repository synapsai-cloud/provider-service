"""GPU usage sentences and the single-deployment rule."""

from provider_service.providers.beta9.app import deploy_inference_pod
from provider_service.providers.beta9.usage import usage_report
from provider_service.settings import synapsai_app_name


def test_usage_report_names_the_model_on_the_worker():
    report = usage_report(
        workers=[
            {"id": "worker-a", "gpu": "H100", "total_gpu_count": 8, "free_gpu_count": 4},
            {"id": "worker-b", "gpu": "RTX4090", "total_gpu_count": 2, "free_gpu_count": 2},
        ],
        containers=[
            {
                "worker_id": "worker-a",
                "stub_id": "stub-warm",
                "gpu_count": 2,
                "status": "RUNNING",
                "gpu": "H100",
            },
            {
                "worker_id": "worker-a",
                "stub_id": "stub-burst",
                "gpu_count": 2,
                "status": "PENDING",
                "gpu": "H100",
            },
            {
                "worker_id": "worker-a",
                "stub_id": "stub-burst",
                "gpu_count": 8,
                "status": "STOPPING",
                "gpu": "H100",
            },
        ],
        deployments=[
            {"stub_id": "stub-warm", "name": "synapsai-qwen-warm"},
            {"stub_id": "stub-burst", "name": "synapsai-other"},
        ],
    )
    assert report["lines"] == [
        "2 gpus on worker worker-a that has 8 gpus are used by model other",
        "2 gpus on worker worker-a that has 8 gpus are used by model qwen",
    ]
    assert report["workers"][0]["free_gpus"] == 4
    assert report["workers"][1]["holders"] == []
    assert report["workers"][1]["worker_id"] == "worker-b"


def test_one_gpu_uses_the_singular():
    report = usage_report(
        workers=[{"id": "worker-z", "gpu": "T4", "total_gpu_count": 1, "free_gpu_count": 0}],
        containers=[{"worker_id": "worker-z", "stub_id": "stub", "gpu_count": 1, "status": "RUNNING"}],
        deployments=[{"stub_id": "stub", "name": "synapsai-abc"}],
    )
    assert report["lines"] == [
        "1 gpu on worker worker-z that has 1 gpu is used by model abc",
    ]


def test_scaling_range_deploys_one_pod(monkeypatch):
    monkeypatch.setenv("BEAM_ONDEMAND_ONLY", "0")
    deploys = []
    deleted = []

    def _deploy(**kwargs):
        deploys.append(kwargs)
        return "dep-1", "https://pod.example"

    monkeypatch.setattr(
        "provider_service.providers.beta9.app._deploy_named_pod",
        _deploy,
    )
    monkeypatch.setattr(
        "provider_service.providers.beta9.app._delete_named_deployment",
        lambda name: deleted.append(name),
    )
    monkeypatch.setattr(
        "provider_service.providers.beta9.capacity.release_ondemand_pool",
        lambda model_id: None,
    )
    monkeypatch.setattr(
        "provider_service.providers.beta9.capacity.ensure_ondemand_pool",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("reserved a pool")),
    )

    result = deploy_inference_pod(
        model_id="qwen",
        command=["serve"],
        image="example/image:latest",
        gpu_count=1,
        vram_mb=24 * 1024,
        min_instances=1,
        max_instances=2,
    )

    assert len(deploys) == 1
    assert deploys[0]["name"] == synapsai_app_name("qwen")
    assert deploys[0]["min_instances"] == 1
    assert deploys[0]["max_instances"] == 2
    assert deploys[0].get("pool") in (None, "")
    assert result["url"] == "https://pod.example"
    assert result["persistent_url"] == ""
    assert result["pool"] == ""
    assert any(name.endswith("-warm") for name in deleted)
