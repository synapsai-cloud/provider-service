"""Beam GPU cards.

Serverless Pods: https://www.beam.cloud/pricing and https://www.beam.cloud/serverless-gpu
On-demand machines and GPU-task rates: https://www.beam.cloud/pricing

Pod inventory is RTX 4090, H100, H200, B200, and B300. ``vram_mb`` is the memory
one GPU must provide; ``gpu_count`` is applied separately. Public Beam
workspaces currently allow one GPU per container until multi-GPU is enabled.

Pod rows are the GPU-task rate only ($/sec × 3600). A burst pod also pays
GPU-attached CPU and RAM; those rates are separate. On-demand rows are the
bundled machine from-price in USD/hr, CPU and RAM included. Same-VRAM ties
take the cheaper card.
"""

# $/sec on the GPU tasks table.
_GPU_TASK_USD_PER_SEC = {
    "RTX4090": 0.000192,
    "H100": 0.000972,
    "H200": 0.00111,
    "B200": 0.00159,
    "B300": 0.00243,
}

BEAM_POD_GPUS = (
    (24 * 1024, "RTX4090", _GPU_TASK_USD_PER_SEC["RTX4090"] * 3600),
    (80 * 1024, "H100", _GPU_TASK_USD_PER_SEC["H100"] * 3600),
    (141 * 1024, "H200", _GPU_TASK_USD_PER_SEC["H200"] * 3600),
    (180 * 1024, "B200", _GPU_TASK_USD_PER_SEC["B200"] * 3600),
    (288 * 1024, "B300", _GPU_TASK_USD_PER_SEC["B300"] * 3600),
)

# GPU-attached rates. One physical core is two vCPUs. The published 4090
# example is $0.76 for 2 cores and $0.32 for 16 GiB.
BEAM_BURST_CPU_USD_PER_PHYSICAL_CORE_HOUR = 0.000105 * 3600
BEAM_BURST_RAM_USD_PER_GIB_HOUR = 0.32 / 16

BEAM_ONDEMAND_GPUS = (
    (24 * 1024, "RTX4090", 0.44),
    (32 * 1024, "RTX5090", 0.72),
    (48 * 1024, "A6000", 0.54),
    (48 * 1024, "L40S", 0.76),
    (80 * 1024, "A100-80", 1.36),
    (80 * 1024, "H100", 1.83),
    (96 * 1024, "RTXPro6000", 1.09),
    (141 * 1024, "H200", 2.09),
    (180 * 1024, "B200", 4.11),
)

# Public Beam rejects gpu_count > 1 unless the workspace has multi-GPU enabled.
MAX_GPU_COUNT = 1
