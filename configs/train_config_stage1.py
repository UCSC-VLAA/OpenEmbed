"""OpenEmbed Stage-1 on Qwen3.5-2B: training-path defaults for the TPU train step (coordinator decisions 1-13).

Imported by ``src/openembed/trainer.py``; every value can be overridden from the launcher script's flags.
Geometries are the loader's generated table ``configs/openembed/geometries_stage1.py`` (batch contract v2; budgets via
OPENEMBED_VISUAL_BUDGET / OPENEMBED_DOC_BUDGET); smoke runs scale them to fewer rows per host (``smoke_data.scale_geometry``).
"""
import math
import os
import sys

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")))

from openembed.model_tpu import TrainModelConfig  # noqa: E402
from openembed.state import OptimConfig  # noqa: E402

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MATMUL_PRECISION = "float32"                       # decision 1 (asserted at startup)
GEOMETRY_TABLE = os.path.join(REPO, "configs", "openembed", "geometries_stage1.py")
REGISTRY = os.path.join(REPO, "configs", "openembed", "stage1_registry.py")

MODEL = TrainModelConfig(
    attention_impl="xla_sdpa",                     # decision 3 ("flash_bf16ctx" above ~24 x 4096 image tokens/chip)
    gdn_chunk_size=32,                             # decision 2
    remat=True, scan_layers=True,                  # decision 4
    lora_rank=64, lora_alpha=64.0,                 # decision 7 (scale 1)
    vision_precision="bf16",                       # 2026-09-15: bf16 tower (UEmbed bf16 setup, WeMM bf16
                                                   # eval); "f32" only as an explicit option for parity checks.
                                                   # G-vis (bf16 vs f32) is informational, G3a is the correctness gate.
    vision_group=4,
)

OPTIM = OptimConfig(peak_lr=3e-5, warmup_frac=0.10, total_steps=1000, weight_decay=0.01, grad_clip=1.0,
                    logit_scale_lr_mult=10.0)      # decisions 9-10

LOSS = dict(tau_src=None, tau_tgt=None, mrl_dims=(64, 128, 256, 512, 1024, 1536, 2048))   # decision 9

VISUAL_BUDGET = 1024                               # default (2026-09-15)
DOC_BUDGET = 1280                                  # document / chart datasets (2026-09-15)

# Real-data smoke datasets (registry names; their geometries come from the registry: t2t / t2i@1024 / it2t_doc@1280).
# mmeb/ChartQA is a registry exception routed to it2t@1024, so the doc/chart 1280 path uses mmeb/DocVQA.
REAL_SMOKE_DATASETS = ("text/hotpotqa", "mmeb/MSCOCO_t2i", "mmeb/DocVQA")
