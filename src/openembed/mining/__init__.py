"""Hard-negative mining for OpenEmbed Stage-1 (plan section C "Mining", milestone P0-a).

Modules (standard library + numpy unless stated):

* ``pools``            candidate pools per dataset (answer sets / label vocabularies), query rows read
                       from RecordV2 shards, the deterministic pool merge across hosts and the
                       false-negative filter (top-100 -> drop positive / same-query targets ->
                       keep ``s < min(0.95 s_pos, s_pos - 0.01)`` -> <= 20 text negatives).
* ``sidecar``          the M6 side-car objects under ``$B/v2data/mined/<dataset_id>/`` (``sidecar.jsonl``
                       in the ``openembed.negatives.MinedEntry`` contract, ``stats.json``, ``_COMPLETE.json``)
                       and the loader hook that resolves them.
* ``teacher``          (JAX, TPU) the Qwen3-VL-Embedding-8B teacher session: reuses the HF-exact
                       ``FlaxTeacher`` of ``conversion/teacher8b_gates.py`` (fp32, matmul precision
                       ``high``), data-parallel over the host's chips, static-shape buckets, canary.
* ``encode_host``      (TPU host CLI) per-host embedding job: pool parts -> barrier -> pool slice ->
                       query embeddings, everything persisted to GCS as it exists.
* ``topk``             (CPU CLI) scores, raw top-100, filtered negatives, side-cars, stats, coverage.
* ``audit_pack`` / ``judge``   the G4 audit (500-sample VLM judge with known-answer controls).
* ``measure_with_sidecars``    ``tools/measure_lengths.py`` with mined side-cars joined (geometry refresh).
"""
from __future__ import annotations

MINING_VERSION = "wemm_mining_v1"
TEACHER_ID = "qwen3vl_emb8b_flax_hfexact_fp32_high"
