"""Canonical dataset tree ``$B/datasets/``: layout, cards, catalog, builds, relocation, dedup, loader gate.

Modules
-------
* ``layout``   tree paths, category directories, the mode of every registry dataset, curated metadata.
* ``gcs``      GCS/local IO with a write guard (``$B/datasets`` and ``$B/v2data`` only, never deletes).
* ``cards``    card.json schema: build, validate, render transforms/negatives/registry links.
* ``catalog``  CATALOG.json + README.md; frozen manifests + cards for in_place / pool / unavailable.
* ``relocate`` server-side copy of the M2 grounding builds into the tree, with verification.
* ``hashes``   per-record hash lines (``$B/datasets/_hashes``) shared by builds and the dedup audit.
* ``dedup``    train<->train overlap analysis and the action table.
* ``build``    rewrite pipeline for small datasets (Stage A adapt -> Stage B shard -> gate).
* ``m5``       FEVER / TriviaQA staging builds (RecordV2 from the topup parquets).
* ``gate``     card-aware blocklist factory used by ``openembed.loader`` (applied_at_build / relocated).
"""
