"""Hash the batches ONE host's production loader builds for steps [0, N) with ``workers=0`` (inline producer:
deterministic decode order), so two code versions of the loader / packer can be compared bit for bit.
Same registry, shares, schedule, geometry table and LoaderConfig as ``trainer.py --data real --real_datasets all``.

    JAX_PLATFORMS=cpu OPENEMBED_GCS_CLIENT=1 python3 src/openembed/tools/loader_hash.py --host_index 0 --steps 10 --out h.txt
Each line: step dataset geometry sha256[:16] rows_valid images; the last line hashes all steps together."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "src", "openembed"), os.path.join(REPO, "configs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def batch_digest(batch: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(batch):
        v = batch[k]
        if k == "meta" or not isinstance(v, np.ndarray):
            continue
        h.update(f"{k}|{v.dtype}|{v.shape}|".encode())
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.add_argument
    a("--registry", default=os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
    a("--tokenizer", default=os.path.join(REPO, "local_qwen35_config", "tokenizer.json"))
    a("--visual_budget", type=int, default=1024)
    a("--doc_budget", type=int, default=1280)
    a("--seed", type=int, default=0)
    a("--host_index", type=int, required=True)
    a("--n_hosts", type=int, default=8)
    a("--steps", type=int, default=10)
    a("--byte_source", default="auto", choices=("auto", "cli", "client"))
    a("--snapshot_every_steps", type=int, default=0, help="0 = LoaderConfig default")
    a("--vision_balance", type=int, default=0)
    a("--pool_mode", default="pool", choices=("pool", "mmap"), help="packer.VISION_POOL.mode (the batches must not change)")
    a("--out", required=True)
    args = ap.parse_args(argv)
    os.environ["OPENEMBED_VISUAL_BUDGET"] = str(args.visual_budget)
    os.environ["OPENEMBED_DOC_BUDGET"] = str(args.doc_budget)
    import train_config_stage1 as C                                          # noqa: E402
    from openembed.geometry import load_geometry_table                                 # noqa: E402
    from openembed.loader import LoaderConfig, OpenEmbedLoader                              # noqa: E402
    from openembed.registry import load_registry                                       # noqa: E402

    from openembed import packer as PK                                                 # noqa: E402
    PK.VISION_POOL.mode = args.pool_mode
    table = load_geometry_table(C.GEOMETRY_TABLE)
    specs, instr = load_registry(args.registry)
    shares = {s.name: float(s.target_share) for s in specs if s.enabled and s.target_share > 0}
    lcfg = LoaderConfig(seed=args.seed, host_index=args.host_index, n_hosts=args.n_hosts,
                        run_id=f"loaderhash_{os.getpid()}", shares=shares, workers=0, max_io_retries=8,
                        threaded_io=True, skip_unreadable_shards=True, byte_source=args.byte_source,
                        vision_balance=bool(args.vision_balance),
                        **({"snapshot_every_steps": args.snapshot_every_steps} if args.snapshot_every_steps > 0 else {}))
    t0 = time.time()
    loader = OpenEmbedLoader(specs, instr, table, lcfg, tokenizer_path=args.tokenizer, log=lambda m: None)
    print(f"loader ready in {time.time() - t0:.0f}s", flush=True)
    allh = hashlib.sha256()
    with open(args.out, "w") as fh:
        for step in range(args.steps):
            t1 = time.time()
            b = loader.next_batch()
            d = batch_digest(b)
            allh.update(d.encode())
            m = b["meta"]
            rv = np.asarray(b["row_valid"], bool); cv = np.asarray(b["c_valid"], bool)
            rows_id = hashlib.sha256(np.sort(np.asarray(b["q_key"], np.int64)[rv], axis=0).tobytes()
                                     + np.sort(np.asarray(b["c_key"], np.int64)[cv], axis=0).tobytes()).hexdigest()[:12]
            vl = m["counts"].get("vision_patches_per_shard") or []
            bal = f"{max(vl) / (sum(vl) / len(vl)):.3f}" if vl and sum(vl) else "-"
            line = (f"{step} {m['dataset_id']} {m['geometry_id']} {d[:16]} rows_valid={m['counts'].get('rows_valid')} "
                    f"rowset={rows_id} vis_max_over_mean={bal} per_shard={vl}")
            print(f"{line} ({time.time() - t1:.1f}s)", flush=True)
            fh.write(line + "\n")
        fh.write(f"ALL {allh.hexdigest()}\n")
    print(f"ALL {allh.hexdigest()}", flush=True)
    loader.close()


if __name__ == "__main__":
    main()
