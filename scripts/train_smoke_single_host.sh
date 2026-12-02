#!/bin/bash
# OpenEmbed Stage-1 Qwen3.5-2B single-host TPU smoke (a v5p-64 pod worker 1). ALL parameters live in this file:
# run it bare on the TPU host:   bash scripts/train_smoke_single_host.sh
# Stages (STAGES): ladder (production shapes, XLA vs flash) | ladder_mb2 (one micro-batch of a 2-micro-batch split:
#                  R/2 rows at the same bin/bucket shapes) | ladder_gc (full load, GradCache micro-batches) |
#                  budget (1024 vs 1280, same small load) |
#                  smoke_real (OpenEmbedLoader, 3 datasets, ~300 steps, checkpoints) | resume_drill (kill -9 + resume).
# Each run is a fresh process; results -> $OUT/<run>/ (metrics.jsonl, summary, fingerprint, HBM samples), synced to
# GCS after every run. Batches: contract v2 (real packer for synthetic rows, OpenEmbedLoader for real data).
set -u

# ------------------------------------------------------------------------------------------------ parameters
RUN_ID="wemm_smoke_$(date -u +%Y%m%d_%H%M%S)"
STAGES="ladder ladder_mb2 budget resume_drill smoke_real"
W="$HOME/openembed_train"
REPO="$W/repo"
PY="$W/venv/bin/python"
HBM_PY="$W/tpuinfo_venv/bin/python"
WEIGHTS="$W/models/Qwen3.5-2B-Base-flax/params.msgpack"          # init = Qwen3.5-2B-Base (plan)
WEIGHTS_SHA256="959ee13e06cb937a5b6147b6d717dc42d230ed047cad712ca8a3abd185282180"
HF_CONFIG="$W/models/Qwen3.5-2B-Base/config.json"
TOKENIZER="$REPO/local_qwen35_config/tokenizer.json"
OUT="$W/results/$RUN_ID"
# The training data (README, "Data"): OPENEMBED_ROOT is the logical root that every file of the released training
# metadata names (keep the default); OPENEMBED_DATA is the gs:// folder you installed the data into. Reads under the
# logical root go to OPENEMBED_DATA (src/openembed/gcs_map.py); outputs go to OPENEMBED_DATA/v2data unless GCSROOT
# says otherwise.
OPENEMBED_ROOT=${OPENEMBED_ROOT:-gs://openembed-release/v1}
: "${OPENEMBED_DATA:?set OPENEMBED_DATA to the gs:// folder you installed the training data into, see README}"
if [ "${OPENEMBED_DATA%/}" != "${OPENEMBED_ROOT%/}" ] && [ -z "${OPENEMBED_GCS_MAP:-}" ]; then
  OPENEMBED_GCS_MAP="${OPENEMBED_ROOT%/}/=${OPENEMBED_DATA%/}/"
fi
export OPENEMBED_ROOT OPENEMBED_DATA OPENEMBED_GCS_MAP
GCS="${OPENEMBED_DATA%/}/v2data/_train_smoke/$RUN_ID"
CKPT_GCS="${OPENEMBED_DATA%/}/v2data/checkpoints/$RUN_ID"

ATTENTION_IMPL="xla_sdpa"            # decision 3 (the ladder also measures flash_bf16ctx)
GDN_CHUNK=32                         # decision 2
LORA_RANK=64                         # decision 7
LORA_ALPHA=64
VISION_PRECISION="bf16"              # 2026-09-15 (bf16 tower; "f32" = parity-check option only)
PEAK_LR=3e-5                         # decision 10
WARMUP_FRAC=0.10
WEIGHT_DECAY=0.01
GRAD_CLIP=1.0
LOGIT_SCALE_LR_MULT=10
MRL_DIMS="64,128,256,512,1024,1536,2048"
VISUAL_BUDGET=1024                   # default visual budget
DOC_BUDGET=1280                      # document / chart datasets
SEED=0

LADDER_GEOMETRIES="it2t t2i it2t_doc t2t"   # production shapes (R = 512 rows/host)
LADDER_ATTENTION="xla_sdpa flash_bf16ctx"
LADDER_STEPS=4
LADDER_MB2_GEOMETRIES="it2t_doc t2t"   # geometries whose full per-chip load needs 2 micro-batches in the table
LADDER_MB2_ROWS=256                  # = R/2: the load of one micro-batch
LADDER_GC="it2t_doc:2 t2i_doc:2 t2t:2 it2i_large:4"   # ladder_gc: full table load with GradCache micro-batches
BUDGET_ROWS=64                       # same small it2t load, every image at the cap, 1024 vs 1280
BUDGET_STEPS=6
REAL_DATASETS="text/hotpotqa,mmeb/MSCOCO_t2i,mmeb/DocVQA"   # t2t / t2i@1024 / it2t_doc@1280 (the registry routes
                                                            # mmeb/ChartQA to it2t@1024 since 2026-09-15)
REAL_ROWS=128
REAL_STEPS=300
REAL_CKPT_EVERY=50
LOADER_WORKERS=96
RESUME_ROWS=64
RESUME_STEPS=60
RESUME_CKPT_EVERY=20
RESUME_KILL_AT=50                    # kill -9 once this step is logged; resume from the last checkpoint (40)

# ------------------------------------------------------------------------------------------------ guard + env
guard() {
  local hold users load
  hold=$(sudo lsof -w /dev/vfio/0 2>/dev/null | tail -n +2 | wc -l)
  users=$(who | wc -l)
  load=$(cut -d' ' -f1 /proc/loadavg)
  echo "guard $(date -u +%FT%TZ): vfio_holders=$hold users=$users load1=$load"
  if [ "$hold" != "0" ] || [ "$users" != "0" ]; then
    echo "GUARD_STOP: chips held or someone logged in"; sudo lsof -w /dev/vfio/0 | head; who; return 3
  fi
}
export TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_VISIBLE_DEVICES=0,1,2,3
export TMPDIR="$W/tmp" CLOUDSDK_CORE_DISABLE_FILE_LOGGING=1 PYTHONUNBUFFERED=1
mkdir -p "$OUT" "$W/tmp"
cd "$REPO"

common_args() {  # $1 = run dir
  echo --out_dir "$1" --weights "$WEIGHTS" --weights_sha256 "$WEIGHTS_SHA256" --hf_config "$HF_CONFIG" \
    --tokenizer "$TOKENIZER" --gdn_chunk_size "$GDN_CHUNK" --lora_rank "$LORA_RANK" --lora_alpha "$LORA_ALPHA" \
    --vision_precision "$VISION_PRECISION" --peak_lr "$PEAK_LR" --warmup_frac "$WARMUP_FRAC" \
    --weight_decay "$WEIGHT_DECAY" --grad_clip "$GRAD_CLIP" --logit_scale_lr_mult "$LOGIT_SCALE_LR_MULT" \
    --mrl_dims "$MRL_DIMS" --seed "$SEED" --visual_budget "$VISUAL_BUDGET" --doc_budget "$DOC_BUDGET" \
    --hbm_python "$HBM_PY"
}
sync_out() { gcloud storage rsync -r "$OUT" "$GCS" >/dev/null 2>&1; }

run() {  # run-name extra args...
  local name=$1; shift
  local d="$OUT/$name"
  mkdir -p "$d"
  guard || exit 3
  echo "=== $name $(date -u +%FT%TZ)"
  $PY src/openembed/trainer.py --run_id "$name" $(common_args "$d") "$@" > "$d/log.txt" 2>&1
  local rc=$?
  echo "=== $name rc=$rc"; grep -E "step [0-9]+ |DONE|Error|error:|OOM|RESOURCE_EXHAUSTED" "$d/log.txt" | tail -4 | cut -c1-240
  sync_out
  return 0
}

for STAGE in $STAGES; do
  case "$STAGE" in
    ladder)
      for GID in $LADDER_GEOMETRIES; do
        for ATT in $LADDER_ATTENTION; do
          run "ladder_${GID}_${ATT}" --data synthetic --kinds "$GID" --rows 0 --attention_impl "$ATT" \
              --steps "$LADDER_STEPS" --total_steps 100 --regress_at 0
        done
      done ;;
    ladder_gc)
      for ITEM in $LADDER_GC; do
        GID=${ITEM%%:*}; NMB=${ITEM##*:}
        for ATT in $LADDER_ATTENTION; do
          run "ladder_gc_${GID}_mb${NMB}_${ATT}" --data synthetic --kinds "$GID" --rows 0 --attention_impl "$ATT" \
              --micro_batches "$NMB" --steps "$LADDER_STEPS" --total_steps 100 --regress_at 0
        done
      done ;;
    ladder_mb2)
      for GID in $LADDER_MB2_GEOMETRIES; do
        for ATT in $LADDER_ATTENTION; do
          run "ladder_mb2_${GID}_${ATT}" --data synthetic --kinds "$GID" --rows "$LADDER_MB2_ROWS" --attention_impl "$ATT" \
              --steps "$LADDER_STEPS" --total_steps 100 --regress_at 0
        done
      done ;;
    budget)
      run "budget_1024" --data synthetic --kinds it2t --rows "$BUDGET_ROWS" --image_tokens_at_cap --visual_budget 1024 \
          --attention_impl "$ATTENTION_IMPL" --steps "$BUDGET_STEPS" --total_steps 100 --regress_at 0
      run "budget_1280" --data synthetic --kinds it2t --rows "$BUDGET_ROWS" --image_tokens_at_cap --visual_budget 1280 \
          --attention_impl "$ATTENTION_IMPL" --steps "$BUDGET_STEPS" --total_steps 100 --regress_at 0 ;;
    smoke_real)
      run "smoke_real" --data real --real_datasets "$REAL_DATASETS" --rows "$REAL_ROWS" --steps "$REAL_STEPS" \
          --attention_impl "$ATTENTION_IMPL" --total_steps "$REAL_STEPS" --ckpt_dir "$CKPT_GCS/smoke_real" \
          --ckpt_every "$REAL_CKPT_EVERY" --regress_at 10 --loader_workers "$LOADER_WORKERS" ;;
    resume_drill)
      A="$OUT/resume_A"; B="$OUT/resume_B"
      run "resume_A" --data synthetic --kinds t2t --rows "$RESUME_ROWS" --steps "$RESUME_STEPS" \
          --attention_impl "$ATTENTION_IMPL" --total_steps "$RESUME_STEPS" --ckpt_dir "$CKPT_GCS/resume_A" \
          --ckpt_every "$RESUME_CKPT_EVERY" --regress_at 10
      mkdir -p "$B"; guard || exit 3
      echo "=== resume_B (kill -9 at step $RESUME_KILL_AT) $(date -u +%FT%TZ)"
      $PY src/openembed/trainer.py --run_id resume_B $(common_args "$B") --data synthetic --kinds t2t \
          --rows "$RESUME_ROWS" --steps "$RESUME_STEPS" --attention_impl "$ATTENTION_IMPL" --total_steps "$RESUME_STEPS" \
          --ckpt_dir "$CKPT_GCS/resume_B" --ckpt_every "$RESUME_CKPT_EVERY" --regress_at 0 > "$B/log_first.txt" 2>&1 &
      PID=$!
      until grep -q "\"step\": $RESUME_KILL_AT," "$B/metrics.jsonl" 2>/dev/null || ! kill -0 $PID 2>/dev/null; do sleep 2; done
      kill -9 $PID; wait $PID 2>/dev/null
      echo "killed pid $PID after step $RESUME_KILL_AT was logged"
      sleep 30
      guard || exit 3
      $PY src/openembed/trainer.py --run_id resume_B_resumed $(common_args "$B") --data synthetic --kinds t2t \
          --rows "$RESUME_ROWS" --steps "$RESUME_STEPS" --attention_impl "$ATTENTION_IMPL" --total_steps "$RESUME_STEPS" \
          --ckpt_dir "$CKPT_GCS/resume_B" --ckpt_every "$RESUME_CKPT_EVERY" --regress_at 0 --resume > "$B/log_resumed.txt" 2>&1
      $PY - "$A/metrics.jsonl" "$B/metrics.jsonl" > "$OUT/resume_drill.json" <<'PYEOF'
import json, sys
a = {}
for l in open(sys.argv[1]):
    r = json.loads(l); a[r["step"]] = r
runs = {}
for l in open(sys.argv[2]):
    r = json.loads(l); runs.setdefault(r["run_id"], {})[r["step"]] = r
res = runs.get("resume_B_resumed", {})
rows = []
for s in sorted(res):
    if s in a:
        rows.append({"step": s, "loss_A": a[s]["loss"], "loss_B": res[s]["loss"], "abs_diff": abs(a[s]["loss"] - res[s]["loss"]),
                     "grad_norm_A": a[s]["grad_norm"], "grad_norm_B": res[s]["grad_norm"],
                     "logit_scale_A": a[s]["logit_scale"], "logit_scale_B": res[s]["logit_scale"]})
killed = sorted(runs.get("resume_B", {}))
out = {"resumed_from_step": min(res) if res else None, "killed_run_last_logged_step": killed[-1] if killed else None,
       "n_compared": len(rows), "max_abs_loss_diff": max((r["abs_diff"] for r in rows), default=None),
       "bitwise_identical": bool(rows) and all(r["abs_diff"] == 0.0 and r["grad_norm_A"] == r["grad_norm_B"] for r in rows),
       "rows": rows}
print(json.dumps(out, indent=1))
PYEOF
      head -8 "$OUT/resume_drill.json"
      sync_out ;;
    *) echo "unknown stage $STAGE" ;;
  esac
done
echo "vfio holders after smoke: $(sudo lsof -w /dev/vfio/0 2>/dev/null | tail -n +2 | wc -l)"
sync_out
echo "SMOKE_DONE $RUN_ID -> $GCS"
