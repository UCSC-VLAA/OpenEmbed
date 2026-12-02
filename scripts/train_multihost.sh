#!/bin/bash
# OpenEmbed Stage-1 Qwen3.5-2B MULTI-HOST TPU run. ALL parameters live in this file. It runs ON a worker; start the
# same RUN_ID on every worker of the pod at once (see LAUNCH below). Nothing here is single-host: the isolation
# env (TPU_PROCESS_BOUNDS / TPU_CHIPS_PER_PROCESS_BOUNDS / TPU_VISIBLE_DEVICES) must NOT be set, or each host
# would form its own 4-chip job instead of joining the pod.
#
#   bash scripts/train_multihost.sh <RUN_ID>          # RUN_ID must be IDENTICAL on every worker
#
# LAUNCH (from the Mac, all workers at once -- `--worker=all` returns when every host's ssh returns, so the job
# is started detached on each of them):
#   R=wemm_mh_$(date -u +%Y%m%d_%H%M%S)
#   gcloud compute tpus tpu-vm ssh a v5p-64 pod --zone=us-central1-a --worker=all \
#     --command="cd ~/OpenEmbed && setsid nohup bash scripts/train_multihost.sh $R > ~/train/$R.log 2>&1 < /dev/null & disown"
#
# Stages (STAGES): agree (cross-host schedule agreement, no chips beyond the step itself) |
#                  smoke_real (real data, all 8 hosts, checkpoints to GCS) | resume_drill (kill -9 + resume).
set -u
RUN_ID=${1:?usage: train_multihost.sh RUN_ID   (the SAME id on every worker)}
STAGES="${STAGES:-agree smoke_real resume_drill}"   # + "prod": production geometry, all 7 shapes   # the default lives here; export STAGES=... to re-run one

W="$HOME/train"
REPO="${OPENEMBED_REPO:-$HOME/OpenEmbed}"
PY="$HOME/venv_train/bin/python"                 # jax 0.5.3 / flax 0.10.6 / optax 0.2.6 / orbax 0.11.14
# REQUIRED in that venv: google-cloud-storage (OPENEMBED_GCS_CLIENT=1 below). Without it the loader falls back
# to the gcloud CLI: the full registry then takes ~40 min per host to construct instead of 7.6 min, and a
# laptop run of the same thing died on a transient network error before finishing (measured 2026-09-19).
HBM_PY="$HOME/tpuinfo_venv/bin/python"         # optional; absent -> the driver just records no HBM
# 2026-10-18: overridable for a larger base (9B / 27B FSDP checks); unset = the 2B base every run so far used.
# WEIGHTS_SHA256= (set and empty) skips the checksum.
WEIGHTS=${WEIGHTS:-"$HOME/models/Qwen3.5-2B-Base-flax/params.msgpack"}
WEIGHTS_SHA256=${WEIGHTS_SHA256-"959ee13e06cb937a5b6147b6d717dc42d230ed047cad712ca8a3abd185282180"}
HF_CONFIG=${HF_CONFIG:-"$HOME/models/Qwen3.5-2B-Base/config.json"}
TOKENIZER="$REPO/local_qwen35_config/tokenizer.json"
# 2026-10-10: GCSROOT = where THIS run writes (checkpoints, per-host results, barriers) and keeps its program / XLA caches.
# A run in another region (the us-east5 pods: their service account cannot read the us-central1 bucket) sets
#   GCSROOT=gs://your-bucket-2/openembed/v2data
#   OPENEMBED_GCS_MAP=gs://openembed-release/v1/=gs://your-bucket-2/openembed/
# and TRAIN_REGISTRY_DISABLE=enrich/,gen/ (the web group is not in the copy): every input URI stays the us-central1 one
# (registry, tree manifests, blocklists, teacher store, TRAIN_INIT_FROM) and is read from the copy (src/openembed/gcs_map.py).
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
GCSROOT=${GCSROOT:-${OPENEMBED_DATA%/}/v2data}
# Datasets your data install left out (tools/openembed_data/install_training.py prints OPENEMBED_SKIP: name prefixes,
# or =<name> for one dataset): added to TRAIN_REGISTRY_DISABLE and dropped from TEACHER_DATASETS, on top of whatever
# a recipe (recipes/) sets.
if [ -n "${OPENEMBED_SKIP:-}" ]; then
  TRAIN_REGISTRY_DISABLE="${TRAIN_REGISTRY_DISABLE:+$TRAIN_REGISTRY_DISABLE,}$OPENEMBED_SKIP"
  if [ -n "${TEACHER_DATASETS:-}" ]; then
    _keep=""
    for _t in ${TEACHER_DATASETS//,/ }; do
      _drop=0
      for _s in ${OPENEMBED_SKIP//,/ }; do
        case "$_s" in
          =*) [ "$_t" = "${_s#=}" ] && _drop=1 ;;
          *) case "$_t" in "$_s"*) _drop=1 ;; esac ;;
        esac
      done
      [ "$_drop" = 0 ] && _keep="${_keep:+$_keep,}$_t"
    done
    TEACHER_DATASETS=$_keep
  fi
  echo "OPENEMBED_SKIP: TRAIN_REGISTRY_DISABLE=$TRAIN_REGISTRY_DISABLE${TEACHER_DATASETS:+; TEACHER_DATASETS=$TEACHER_DATASETS}"
fi
# A recipe that names data it cannot do without (OPENEMBED_NEEDS, name prefixes: the 9B stage-1 recipe needs the
# web pool, enrich/ and gen/) stops when OPENEMBED_SKIP leaves any of it out, since the other datasets would take
# its share and the run would no longer be the recipe. OPENEMBED_ALLOW_MISSING=1 trains that variant on purpose.
if [ -n "${OPENEMBED_NEEDS:-}" ] && [ -n "${OPENEMBED_SKIP:-}" ]; then
  _missing=""
  for _s in ${OPENEMBED_SKIP//,/ }; do
    _t=${_s#=}
    for _n in ${OPENEMBED_NEEDS//,/ }; do
      case "$_t" in "$_n"*) _missing="${_missing:+$_missing,}$_t"; break ;; esac
      case "$_n" in "$_t"*) _missing="${_missing:+$_missing,}$_t"; break ;; esac
    done
  done
  if [ -n "$_missing" ] && [ "${OPENEMBED_ALLOW_MISSING:-0}" != 1 ]; then
    echo "This recipe trains on $_missing (OPENEMBED_NEEDS), which your data install leaves out (OPENEMBED_SKIP)." >&2
    echo "Without it the other datasets take its share, and the run is no longer the recipe. Install it, or set" >&2
    echo "OPENEMBED_ALLOW_MISSING=1 to train that variant on purpose (recipes/README.md)." >&2
    exit 2
  fi
  [ -z "$_missing" ] || echo "OPENEMBED_ALLOW_MISSING=1: training without $_missing, a variant of the recipe (recipes/README.md)"
fi
# Per-host GCS prefix: every worker rsyncs its own out_dir, so they must NOT share one path (the checkpoint
# directory is the opposite case -- orbax writes ONE distributed checkpoint collectively, so CKPT_GCS is shared).
. "$REPO/scripts/host_index.sh"           # HOSTIDX, N_HOSTS (+ SLICE_ID, N_SLICES, HOSTS_PER_SLICE): one slice or several
OUT="$W/results/$RUN_ID"
GCS="$GCSROOT/_train_mh/$RUN_ID/h$HOSTIDX"
CKPT_GCS="$GCSROOT/checkpoints/$RUN_ID"        # orbax writes from every process; must be gs:// for a pod

REMAT_POLICY=${REMAT_POLICY:-nothing_saveable}   # nothing_saveable | dots_saveable | dots_with_no_batch_dims_saveable
# Per-geometry override of REMAT_POLICY (2026-09-25, the default). Single-pass geometries spent ~23% of
# their device time recomputing layer forwards (trace7); hbm_probe (probe_remat1) says only these four fit a saving
# policy under ~55 GiB/program. A/B on the production mixture: those steps -4.7..-7.2% device time = -1.0% of wall,
# HBM peak unchanged (62.6 GiB). Same math (remat only trades memory for recompute). IS in the training fingerprint:
# a run must resume with the value it started with. Explicitly empty ('') = every geometry uses REMAT_POLICY.
REMAT_POLICY_BY_GEOMETRY=${REMAT_POLICY_BY_GEOMETRY-it2t_s__b36:save_mlp,t2i_s:save_proj,it2t_s__b28:save_proj,t2t_s:save_mlp}
# 2026-10-18 (a switch, off by default): REMAT_BARRIER=1 puts an optimization barrier on each layer's
# recompute in a superblock (--remat_barrier 1, prevent_cse=True). 2B synthetic A/B: runtime HBM
# peak 57.2 -> 41.1 GiB, steps -0.6% to -2.1%, loss within bf16 noise. Other programs and a new fingerprint when on.
# 0 (default) = the argv every run so far had. Stage barrier_ab measures it on the production mixture.
REMAT_BARRIER=${REMAT_BARRIER:-0}
# 2026-09-25: vflash2 = models/vision_flash2.py, the frozen tower's attention with two 64-wide heads packed per
# 128 lanes, [B, H/2, N, 128] from the qkv projection to the out-proj (no layout transposes; trace9p). 150-step full mixture
# vs the dense einsum: device -3.82% [-5.39, -2.16], HBM unchanged, loss on track; same-batch
# numerics (v2ab_num): embeddings 2-3% / grads 3-5% (kernel = float32 softmax, dense = bf16 softmax). Changes the model
# fingerprint. 'dense' = the previous default.
VISION_ATTENTION=${VISION_ATTENTION-vflash2}
# 2026-10-13: options of the vflash2 kernels (models/vision_flash2_lean.py), ':'-separated, e.g. bq512.
# bq512 keeps every bit (CPU interpret mode; mxusum removed 2026-10-17, fusedbwd 2026-10-18, lean 2026-10-20). Empty (default) = the kernels as
# they were, the same programs. Timed on one v6e host only; a set changes the
# model fingerprint, so a run resumes only with the set it started with.
VISION_FLASH_OPTS=${VISION_FLASH_OPTS-}
PRECOMPILE=${PRECOMPILE:-0}                    # KEEP 0. 1 = compile programs in background threads and run the executables. Measured
                                               # 2026-09-25 (warm cache): ANY background compilation while steps run slows the
                                               # steps 3x (pcw1: 30 steps 1187 s vs lazy 917 s; v1 with 4 threads: +0.5 s per short step);
                                               # a warm first call is trace 7-18 s + lower 6-12 s + cache load 5-9 s + first exec ~8 s.
PRECOMPILE_THREADS=${PRECOMPILE_THREADS:-1}
PROGRAM_CACHE=${PROGRAM_CACHE-$GCSROOT/programs}   # exported train programs (jax.export, openembed/program_store.py) shared by all launches:
                                               # a warm first call skips trace+lower. DEFAULT since 2026-09-26: 8-host
                                               # 60-step cold/warm runs: first calls 99.6 -> 25.7 s each (jit + warm
                                               # XLA cache was ~49 s), ~9 min per launch/resume; outputs bit-identical. Set empty to disable.
DEVICE_PREFETCH=${DEVICE_PREFETCH:-1}          # 1 = transfer batch N+1 to the devices while step N runs. DEFAULT since 2026-09-26
                                               # -- the async H2D transfer used to sit between steps as a 2-4 s gap on
                                               # every image step; 150-step A/B: wall -8.7% [-12.8,-5.1],
                                               # numerics unchanged, HBM peak 63.3->63.7 GiB (one extra batch in flight; dpf_onfix).
DISPATCH_AHEAD=${DISPATCH_AHEAD-}              # 1 = dispatch step N+1 before reading step N's metrics (trainer --dispatch_ahead,
                                               # 2026-10-13): the host's work between two steps (record, log line, next batch, dispatch)
                                               # runs while the chips compute. Same programs on the same inputs in the same order:
                                               # bit-identical on CPU (tests/test_dispatch_ahead.py); still two batches per chip
                                               # with DEVICE_PREFETCH=1 (by construction; check hbm_peak_gib). NOT measured on a pod yet:
                                               # est. 1-2% of wall (true wall minus device was 0.19-0.31 s/step). A/B: run_arm.sh.
                                               # Empty (default) = the flag is not passed: the trainer's argv is what it was.
# 2026-09-24: the three efficiency changes below are the DEFAULT. Device time per step from traces
# (old = flash_bf16ctx + chunked GDN C=32, no stash): it2i_large__b400 42.73 -> 29.69 s (-30.5%), t2i_doc__b176
# 21.57 -> 14.19 (-34.2%), t2t__b256 13.91 -> 6.71 (-51.8%); it2t_s__b36 (single pass) 3.21 -> 2.45 (-23.7%).
# Gradients within the noise floor of equivalent rewrites (splash ~1%, stash 0.64%, pallas <= 5.5% where XLA's own
# chunk 32 -> 128 moves them 5.3%). Memory: every geometry <= 70% of HBM (probes stash1-3). The old program is
# ATTENTION_IMPL=flash_bf16ctx GDN_IMPL=chunked GDN_CHUNK=32 GRADCACHE_STASH=0 GRADCACHE_STASH_BY_GEOMETRY=
# (the kern_ab stage runs exactly that as its "old" arm). A new config changes the model fingerprint: a checkpoint
# of the old program does NOT resume under it.
ATTENTION_IMPL=${ATTENTION_IMPL:-splash_bf16ctx}  # Splash kernel (6x on the attention op); flash_bf16ctx = old default
MICRO_BATCHES_BY_GEOMETRY=${MICRO_BATCHES_BY_GEOMETRY:-"it2t:2,it2t_doc:2,t2t:2,t2i_doc:4,t2i_neg_doc:4,it2i:2,it2i_large:6,t2i_hn:2,it2i_large__b128:2,it2i_large__b304:4,it2i_large__b400:5,it2i_large__b420:5,it2i_large__b480:6,t2i_doc__b112:2,t2i_doc__b176:4,t2t__b256:2,it2i__b120:2,it2i__b168:3,it2t__b80:2,it2t__b128:4"}
# 2026-09-23 bin tiers (<family>__b<n_bins>, configs/openembed/geometries_stage1.py BIN_TIERS): each tier's count keeps
# its per-chip micro-batch within its family's measured one (it2i_large 23 bins/chip, t2i_doc 14, t2t 44, it2i 18,
# it2t 14, it2i_s 17 single-pass) and divides its bins per chip; tests/test_bin_tiers.py reads THIS line.
# it2t__b128 (2026-09-29, mmeb/VizWiz): 32 bins/chip in 4 micro-batches of 8 (2 would be 16 > it2t's 14).
# A tier missing here runs single-pass -- it2i_s__b80 (grd/refexp_crop) does: 20 bins/chip exceeds its family's 17,
# so it was measured first (STAGES=micro_ab: 8.41 vs 10.31 s/step, HBM 53.4 vs 35.1 GiB;
# geometries_stage1.HBM_SIGNED_OFF). The family n_bins moved to the micro multiple they were padded to anyway
# (it2i_large 532 -> 552, t2i_doc 212 -> 224, t2t 348 -> 352, it2t 108 -> 112): same compute, usable capacity.
# 2026-09-21: lowering these was PROBED AND REJECTED. With the length tiers the peak had dropped to 67.4 of
# 95.74 GiB, so there was headroom; at production shapes on a v5p-64 pod, 14-22 steps per geometry:
#   it2i_large 6 -> 5   62.5 s vs 64.7 s   (3% faster)        6 -> 4 = COMPILE OOM, 98.07 of 95.74 GiB
#   t2i_doc    4 -> 2   34.7 s vs 33.3 s   (SLOWER)
# and both push the peak to 88.93 GiB, leaving 6.8 GiB -- the same thin margin that produced the September
# "Core halted" failures. 3% (or less) is not worth 21 GiB of safety. GradCache's total FLOPs barely depend on
# the micro-batch count; only the memory does, so there was never much speed to win here. Keep the measured
# September settings. The real cost in these two geometries is REAL image tokens (fill 63-72%), not padding.
# 2026-09-15 ladder + t2i_hn (2026-09-19 measured) + **it2i:2**: it2i was MISSING from the 2026-09-15 ladder
# although it carries 12 datasets / 9.5M rows (the edit corpora, 14% of the mixture). At 1 micro-batch its
# production shape needs 108.35 GiB of a 95.74 GiB chip (compile OOM, measured 2026-09-19 on edit/anyedit).
# **it2t:2** (2026-09-19): with every geometry at its measured setting the process peak was
# 93.93 of 95.74 GiB -- 1.81 GiB is too thin for a multi-day run. it2t carries 1.08B rows, so halving its
# activation memory buys the margin; GradCache is loss-exact (test_gradcache_exact_in_float64), so the
# global batch stays 4096 and only those steps get ~20% slower.
# **t2t:2 restored** -- it was dropped by accident while reverting an unrelated entry. At 1 micro-batch the
# 2026-09-15 ladder puts t2t at 94.31 GiB of 95.74 (1.4 GiB margin) and in a MULTI-HOST run it halts the group
# leader outright ("Core halted unexpectedly ... on-device check-failure"), not with a clean OOM.
# **t2i_doc:2 -> 4**: with everything else at its setting t2i_doc drove the process peak to 90.61 GiB. Crossing
# the limit in a pod does not raise RESOURCE_EXHAUSTED, it halts a core, so the peak is kept well clear.
GDN_CHUNK=${GDN_CHUNK:-128}                    # 128 for pallas (32 was the chunked optimum: trsm cliff above 32)
GDN_IMPL=${GDN_IMPL:-pallas_bf16}              # pallas_bf16 | pallas_hi3 | pallas | chunked. DEFAULT pallas_bf16 since 2026-09-26:
                                               # one bf16 pass per kernel matmul (f32 accumulate) vs hi3's three. Same-batch
                                               # bench on 4 geometries: step -2.4..-3.6%, LoRA-grad rel L2 0.9-2.7% / embeddings 1.2-1.4%
                                               # vs hi3 = the size of hi3's own deviation from exact f32; 150-step A/B runs
                                               # on a v5p-64: device -1.6%, clean wall -1.3% (true wall -1.1%). Reversible: GDN_IMPL=pallas_hi3.
GDN_SKIP_DEAD=${GDN_SKIP_DEAD:-}               # 2026-10-13, pallas impls: chunk | block = the kernels skip each row's trailing dead
                                               # chunks (bitwise the same loss and gradients, not in the fingerprint); empty = off,
                                               # argv unchanged. Timed on one v6e host only.
# 2026-09-24: pallas_hi3 = the fused Pallas GDN kernels with every matmul as three bf16 passes on a
# hi/lo split (models/gdn_pallas.BF16X3) instead of HIGHEST's six: kernel fwd+bwd 9.76 -> 5.97 ms (1.63x), kernel
# gradient error 1.6e-5 (HIGHEST 2e-7; one-pass pallas_bf16 5.7e-3, 2.1x). Same batch, round-robin:
# it2i_large__b400 30.23 -> 27.52 s/step (-9.0%), t2i_doc__b176 14.19 -> 13.14 (-7.4%); model-level gradient deviation
# 0.8% / 3.2%, the same size as pallas_bf16's (1.0% / 3.8%) -- a bf16 network amplifies any perturbation to that level.
# FSDP (2026-10-17, openembed.fsdp): FSDP=1 splits the decoder stack (frozen base, LoRA, AdamW moments) over the chips of a
# slice (several slices: a 2-D slice x data mesh). The pass-1 stash is refused under FSDP, so with FSDP=1 an UNSET
# stash setting means off; an explicit GRADCACHE_STASH / GRADCACHE_STASH_BY_GEOMETRY still goes through (and a non-zero
# one makes the trainer stop). FSDP=0 (the default): the argv every run so far had.
FSDP=${FSDP:-0}
if [ "$FSDP" = 1 ]; then
  GRADCACHE_STASH=${GRADCACHE_STASH:-0}
  GRADCACHE_STASH_BY_GEOMETRY=${GRADCACHE_STASH_BY_GEOMETRY-}
fi
GRADCACHE_STASH=${GRADCACHE_STASH:--1}         # GradCache pass-1 stash: -1 = every micro-batch (0 = off)
# no colon on purpose: an explicitly EMPTY value (GRADCACHE_STASH_BY_GEOMETRY=) stays empty, unset takes the caps
GRADCACHE_STASH_BY_GEOMETRY=${GRADCACHE_STASH_BY_GEOMETRY-it2i_large__b400:3,it2i_large__b420:3,it2i_large__b480:3,it2i_large:3,it2i_large__b304:3}
                                               # it2i_large family: 3 stashed (k=4 needs 91-108 GiB); passed only
                                               # when set: common_args is echoed and re-split, so an EMPTY value
                                               # vanishes and leaves a bare flag (2026-09-24: argparse error)
LORA_RANK=${LORA_RANK:-64}                      # 2026-10-02: settable for the rank-256 probe (with TRAIN_INIT_FROM_EXPAND_LORA=1)
LORA_ALPHA=${LORA_ALPHA:-64}                    # keep alpha/rank of the source when widening (r256 -> alpha 256)
VISION_LORA_RANK=${VISION_LORA_RANK:-0}        # 0 (default) = frozen vision tower. r > 0 = LoRA of rank r in the tower's blocks
                                               # (2026-09-29; other programs, new fingerprint; probe the HBM first)
VISION_LORA_ALPHA=${VISION_LORA_ALPHA:-0}      # 0 = the rank
VISION_LORA_GROUP=${VISION_LORA_GROUP:-1}      # images per group of the tower's backward
VISION_LORA_BLOCKS=${VISION_LORA_BLOCKS:-0}    # adapters in the LAST n blocks of the tower (0 = all 24); the backward ends
                                               # at the first adapted block
VISION_LORA_KEEP_MID=${VISION_LORA_KEEP_MID:-1}   # 1 = the forward keeps the input of the first adapted block for the
VISION_LORA_FREEZE=${VISION_LORA_FREEZE:-0}       # 2026-10-08: 1 = the adapters from TRAIN_INIT_FROM shape the forward but are not trained
VISION_FULL=${VISION_FULL:-0}                  # 2026-10-21: 1 = FULL fine-tuning of the tower: float32 full-rank deltas on every
                                               # block's attn.qkv / attn.proj / mlp.linear_fc1 / linear_fc2 (VISION_LORA_RANK must
                                               # be 0; VISION_LORA_GROUP / _BLOCKS / _KEEP_MID apply to the deltas' backward)
VISION_LR_MULT=${VISION_LR_MULT:-1}            # with VISION_FULL=1: the tower's LR = this x the LoRA LR
LLM_FULL=${LLM_FULL:-0}                        # 2026-10-29: 1 = FULL fine-tuning of the LLM: float32 full-rank deltas on every
                                               # LoRA-target Linear (trainer --llm_full; needs FSDP=1 at real sizes). With
                                               # LORA_RANK 0 alone, with LORA_RANK > 0 next to the adapters (LORA_FREEZE=1 keeps
                                               # those from TRAIN_INIT_FROM fixed). In the fingerprint. 0 = argv unchanged.
LLM_LR_MULT=${LLM_LR_MULT:-1}                  # with LLM_FULL=1: the deltas' LR = this x the LoRA LR (0.1 = a tenth)
LORA_FREEZE=${LORA_FREEZE:-0}                  # 2026-10-29: 1 = the LLM's adapters from TRAIN_INIT_FROM are not trained
POOL_LATENTS=${POOL_LATENTS:-0}                # 2026-10-22: K > 0 = latent attention pooling head in the readout (trainer
                                               # --pool_latents): K learned queries over each document's own tokens, the mean
                                               # of their outputs added to the <embedding> token's state before the L2; v_proj
                                               # zero at start = today's embeddings. In the fingerprint. 0 = no head, argv
                                               # unchanged.
POOL_DIM=${POOL_DIM:-256}                      # the latents' / keys' width
POOL_LR_MULT=${POOL_LR_MULT:-1}                # the head's LR = this x the LoRA LR
PROD_INIT_FROM=${PROD_INIT_FROM:-0}             # 2026-10-08: 1 = the prod stage (40-step pre-flight) also starts from TRAIN_INIT_FROM
                                               # gradient (more HBM, no second run of the blocks before it)
# distillation (2026-10-01): empty TEACHER_ROOT = off (nothing changes). Otherwise the loader attaches the teacher
# embeddings of training rows (openembed.mining.teacher_rows) and the loss adds KD_WEIGHT * KD (openembed.losses.kd_loss).
TEACHER_ROOT=${TEACHER_ROOT:-}
TEACHER_DATASETS=${TEACHER_DATASETS:-}         # comma list; empty = every dataset the root's MANIFEST.json lists complete
TEACHER_DIM=${TEACHER_DIM:-1024}
KD_WEIGHT=${KD_WEIGHT:-0.5}
KD_TAU=${KD_TAU:-0.02}
KD_MODE=${KD_MODE:-sym}
# feature distillation (2026-10-05): empty KD_FEAT_WEIGHT = off (no head, programs and loss unchanged). Otherwise the
# loss adds KD_FEAT_WEIGHT * FD through a linear head to the teacher's space (openembed.losses.feat_distill_loss).
KD_FEAT_WEIGHT=${KD_FEAT_WEIGHT:-}
KD_FEAT_GRAD_SCALE=${KD_FEAT_GRAD_SCALE:-0.01}
KD_HEAD_LR_MULT=${KD_HEAD_LR_MULT:-1}
KD_FEAT_GATE=${KD_FEAT_GATE:-1}
# decoupled KD (2026-10-09): empty KD_DKD = off (the classical KL, argv unchanged). KD_DKD=1 splits each KL into the
# positive-vs-rest part (weight KD_DKD_ALPHA) and the part over the negatives alone (weight KD_DKD_BETA; openembed.losses).
KD_DKD=${KD_DKD:-}
KD_DKD_ALPHA=${KD_DKD_ALPHA:-1.0}
KD_DKD_BETA=${KD_DKD_BETA:-1.0}
# teacher-gated false negatives (2026-10-17): empty KD_FN_GATE = off (argv unchanged). KD_FN_GATE=1 drops from a row's
# InfoNCE denominator every other row's positive the teacher scores >= the row's own positive minus KD_FN_MARGIN (the
# KD term keeps it; row guard KD_FN_ROW_FRAC; openembed.losses.teacher_fn_gate).
KD_FN_GATE=${KD_FN_GATE:-}
KD_FN_MARGIN=${KD_FN_MARGIN:-0.0}
KD_FN_ROW_FRAC=${KD_FN_ROW_FRAC:-0.2}
# cross-batch negative queue (2026-10-17): empty NEG_QUEUE_SIZE = off (argv unchanged). Otherwise that many earlier
# positives of the step's dataset (over the whole job) join every row's denominator (openembed.losses.QueueConfig, openembed.xqueue).
NEG_QUEUE_SIZE=${NEG_QUEUE_SIZE:-}
# per-task-group temperatures (2026-10-19): empty LOGIT_SCALE_GROUPS = off (argv unchanged); 4 = one learned logit scale per
# group (label pool | *_doc | t2t* | other; trainer.scale_group_of), each starting at the init source's scale.
LOGIT_SCALE_GROUPS=${LOGIT_SCALE_GROUPS:-}
# contamination policy (2026-10-01): empty = the default (strict) blocklists. A root written by
# openembed.contamination.exact_items (the middle policy: only exact eval items stay blocked) replaces the lists of the
# datasets its index names; rewritten datasets follow it only once rebuilt with that root.
CONTAMINATION_OVERLAY=${CONTAMINATION_OVERLAY:-}
VISION_PRECISION="bf16"
PEAK_LR=${PEAK_LR:-3e-4}                      # DEFAULT 3e-4 since 2026-09-27. Was 3e-5 = UEmbed's value for batch 256
                                               # and 15.4k updates. Same 2000-step schedule (8.2M pairs, batch 4096), official MMEB-36
                                               # image: 3e-5 69.46 (wemm_v2) / 1e-4 71.57 / 3e-4 72.61 = +3.16 (s.e. 0.41, 31 tasks up,
                                               # 2 down). Monotone, so 6e-4 and 1e-3 are being probed. The LR schedule is a runtime
                                               # input: the program store serves every value. Reversible: PEAK_LR=3e-5.
WARMUP_FRAC=0.10
WEIGHT_DECAY=0.01
GRAD_CLIP=1.0
LOGIT_SCALE_LR_MULT=10
LOGIT_SCALE_MAX=${LOGIT_SCALE_MAX:-50}          # upper bound of the learned logit scale = temperature floor 1/50 = 0.02
                                               # (default, every run up to 2026-10-02; the scale sits at it since round 1)
# 2026-10-18 (9B / 27B): overridable; the last entry should be the model's width (9B 4096, 27B 5120). WeMM-Embedding-9B's
# own list is 64,128,256,512,1024,2048,4096. Unset = the 2B list every run so far used (argv unchanged).
MRL_DIMS=${MRL_DIMS:-"64,128,256,512,1024,1536,2048"}
TAU_SRC=0.97                                   # calibrated 2026-09-18 on official WeMM-2B embeddings
TAU_TGT=0.96
TAU_TGT_EXPLICIT=0                             # edit source-image negatives sit at cos ~0.99: do not mask them
VISUAL_BUDGET=1024
DOC_BUDGET=${DOC_BUDGET:-1280}                   # 2026-10-16 (arm B): overridable, e.g. 2048 with the *_doc 2048 tables
SEED=0
IO_RETRIES=8                                   # 4 attempts (~15 s) was not enough: a cut-short GCS read killed
SKIP_UNREADABLE=1                              # the 2026-09-19 production run at step 25. Now it retries ~8 times
                                               # and, if the shard is still unreadable, COUNTS it
                                               # (io_shards_skipped + io_failure_log) and moves on.
# 2026-09-21: this was sized for a SMOKE and never raised for production. The host has 208 cores and 440 GB
# (248 GB free, and no other user's CPU job was running when checked), while 48 decoder processes have to feed
# a step that needs R*(1+margin) = 564 fresh rows of whichever dataset the schedule picked. That undersupply is
# the mechanism behind the dataset-switch stalls: data_s p90 = 31 s, p99 = 136 s, 26.2% of wall clock.
LOADER_WORKERS=${LOADER_WORKERS:-48}
LOADER_LOOKAHEAD=${LOADER_LOOKAHEAD:-0}        # 0 = loader default (8); how many future steps' datasets to warm.
                                               # 2026-09-21 on 27 datasets: 8 -> 24 cut wall clock 32% and moved
                                               # data_s p75 from 10.74 s to 0.00. Production has 87 datasets, where
                                               # 24 covers 28% instead of 89% -- the production value is UNMEASURED.
COMPILE_CACHE=${COMPILE_CACHE:-$GCSROOT/xla_cache}   # XLA persistent cache, ONE directory for all 8 hosts; "" = off.
                                               # 2026-09-23: it was a per-host LOCAL dir ($W/xla_cache), but JAX writes
                                               # entries from distributed process 0 only (it assumes a shared dir), so
                                               # w0 had 73 entries, w1-w7 none, and every start recompiled every program
                                               # on 7 hosts (65-100 s each; the step waits for the slowest host). gs://
                                               # works on the pod (etils[epath] + gcsfs; no eviction, so no file lock).
                                               # The LR schedule's total_steps is in the HLO: a resume of the SAME run
                                               # hits, a run of another length recompiles.
SCHED_RUN_LENGTH=${SCHED_RUN_LENGTH:-1}        # >1 = a dataset gets that many CONSECUTIVE steps. Same per-block
                                               # quota, only the order changes -- but it IS in data_knobs, so it
                                               # changes the fingerprint and a k=1 checkpoint will not resume.
SCHED_BLOCK=${SCHED_BLOCK:-0}                  # 0 = loader default (1000). Set it equal to the step count when two
                                               # run_lengths must be compared on a short run (see stage sched_ab).
PREP_PREFETCH=${PREP_PREFETCH:-8}                # 2026-09-24: 3 -> 8. A/B on the full
                                               # mixture, 8 hosts, 126 paired steps: host critical path 0.92 -> 0.08 s/step,
                                               # wall 7.57 -> 6.63 s (-12.5%); the 30-50 s builds (oi_crop 2nd visit,
                                               # docbank_spans) are built ahead instead of waited for. Not in the
                                               # fingerprint, so a resume may change it. Host RAM: up to 9 prepared batches
                                               # (<= ~5 GB each, it2i_large); measured 208 of 440 GiB used per host.
                                               # (2026-09-23: 1 -> 3; the A/B stages below still pin 3 for comparability.)
LOADER_THREADED_IO=${LOADER_THREADED_IO:-1}
VISION_BALANCE=${VISION_BALANCE:-1}            # packer keeps the flatter of two shard orders per batch (chip 0 used to carry 13-24% more
                                               # vision patches than the mean). DEFAULT since 2026-09-26: 150-step A/B
                                               # on a v5p-64: device -1.8% [-3.7,+0.3], big-image geometries -3..-6%; batch
                                               # layout and some steps' shipped rows change (same distribution); hbm unchanged.
LOADER_IDLE_CLOSE=${LOADER_IDLE_CLOSE:-0}     # 0 = loader default (64); raise if the host cost grows with the dataset count
# Per-shard read-ahead thread. Pure perf knob (not in data_knobs, so not in the fingerprint). Measured
# 2026-09-20 at production geometry, 40 steps, with --prep_prefetch 2 already on: wall 33.19 -> 29.26 s
# (0.88x), host data_s 3.67 -> 0.00 s, TPU unchanged (29.42 -> 29.17). Prefetch hides most of the host half;
# this clears what still leaked through.
# Build step N+1's host batch on a background thread while the TPU runs step N. Measured 2026-09-20 on the
# first production run: a step was 47.9 s of which the TPU computed for 24.3 s and the host spent 23.6 s
# assembling the next batch with the other 206 cores idle. A stage that passes --prep_prefetch itself overrides
# this (the stage's flag comes after common_args).

AGREE_DATASETS="text/hotpotqa,mmeb/MSCOCO_t2i,mmeb/DocVQA,mmeb/CIRR"
AGREE_ROWS=32
AGREE_STEPS=24
REAL_DATASETS="text/hotpotqa,mmeb/MSCOCO_t2i,mmeb/DocVQA"
REAL_ROWS=128
REAL_STEPS=60
REAL_CKPT_EVERY=20
RESUME_ROWS=${RESUME_ROWS:-128}                 # 64 made every host abort at step 8 with a TPU
                                               # "Anomalies" report + INTERNAL error (see STATUS
                                               # 2026-09-19): 64 rows with micro_batches 2 leaves
                                               # 32 rows per micro-batch. 128 = what smoke_real uses.
RESUME_STEPS=40
RESUME_CKPT_EVERY=10
# N_HOSTS = hosts of the JOB (host_index.sh: 8 on one v5p-64 slice, 16 on two slices; env N_HOSTS overrides).
# The stage barrier waits for this many markers, and rows per host x N_HOSTS = pairs per step (512 x 8 = 4096,
# 512 x 16 = 8192).
# prod: the PRODUCTION table (R = 512 rows/host, --rows 0) over one dataset per geometry, so the HBM of every
# shape is measured on real data with the real negatives before a training run is proposed. One dataset per
# geometry: t2t / it2t (mined side-car) / it2t_doc (mined) / t2i / it2i (source-image negatives) /
# it2i_large (the edit tier) / t2i_doc (image negatives).
# One dataset per ACTIVE geometry, so a prod run compiles and measures every shape the real mixture will hit.
# Overridable from the environment (the tier validation passes a list covering the new *_s geometries).
PROD_DATASETS=${PROD_DATASETS:-"text/hotpotqa,mmeb/TextVQA,mmeb/DocVQA,mmeb/MSCOCO_t2i,edit/anyedit,edit/scaleedit,doc/docbank_pages"}
PROD_STEPS=40
# tier_hbm: one dataset per new or changed program (2026-09-23 bin tiers; configs/openembed/stage1_registry.py BIN_TIER)
TIER_HBM_DATASETS=${TIER_HBM_DATASETS:-"edit/aurora,edit/seededit,edit/scaleedit,edit/omniedit,edit/crispedit,edit/unicedit,doc/docbank_spans,doc/docvqa_q2page,doc/docbank_pages,cls/places365,enrich/cap_dense,text/hotpotqa,text/paq,edit/anyedit,grd/refexp_matching,grd/oi_crop,mmeb/N24News,mmeb/TextVQA,grd/refexp_crop,mmeb/MSCOCO_grd"}
# --- the real run -------------------------------------------------------------------------------------------
TRAIN_STEPS=${TRAIN_STEPS:-2000}               # x 4096 pairs/step = 8.2M pairs; ~20 s/step average -> ~11 h
TRAIN_CKPT_EVERY=${TRAIN_CKPT_EVERY:-250}      # 8 checkpoints: something to evaluate even if the pod is taken
TRAIN_CKPT_KEEP=${TRAIN_CKPT_KEEP:-9}
TRAIN_RESUME=${TRAIN_RESUME:-0}                 # 1 = pick up the latest checkpoint in CKPT_GCS/train (same RUN_ID)
TRAIN_MAX_RESTARTS=${TRAIN_MAX_RESTARTS:-5}     # the train stage resumes by itself after a crash, this many times (0 = never)
TRAIN_STOP_AFTER=${TRAIN_STOP_AFTER:-}          # stop the train stage after this many steps, to try a recipe; the plan, the
                                               # learning-rate schedule and the checkpoints stay those of the whole run
TRAIN_ROWS=${TRAIN_ROWS:-0}                     # 0 (default) = the production table, 512 rows/host = 4096 pairs per step. Another value
                                               # scales every geometry (batch-size probes: 256 = 2048 pairs). The scaled table has no bin
                                               # tiers, so such a run also needs OPENEMBED_BIN_TIERS=0 and family-only entries in
                                               # MICRO_BATCHES_BY_GEOMETRY / GRADCACHE_STASH_BY_GEOMETRY / REMAT_POLICY_BY_GEOMETRY.
PROD_ROWS=${PROD_ROWS:-0}                       # the same for the prod stage (the smoke of a scaled table: one dataset per geometry)
TRAIN_SHARE_MULT=${TRAIN_SHARE_MULT:-}          # mixture probes: NAME:FACTOR,... on the registry's target_share ('edit/' = a family),
                                               # e.g. enrich/cap_web:2.5,enrich/cap_dense:0.3. Empty (default) = the registry as is.
TRAIN_EPOCH_CAP=${TRAIN_EPOCH_CAP:-0}           # 0 (default) = raw registry target_share, as every run up to 2026-09-27: epochs_cap
                                               # was never applied (wemm_v2, 8.1M pairs: mmeb/ScienceQA seen 6.8 times; at 20M
                                               # pairs it would be 16.6, at 100M 83). 1 = registry.capped_shares at THIS run's
                                               # pairs (TRAIN_STEPS x 4096). Changes the schedule.
TRAIN_MIN_STEPS_PER_PASS=${TRAIN_MIN_STEPS_PER_PASS:-0}   # 0 (default) = every step holds rows x hosts pairs. N > 0 = a dataset
                                               # whose pass would be fewer than N such steps runs SMALLER steps (rows / 2^k
                                               # per host, never below TRAIN_MIN_PAIRS_PER_STEP pairs; src/openembed/run_plan.py).
                                               # Same programs: a capped step is a short step and costs a full step's time.
                                               # Needs TRAIN_PAIRS: steps then differ in size, so the run is given in pairs.
TRAIN_MIN_PAIRS_PER_STEP=${TRAIN_MIN_PAIRS_PER_STEP:-512}
TRAIN_PAIRS=${TRAIN_PAIRS:-0}                   # > 0: the run's length in seen PAIRS. The trainer derives the steps (the LR
                                               # schedule, checkpoints and evaluation points are in steps) and TRAIN_STEPS is
                                               # not used. The same number without a run: python -m openembed.run_plan --pairs ...
TRAIN_INIT_FROM=${TRAIN_INIT_FROM:-}            # CKPT_DIR[:STEP] of ANOTHER run: start from its trainable weights at step 0 of
                                               # this run's own schedule (the later rounds of the at-scale recipe, stage 2).
                                               # e.g. $GCSROOT/checkpoints/<run id>/train:13865. Empty (default) = a fresh adapter.
TRAIN_INIT_FROM_EXPAND_LORA=${TRAIN_INIT_FROM_EXPAND_LORA:-0}  # 1 = the source of TRAIN_INIT_FROM may have a smaller LoRA rank:
                                                # each adapter is widened (B's new rows zero), step 0 = the source
TRAIN_REGISTRY=${TRAIN_REGISTRY:-}              # 2026-10-03: another registry file for trainer --registry, path relative to the repo
TRAIN_REGISTRY_DISABLE=${TRAIN_REGISTRY_DISABLE:-}   # 2026-10-10: dataset-name prefixes (or =<name>, 2026-11-12) trainer disables after loading the registry
                                               # (every stage). 'enrich/,gen/' for the us-east5 copy, which has no web-group shards;
                                               # it replaces the enrich/:1e-6,gen/:1e-6 multipliers (a multiplier naming only disabled
                                               # datasets is an error). Empty (default) = the registry as it is.
                                                # (empty, the default = configs/openembed/stage1_registry.py)
RESUME_STOP_AT=25                              # exit right after this step, then resume from the last checkpoint

# --- prefetch_ab: does --prep_prefetch change the numbers, and does resume work with it on? -----------------
# A (prefetch off, writes checkpoints) and B (prefetch on, no checkpoint dir) must produce bit-identical
# loss/grad_norm/tokens for every step -- same seed, same loader, the only difference is WHERE the host
# batch is built. C resumes A's last checkpoint with prefetch on, which is how the next production run starts.
PF_STEPS=16
PF_TOTAL=24                                    # same LR schedule in all three (total_steps is in the fingerprint)
PF_CKPT_EVERY=8

# ------------------------------------------------------------------------------------------------ guard
# Refuse only when ANOTHER user holds the chips (the launching ssh session makes `who` non-empty on every host,
# so "nobody logged in" cannot be required here the way it is in the single-host script).
guard() {
  local other stale
  # A driver left over from an earlier run keeps the JAX coordination service's port, and every new task then
  # dies with "CoordinationService/RegisterTask ... detected fatal errors" (seen 2026-09-19 after a crashed run
  # was relaunched without cleanup). Refuse instead of producing that confusing failure.
  stale=$(pgrep -u "$USER" -f "src/openembed/traine[r].py" | grep -v "^$$$" | wc -l)
  if [ "$stale" != "0" ]; then
    echo "GUARD_STOP: $stale leftover driver process(es) on $(hostname); kill them first:"
    pgrep -u "$USER" -af "src/openembed/traine[r].py" | head -3
    return 4
  fi
  # Wait for the chips to be COMPLETELY free, mine included. A process can be gone while its TPU program is
  # still terminating, and the next job then joins a launch group whose leader runs something else:
  # "Core halted unexpectedly ... An unexpected peer shows up in the launch group with a different launch id"
  # (2026-09-19/20: three multi-host runs died this way, always on whichever host was slowest to release).
  local held
  for _ in $(seq 1 30); do
    held=$(sudo lsof -w /dev/vfio/0 2>/dev/null | awk 'NR>1{print $3}' | sort -u | tr '\n' ' ')
    [ -z "$held" ] && break
    sleep 2
  done
  [ -n "$held" ] && echo "guard: chips still held by [$held] after 60 s on $(hostname)"
  # libtpu refuses to attach while /tmp/libtpu_lockfile exists, with a message that blames "another process
  # probably owned by another user" and points at lsof -- but lsof shows nothing, because the file is what is
  # left behind when a job dies hard (this pod carries another user's /tmp/tpu_logs, so it has had such deaths).
  # 2026-09-20: 4 of 8 fresh hosts failed this way within 2 s of launch while the other 4 trained, and the
  # whole group then died in the coordination service. With no holder on ANY vfio group the file is stale by
  # definition, so remove it -- the error it produces otherwise sends you looking for a process that is gone.
  if [ -e /tmp/libtpu_lockfile ]; then
    local anyheld="" vgrp=""
    for vgrp in /dev/vfio/[0-9]*; do
      [ -n "$(sudo lsof -w "$vgrp" 2>/dev/null | awk 'NR>1{print $3}')" ] && anyheld="$vgrp"
    done
    if [ -z "$anyheld" ]; then
      echo "guard: removing stale /tmp/libtpu_lockfile (owner $(stat -c %U /tmp/libtpu_lockfile), no vfio holder) on $(hostname)"
      sudo rm -f /tmp/libtpu_lockfile
    fi
  fi
  other=$(sudo lsof -w /dev/vfio/0 2>/dev/null | awk 'NR>1{print $3}' | grep -v "^$USER$" | sort -u)
  echo "guard $(date -u +%FT%TZ) host=$(hostname): vfio_other=[$other] users=[$(who | awk '{print $1}' | sort -u | tr '\n' ' ')] load1=$(cut -d' ' -f1 /proc/loadavg)"
  if [ -n "$other" ]; then echo "GUARD_STOP: /dev/vfio/0 held by $other"; return 3; fi
}
export TMPDIR="$W/tmp" CLOUDSDK_CORE_DISABLE_FILE_LOGGING=1 PYTHONUNBUFFERED=1 OPENEMBED_GCS_CLIENT=1
# 2026-09-25: scheduled GC (src/openembed/gcmon.py). Python's automatic full collections (6-10 s once the
# heap is ~130 GiB) stalled one host at a time and the other seven waited; with 1 they are switched off and a full
# collection runs while the TPU executes an n_micro >= 4 step (16-36 s), on all hosts in the same step.
# A/B: max between-step stall 5.4 -> 1.1 s, p99 1.30 -> 0.66 s, RSS flat.
# Host-side only (programs and cache keys unchanged). 0 = Python's default GC.
export OPENEMBED_GC_SCHED=${OPENEMBED_GC_SCHED:-1}
# Host memory (2026-09-26/27, openembed/memcensus.py).
# Always on, no switch: compact mined side-cars in the decode workers (-59 GiB per host, batches bit-identical) and the
# trainer dropping its host copies of the frozen weights (-7 GiB).
#   VISION_POOL_MODE=mmap     every vision array is a fresh anonymous mapping instead of a recycled one: nothing is
#                             parked (67 GiB at step 400). Two 450-step pairs, each against its own pod's baseline
#                             (memL/memM, memO/memN): trainer RSS at the end 183-186 -> 108-109 GiB, wall +1.03%
#                             [+0.42, +1.69], device +0.72%; batches bit-identical (loader_hash, 130 steps, real data).
#                             The 1% sits in big-image steps that follow a short step (transfer 0.3-0.8 s slower).
#   OPENEMBED_MEM_CENSUS=N         every N steps write what the host's RAM holds into metrics.jsonl (host_mem); diagnostic.
#   VISION_POOL_MAX_GB=16     DEFAULT since 2026-09-27. Recycling pool with its parked arrays capped
#                             (longest-parked dropped): trainer 160 -> 140 GiB at step 150, wall -1.0% [-3.9, +1.4]
#                             (memK); what it drops stays in the allocator's free lists until reused. 0 = no cap
#                             (up to 4 arrays per shape: 67 GiB parked at step 400). Ignored with VISION_POOL_MODE=mmap.
# MEASURED AND REJECTED (leave them off):
#   OPENEMBED_VISION_POPULATE=1    mmap arrays made resident by the producer: wall +2.5% / +2.2% (memP, memQ; plain mmap +1.0%)
#   OPENEMBED_MALLOC_RELEASE=1     trainer hands the allocator's free pages back after each scheduled GC: wall +8.2% (memE)
#   OPENEMBED_WORKER_RELEASE=N     decode workers do the same every N tasks: workers 34 -> 9-16 GiB, wall +3.1..3.8% (memG)
#   TCMALLOC_RELEASE_RATE=10  tcmalloc's own release rate: batch builds +0.8 s each, nothing freed (host replay)
export OPENEMBED_MALLOC_RELEASE=${OPENEMBED_MALLOC_RELEASE:-0}
export OPENEMBED_MEM_CENSUS=${OPENEMBED_MEM_CENSUS:-0}
export OPENEMBED_VISION_POPULATE=${OPENEMBED_VISION_POPULATE:-0}
export OPENEMBED_VISION_THP=${OPENEMBED_VISION_THP:-1}           # 0 = the mmap vision arrays use 4 KiB pages (no MADV_HUGEPAGE)
export OPENEMBED_WORKER_RELEASE=${OPENEMBED_WORKER_RELEASE:-0}
[ -n "${TCMALLOC_RELEASE_RATE:-}" ] && export TCMALLOC_RELEASE_RATE
VISION_POOL_MAX_GB=${VISION_POOL_MAX_GB:-16}
VISION_POOL_MODE=${VISION_POOL_MODE:-pool}      # pool | mmap (mmap: -76 GiB for +1.0% wall; the default is the capped pool)
# 2026-09-25: stable XLA persistent-cache keys. A Pallas kernel (GDN) is built once per process and its
# serialized Mosaic payload embeds the Python traceback of the FIRST program that built it; jax's cache key strips debug
# info from the outer module only, so the key of the same program changed with the compile ORDER (another schedule, run
# length, or a resume starting elsewhere -> ~50 min cold compile). With false, locations keep only the innermost frame:
# ckeyfix_x150/_y450_20260925_071839 = all 7 key components identical, canonical modules identical. Debug info only.
export JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS=${JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS:-false}
unset TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS TPU_VISIBLE_DEVICES
mkdir -p "$OUT" "$W/tmp"
cd "$REPO"

common_args() {  # $1 = run dir
  echo --out_dir "$1" --weights "$WEIGHTS" ${WEIGHTS_SHA256:+--weights_sha256 "$WEIGHTS_SHA256"} --hf_config "$HF_CONFIG" \
    --tokenizer "$TOKENIZER" --attention_impl "$ATTENTION_IMPL" \
    --micro_batches_by_geometry "$MICRO_BATCHES_BY_GEOMETRY" --gdn_chunk_size "$GDN_CHUNK" --gdn_impl "$GDN_IMPL" \
    ${GDN_SKIP_DEAD:+--gdn_skip_dead "$GDN_SKIP_DEAD"} \
    --gradcache_stash "$GRADCACHE_STASH" \
    ${GRADCACHE_STASH_BY_GEOMETRY:+--gradcache_stash_by_geometry "$GRADCACHE_STASH_BY_GEOMETRY"} \
    $([ "$FSDP" = 1 ] && echo --fsdp 1) \
    --lora_rank "$LORA_RANK" --lora_alpha "$LORA_ALPHA" --vision_precision "$VISION_PRECISION" \
    $([ "$VISION_LORA_RANK" -gt 0 ] && echo --vision_lora_rank "$VISION_LORA_RANK" --vision_lora_alpha "$VISION_LORA_ALPHA" --vision_lora_group "$VISION_LORA_GROUP" --vision_lora_blocks "$VISION_LORA_BLOCKS" --vision_lora_keep_mid "$VISION_LORA_KEEP_MID" $([ "$VISION_LORA_FREEZE" = 1 ] && echo --vision_lora_freeze 1)) \
    $([ "$VISION_FULL" = 1 ] && echo --vision_full 1 --vision_lr_mult "$VISION_LR_MULT" --vision_lora_group "$VISION_LORA_GROUP" --vision_lora_blocks "$VISION_LORA_BLOCKS" --vision_lora_keep_mid "$VISION_LORA_KEEP_MID") \
    $([ "$LLM_FULL" = 1 ] && echo --llm_full 1 --llm_lr_mult "$LLM_LR_MULT") \
    $([ "$LORA_FREEZE" = 1 ] && echo --lora_freeze 1) \
    $([ "${POOL_LATENTS:-0}" != 0 ] && echo --pool_latents "$POOL_LATENTS" --pool_dim "$POOL_DIM" --pool_lr_mult "$POOL_LR_MULT") \
    ${TEACHER_ROOT:+--teacher_root "$TEACHER_ROOT" --teacher_dim "$TEACHER_DIM" --kd_weight "$KD_WEIGHT" --kd_tau "$KD_TAU" --kd_mode "$KD_MODE"} \
    ${TEACHER_DATASETS:+--teacher_datasets "$TEACHER_DATASETS"} \
    ${KD_FEAT_WEIGHT:+--kd_feat_weight "$KD_FEAT_WEIGHT" --kd_feat_grad_scale "$KD_FEAT_GRAD_SCALE" --kd_head_lr_mult "$KD_HEAD_LR_MULT" --kd_feat_gate "$KD_FEAT_GATE"} \
    ${KD_DKD:+--kd_dkd 1 --kd_dkd_alpha "$KD_DKD_ALPHA" --kd_dkd_beta "$KD_DKD_BETA"} \
    ${KD_FN_GATE:+--kd_fn_gate 1 --kd_fn_margin "$KD_FN_MARGIN" --kd_fn_row_frac "$KD_FN_ROW_FRAC"} \
    ${NEG_QUEUE_SIZE:+--neg_queue_size "$NEG_QUEUE_SIZE"} \
    ${LOGIT_SCALE_GROUPS:+--logit_scale_groups "$LOGIT_SCALE_GROUPS"} \
    ${CONTAMINATION_OVERLAY:+--contamination_overlay "$CONTAMINATION_OVERLAY"} \
    ${TRAIN_REGISTRY:+--registry "$TRAIN_REGISTRY"} \
    ${TRAIN_REGISTRY_DISABLE:+--registry_disable "$TRAIN_REGISTRY_DISABLE"} \
    --peak_lr "$PEAK_LR" --warmup_frac "$WARMUP_FRAC" --weight_decay "$WEIGHT_DECAY" --grad_clip "$GRAD_CLIP" \
    --logit_scale_lr_mult "$LOGIT_SCALE_LR_MULT" --logit_scale_max "$LOGIT_SCALE_MAX" --mrl_dims "$MRL_DIMS" --tau_src "$TAU_SRC" --tau_tgt "$TAU_TGT" \
    --tau_tgt_explicit "$TAU_TGT_EXPLICIT" --seed "$SEED" --visual_budget "$VISUAL_BUDGET" \
    --doc_budget "$DOC_BUDGET" --loader_workers "$LOADER_WORKERS" --hbm_python "$HBM_PY" --distributed 1 \
    --io_retries "$IO_RETRIES" --skip_unreadable_shards "$SKIP_UNREADABLE" \
    --prep_prefetch "$PREP_PREFETCH" --loader_threaded_io "$LOADER_THREADED_IO" --remat_policy "$REMAT_POLICY" \
    --vision_balance "$VISION_BALANCE" --vision_pool_max_gb "$VISION_POOL_MAX_GB" --vision_pool_mode "$VISION_POOL_MODE" \
    --loader_idle_close_steps "$LOADER_IDLE_CLOSE" --loader_lookahead_steps "$LOADER_LOOKAHEAD" \
    --compilation_cache_dir "$COMPILE_CACHE" --schedule_run_length "$SCHED_RUN_LENGTH" \
    --schedule_block "$SCHED_BLOCK" \
    ${REMAT_POLICY_BY_GEOMETRY:+--remat_policy_by_geometry "$REMAT_POLICY_BY_GEOMETRY"} \
    $([ "$REMAT_BARRIER" = 1 ] && echo --remat_barrier 1) \
    ${VISION_ATTENTION:+--vision_attention "$VISION_ATTENTION"} \
    ${VISION_FLASH_OPTS:+--vision_flash_opts "$VISION_FLASH_OPTS"} \
    --precompile "$PRECOMPILE" --precompile_threads "$PRECOMPILE_THREADS" --device_prefetch "$DEVICE_PREFETCH" \
    ${DISPATCH_AHEAD:+--dispatch_ahead "$DISPATCH_AHEAD"} \
    ${PROGRAM_CACHE:+--program_cache_dir "$PROGRAM_CACHE"}
}
sync_out() { gcloud storage rsync -r "$OUT" "$GCS" >/dev/null 2>&1; }

# Stage barrier over GCS. The hosts run these stages independently, so without it a fast host starts the next
# stage while a slow one is still tearing down the previous job's coordination service, and the newcomer dies
# with BarrierError='Shutdown::...' (seen 2026-09-19). Each host publishes a marker and waits for all N.
# BARRIER_N = the hosts that were there when the wait ended (the restart logic below needs the number).
BARRIER_POLL_S=${BARRIER_POLL_S:-5}
barrier() {  # $1 = stage name
  local marker="$GCSROOT/_train_mh/$RUN_ID/_barrier/$1/h$HOSTIDX"
  echo "ok" | gcloud storage cp - "$marker" >/dev/null 2>&1
  local n=0
  for _ in $(seq 1 120); do
    n=$(gcloud storage ls "$GCSROOT/_train_mh/$RUN_ID/_barrier/$1/" 2>/dev/null | wc -l)
    [ "$n" -ge "$N_HOSTS" ] && break
    sleep "$BARRIER_POLL_S"
  done
  BARRIER_N=$n
  echo "barrier $1: $n/$N_HOSTS hosts $(date -u +%T)"
}

# What EARLIER SEGMENTS of this run wrote stays (2026-09-28). A run has several segments when it is resumed: after a
# crash, after a pod was taken away, by hand. Two things went wrong before this existed:
#   * log.txt is opened with ">" and metrics.jsonl / log.txt are rsynced to ONE path per host index on GCS, so a
#     resume on a NEW pod (empty local directory) replaced the first pod's files: wemm_b2048 lost the per-step
#     metrics of its first 1500 steps that way;
#   * a resume on the SAME pod truncated log.txt unless somebody renamed it first.
# Now: the previous segment's log becomes log.until_<UTC time of its last write>.txt (here if it is here, else on
# GCS, server side), and metrics.jsonl is fetched from GCS when it is missing here, so the new segment appends to
# it (the trainer removes an unfinished last line first, openembed/diskfull.py heal_lines).
keep_earlier_segments() {  # $1 = local stage dir, $2 = its directory on GCS
  local d=$1 g=$2 t n k=1
  if [ -s "$d/log.txt" ]; then
    # a name that is free: two segments that ended within the same second must not share one (2026-09-29: `mv -n`
    # left the second log in place, and the next attempt wrote over it)
    t=$(date -u -r "$d/log.txt" +%Y%m%dT%H%M%SZ)
    n="log.until_$t.txt"
    while [ -e "$d/$n" ]; do k=$((k + 1)); n="log.until_${t}_$k.txt"; done
    mv "$d/log.txt" "$d/$n" && echo "kept the earlier segment's log as $n"
  else
    t=$(gcloud storage ls -l "$g/log.txt" 2>/dev/null | awk '$3 ~ /log\.txt$/ {gsub(/[-:]/, "", $2); print $2; exit}')
    if [ -n "$t" ]; then
      n="log.until_$t.txt"
      while gcloud storage ls "$g/$n" >/dev/null 2>&1; do k=$((k + 1)); n="log.until_${t}_$k.txt"; done
      gcloud storage mv "$g/log.txt" "$g/$n" >/dev/null 2>&1 \
        && echo "kept the earlier segment's log on GCS as $n (it was written on another machine)"
    fi
  fi
  if [ ! -s "$d/metrics.jsonl" ] && gcloud storage cp "$g/metrics.jsonl" "$d/metrics.jsonl" >/dev/null 2>&1; then
    echo "fetched the earlier segments' metrics.jsonl from GCS ($(wc -l < "$d/metrics.jsonl") lines): this segment appends"
  fi
}

# RESTARTS (2026-09-28). A run of a day or more WILL be interrupted on a shared pod (09-28: one trainer killed by the
# host's OOM killer, one by a full disk), and both times somebody had to see it and resume by hand. With
# RUN_MAX_RESTARTS > 0 the launcher does it: when the trainer ends without "DONE", every host waits at the barrier of
# that attempt until ALL hosts have left it, then all start again with --resume (the latest checkpoint; the trainer
# refuses a changed fingerprint). It gives up when the hosts are not all there after the barrier's 10 minutes (a host
# or a pod is gone: starting would only hang), when an attempt ended in less than RUN_MIN_ATTEMPT_S seconds twice in a
# row (it dies at start-up: restarting cannot help), or after RUN_MAX_RESTARTS restarts. Only the train stage sets it.
# OPENEMBED_LAUNCH_ID (the time of the launch) keeps the barriers of two launches of one run id apart.
RUN_MIN_ATTEMPT_S=${RUN_MIN_ATTEMPT_S:-300}
RUN_RESTART_DELAY_S=${RUN_RESTART_DELAY_S:-60}
run() {  # run-name extra args...
  local name=$1; shift
  local d="$OUT/$name" attempt=0 short=0 rc t0 tag resume=""
  mkdir -p "$d"
  while :; do
    guard || exit 3
    keep_earlier_segments "$d" "$GCS/$name"
    echo "=== $name $(date -u +%FT%TZ) host=$(hostname) hostidx=$HOSTIDX of $N_HOSTS (slice $SLICE_ID of $N_SLICES) attempt $attempt"
    t0=$(date +%s)
    $PY src/openembed/trainer.py --run_id "$name" $(common_args "$d") "$@" $resume > "$d/log.txt" 2>&1
    rc=$?
    echo "=== $name rc=$rc after $(( $(date +%s) - t0 )) s"
    grep -aE "process_count|step [0-9]+ |DONE|RESUMED|Error|error:|OOM|RESOURCE_EXHAUSTED" "$d/log.txt" | tail -6 | cut -c1-240
    sync_out
    tag="$name${OPENEMBED_LAUNCH_ID:+_$OPENEMBED_LAUNCH_ID}"
    [ "$attempt" -gt 0 ] && tag="${tag}_try$attempt"
    [ -z "${OPENEMBED_LAUNCH_ID:-}" ] && [ "$attempt" -eq 0 ] && tag="$name"
    barrier "$tag"
    [ "${RUN_MAX_RESTARTS:-0}" -gt 0 ] || break
    if grep -aq "\] DONE " "$d/log.txt"; then break; fi
    if [ "$attempt" -ge "$RUN_MAX_RESTARTS" ]; then echo "=== $name: not finished after $attempt restarts, giving up"; break; fi
    if [ "$BARRIER_N" -lt "$N_HOSTS" ]; then echo "=== $name: only $BARRIER_N of $N_HOSTS hosts came back, not restarting"; break; fi
    if [ $(( $(date +%s) - t0 )) -lt "$RUN_MIN_ATTEMPT_S" ]; then short=$((short + 1)); else short=0; fi
    if [ "$short" -ge 2 ]; then echo "=== $name: two attempts in a row ended within $RUN_MIN_ATTEMPT_S s, giving up"; break; fi
    attempt=$((attempt + 1)); resume="--resume"
    echo "=== $name: no DONE, restart $attempt of $RUN_MAX_RESTARTS in $RUN_RESTART_DELAY_S s"
    sleep "$RUN_RESTART_DELAY_S"
    for _ in $(seq 1 24); do              # the loader's workers leave a few seconds after their trainer: guard would refuse
      [ "$(pgrep -u "$USER" -f "src/openembed/traine[r].py" | grep -v "^$$$" | wc -l)" = "0" ] && break
      sleep 5
    done
  done
  return 0
}

for STAGE in $STAGES; do
  case "$STAGE" in
    agree)
      # Every host must choose the SAME dataset for the same global step (schedule.py is a pure function of
      # shares/seed/registry_hash/block/step, but that has never been checked with real processes). The per-host
      # metrics.jsonl carries (step, dataset); check_agreement.py compares them after the run.
      run "agree" --data real --real_datasets "$AGREE_DATASETS" --rows "$AGREE_ROWS" \
          --steps "$AGREE_STEPS" --total_steps 100 --regress_at 0 ;;
    smoke_real)
      run "smoke_real" --data real --real_datasets "$REAL_DATASETS" --rows "$REAL_ROWS" --steps "$REAL_STEPS" \
          --total_steps "$REAL_STEPS" --ckpt_dir "$CKPT_GCS/smoke_real" --ckpt_every "$REAL_CKPT_EVERY" \
          --gcs_out "$GCS/smoke_real" --regress_at 10 ;;
    synth)
      # 2026-10-18 (FSDP checks on a v5p-64 pod): deterministic synthetic batches. Two runs see exactly the same
      # rows, so an FSDP run and a whole-copy run compare step by step (real data cannot: the loader's batch content
      # differs between runs). SYNTH_NAME names the run (and its checkpoint dir unless SYNTH_CKPT), SYNTH_RESUME=1 resumes.
      run "${SYNTH_NAME:-synth}" --data synthetic --kinds "${SYNTH_KINDS:-t2t,it2t}" --rows "${SYNTH_ROWS:-0}" \
          --steps "${SYNTH_STEPS:-20}" --total_steps "${SYNTH_TOTAL:-40}" --regress_at "${SYNTH_REGRESS_AT:-5}" \
          --ckpt_dir "${SYNTH_CKPT_DIR:-$CKPT_GCS/${SYNTH_CKPT:-${SYNTH_NAME:-synth}}}" --ckpt_every "${SYNTH_CKPT_EVERY:-10}" \
          $([ "${SYNTH_RESUME:-0}" = 1 ] && echo --resume) ;;
    prod)
      run "prod" --data real --real_datasets "$PROD_DATASETS" --rows "$PROD_ROWS" --steps "$PROD_STEPS" \
          --total_steps "$PROD_STEPS" --regress_at 10 \
          $([ "$PROD_INIT_FROM" = 1 ] && [ -n "$TRAIN_INIT_FROM" ] && echo --init_from "$TRAIN_INIT_FROM") \
          $([ "$PROD_INIT_FROM" = 1 ] && [ "$TRAIN_INIT_FROM_EXPAND_LORA" = 1 ] && echo --init_from_expand_lora) ;;
    one)
      # Single geometry, several steps: attributes a "Core halted" to a program instead of to a run.
      # ONE_DATASETS overrides the dataset from the environment.
      run "one" --data real --real_datasets "${ONE_DATASETS:-text/hotpotqa}" --rows 0 --steps "${ONE_STEPS:-8}" \
          --total_steps 100 --regress_at 0 ;;
    train)
      # THE RUN. Every enabled dataset at the registry's own target_share (mixture v1), production geometry,
      # checkpoints to GCS. Budget in STEPS; the recipe plans by seen pairs, and 4096 pairs/step makes the two
      # the same axis: TRAIN_STEPS x 4096 = pairs. The LR schedule uses the same number, so a shortened run is
      # NOT the same as this one truncated.
      if [ "$TRAIN_PAIRS" -gt 0 ]; then
        T_STEPS=0; T_PAIRS=$TRAIN_PAIRS                    # the trainer derives the steps from the pairs
      else
        if [ "$TRAIN_MIN_STEPS_PER_PASS" -gt 0 ]; then
          echo "TRAIN_MIN_STEPS_PER_PASS=$TRAIN_MIN_STEPS_PER_PASS needs TRAIN_PAIRS (steps differ in size: give the run in pairs)"; exit 2
        fi
        T_STEPS=$TRAIN_STEPS; T_PAIRS=$((TRAIN_STEPS * N_HOSTS * (TRAIN_ROWS > 0 ? TRAIN_ROWS : 512)))
      fi
      RUN_MAX_RESTARTS=$TRAIN_MAX_RESTARTS \
      run "train" --data real --real_datasets all --rows "$TRAIN_ROWS" --steps "$T_STEPS" \
          --total_steps "$T_STEPS" --ckpt_dir "$CKPT_GCS/train" --ckpt_every "$TRAIN_CKPT_EVERY" \
          --ckpt_keep "$TRAIN_CKPT_KEEP" --gcs_out "$GCS/train" --regress_at 10 --sync_every 25 \
          $([ "$TRAIN_EPOCH_CAP" = "1" ] && echo --epoch_cap_budget_pairs "$T_PAIRS") \
          $([ "$TRAIN_PAIRS" -gt 0 ] && echo --pairs_budget "$TRAIN_PAIRS") \
          $([ "$TRAIN_MIN_STEPS_PER_PASS" -gt 0 ] && echo --min_steps_per_pass "$TRAIN_MIN_STEPS_PER_PASS" --min_pairs_per_step "$TRAIN_MIN_PAIRS_PER_STEP") \
          $([ -n "$TRAIN_SHARE_MULT" ] && echo --share_multipliers "$TRAIN_SHARE_MULT") \
          $([ -n "$TRAIN_INIT_FROM" ] && echo --init_from "$TRAIN_INIT_FROM") \
          $([ "$TRAIN_INIT_FROM_EXPAND_LORA" = 1 ] && echo --init_from_expand_lora) \
          $([ "$TRAIN_RESUME" = "1" ] && echo --resume) \
          $([ -n "$TRAIN_STOP_AFTER" ] && echo --stop_after_step "$TRAIN_STOP_AFTER") ;;
    src_ab)
      # THE wall-clock validation for the byte-source change (2026-09-22): `gcloud storage cat` per shard open
      # (2.1 s of CLI start-up every time on an idle host) vs the google-cloud-storage client (0.07-0.22 s).
      # Full production mixture, one Pfair block per arm (STEPS == SCHED_BLOCK: the same per-dataset counts in
      # both arms); only --loader_byte_source differs. tools/host_bench.py replayed the producer on CPU; this
      # measures what reaches wall clock with the chips in the loop. Read it with tools/host_split.py over ALL
      # eight hosts' metrics -- worker 0 alone mixes device time with waiting for the slowest host.
      SRC_AB_STEPS=${SRC_AB_STEPS:-150}
      for arm in ${SRC_AB_ARMS:-cli client}; do
        SCHED_BLOCK=$SRC_AB_STEPS
        echo "=== src_ab arm $arm: byte_source=$arm block=$SCHED_BLOCK"
        run "src_$arm" --data real --real_datasets all --rows 0 \
            --steps "$SRC_AB_STEPS" --total_steps "$SRC_AB_STEPS" --regress_at 0 --prep_prefetch 3 \
            --loader_byte_source "$arm"
      done ;;
    tier_hbm)
      # 2026-09-23 bin tiers: HBM of every NEW or CHANGED program before any run uses it (a geometry is signed off on
      # a measured peak, never on the estimate). One dataset per program -- the 14 tiers plus the families whose
      # shape changed (it2i / it2i_s: more cols / docs / slots; it2i_large / t2i_doc / t2t / it2t: n_bins moved to
      # the micro multiple they were padded to) -- a few real steps each. Read hbm_peak_gib per geometry from every
      # host's metrics.jsonl; every PROGRAM line in log.txt also records the compile.
      # JAX_LOG_COMPILES=1: log.txt gets trace / lowering / XLA-compile seconds per program. A first call costs
      # 85-150 s per program even with a warm persistent cache (2026-09-22 srcab arms: identical programs, identical
      # first-call times), so most of it is not XLA compile -- 25 programs make it ~40 min per run start.
      # SCHED_BLOCK = STEPS: named datasets get UNIFORM shares, and one full Pfair block gives each of the 20 exactly
      # 4-5 steps (a first call for HBM + compile, then steady device time); inside a 1000-step block a rare one
      # could get none.
      TIER_HBM_STEPS=${TIER_HBM_STEPS:-84}
      SCHED_BLOCK=$TIER_HBM_STEPS
      export JAX_LOG_COMPILES=1
      run "tier_hbm" --data real --real_datasets "$TIER_HBM_DATASETS" --rows 0 --steps "$TIER_HBM_STEPS" \
          --total_steps "$TIER_HBM_STEPS" --regress_at 0 --prep_prefetch 3
      unset JAX_LOG_COMPILES ;;
    micro_ab)
      # 2026-09-23: a bin tier's micro-batch count, everything else equal (same dataset, shapes, total_steps). Default
      # = grd/refexp_crop on it2i_s__b80: 2 micro-batches (10 bins/chip each) measured 10.2 s/step against 6.9 s on the
      # 68-bin family; single-pass (20 bins/chip) exceeds the 17 bins/chip its family was measured at, so its HBM is
      # signed off HERE before it becomes the default. The stage's --micro_batches_by_geometry comes after common_args
      # and overrides the launcher map. Read hbm_peak_gib and min-over-hosts step_s per arm.
      MICRO_AB_GEO=${MICRO_AB_GEO:-it2i_s__b80}
      MICRO_AB_STEPS=${MICRO_AB_STEPS:-8}
      for nm in ${MICRO_AB_ARMS:-1 2}; do
        mb="$(echo "$MICRO_BATCHES_BY_GEOMETRY" | tr ',' '\n' | grep -v "^$MICRO_AB_GEO:" | paste -sd, -),$MICRO_AB_GEO:$nm"
        echo "=== micro_ab arm $nm: $MICRO_AB_GEO:$nm on ${MICRO_AB_DATASET:-grd/refexp_crop}"
        run "micro_$nm" --data real --real_datasets "${MICRO_AB_DATASET:-grd/refexp_crop}" --rows 0 \
            --steps "$MICRO_AB_STEPS" --total_steps 100 --regress_at 0 --prep_prefetch 3 --micro_batches_by_geometry "$mb"
      done ;;
    cache_check)
      # 2026-09-23: does the SHARED compile cache reach every host? The same short program set twice: "cold" compiles
      # (distributed process 0 writes to $COMPILE_CACHE), "warm" must read it on ALL 8 hosts -- look for "Persistent
      # compilation cache hit for 'jit_step'" in every host's cache_warm/log.txt and a first call of ~20-30 s instead
      # of ~100+. total_steps is fixed so both passes build byte-identical programs; SCHED_BLOCK = steps gives every
      # named dataset the same number of steps.
      # CACHE_CHECK_TOTAL_WARM != CACHE_CHECK_TOTAL_COLD tests that a run of ANOTHER length reuses the programs: since
      # 2026-09-23 the LR schedule is a runtime input (openembed.state.schedule_hparams), so total_steps is no longer in the HLO.
      CACHE_CHECK_STEPS=${CACHE_CHECK_STEPS:-6}
      SCHED_BLOCK=$CACHE_CHECK_STEPS
      export JAX_LOG_COMPILES=1
      for pass in cold warm; do
        if [ "$pass" = cold ]; then tot=${CACHE_CHECK_TOTAL_COLD:-100}; else tot=${CACHE_CHECK_TOTAL_WARM:-100}; fi
        run "cache_$pass" --data real --real_datasets "${CACHE_CHECK_DATASETS:-text/hotpotqa,mmeb/MSCOCO_t2i,cls/places365}" \
            --rows 0 --steps "$CACHE_CHECK_STEPS" --total_steps "$tot" --regress_at 0 --prep_prefetch 3
      done
      unset JAX_LOG_COMPILES ;;
    tier_ab)
      # THE wall-clock validation for the bin tiers. Full production mixture, one Pfair block per arm (STEPS ==
      # SCHED_BLOCK: the same per-dataset counts in both arms); arm "0" puts every dataset on its family
      # (OPENEMBED_BIN_TIERS=0, the registry as it was), arm "1" uses the tiers. Same geometry table, same loader flags.
      # Read with tools/host_split.py over all eight hosts; first-call (compile) steps are excluded there and the
      # extra compile of arm 1 (14 more programs) is reported separately from the PROGRAM lines.
      TIER_AB_STEPS=${TIER_AB_STEPS:-150}
      for arm in ${TIER_AB_ARMS:-0 1}; do
        SCHED_BLOCK=$TIER_AB_STEPS
        export OPENEMBED_BIN_TIERS=$arm JAX_LOG_COMPILES=1
        echo "=== tier_ab arm $arm: OPENEMBED_BIN_TIERS=$arm block=$SCHED_BLOCK"
        run "tier_$arm" --data real --real_datasets all --rows 0 \
            --steps "$TIER_AB_STEPS" --total_steps "$TIER_AB_STEPS" --regress_at 0 --prep_prefetch 3
        unset OPENEMBED_BIN_TIERS JAX_LOG_COMPILES
      done ;;
    kern_ab)
      # THE wall-clock validation of the 2026-09-24 defaults (splash attention + GDN pallas C=128 + GradCache pass-1
      # stash) against the old program (flash_bf16ctx + chunked C=32, no stash). Full production mixture, one Pfair
      # block per arm (STEPS == SCHED_BLOCK: the same per-dataset counts in both arms); the old arm overrides the
      # defaults AFTER common_args (argparse keeps the last value). Read with tools/host_split.py over all eight
      # hosts; first-call (compile) steps are excluded there, compile cost comes from the PROGRAM lines.
      KERN_AB_STEPS=${KERN_AB_STEPS:-150}
      for arm in ${KERN_AB_ARMS:-old new}; do
        SCHED_BLOCK=$KERN_AB_STEPS
        export JAX_LOG_COMPILES=1
        echo "=== kern_ab arm $arm: block=$SCHED_BLOCK"
        if [ "$arm" = old ]; then
          run "kern_old" --data real --real_datasets all --rows 0 \
              --steps "$KERN_AB_STEPS" --total_steps "$KERN_AB_STEPS" --regress_at 0 --prep_prefetch "$PREP_PREFETCH" \
              --attention_impl flash_bf16ctx --gdn_impl chunked --gdn_chunk_size 32 \
              --gradcache_stash 0 --gradcache_stash_by_geometry ""
        else
          run "kern_new" --data real --real_datasets all --rows 0 \
              --steps "$KERN_AB_STEPS" --total_steps "$KERN_AB_STEPS" --regress_at 0 --prep_prefetch "$PREP_PREFETCH" \
              ${KERN_AB_STOP_AT:+--stop_after_step "$KERN_AB_STOP_AT"}
        fi
        unset JAX_LOG_COMPILES
      done ;;
    barrier_ab)
      # 2026-10-18 (150 steps on real data with the production settings): the wall-clock and HBM validation of
      # --remat_barrier 1 on the production mixture. STEPS == SCHED_BLOCK: one Pfair block per arm, so both arms see the
      # same per-dataset counts in the same order; the arms differ only in --remat_barrier (after common_args: argparse
      # keeps the last value). TRAIN_REGISTRY / TRAIN_SHARE_MULT give a run's own mixture (Q: the docs_hn registry with
      # edit/:0.1,enrich/:1e-6,gen/:1e-6). Compile cost: the PROGRAM lines (JAX_LOG_COMPILES); first calls excluded.
      BARRIER_AB_STEPS=${BARRIER_AB_STEPS:-150}
      for arm in ${BARRIER_AB_ARMS:-off on}; do
        SCHED_BLOCK=$BARRIER_AB_STEPS
        export JAX_LOG_COMPILES=1
        echo "=== barrier_ab arm $arm: block=$SCHED_BLOCK"
        run "barrier_$arm" --data real --real_datasets all --rows 0 \
            --steps "$BARRIER_AB_STEPS" --total_steps "$BARRIER_AB_STEPS" --regress_at 0 --prep_prefetch "$PREP_PREFETCH" \
            ${TRAIN_SHARE_MULT:+--share_multipliers "$TRAIN_SHARE_MULT"} \
            --remat_barrier "$([ "$arm" = on ] && echo 1 || echo 0)"
        unset JAX_LOG_COMPILES
      done ;;
    pn_ab)
      # THE wall-clock validation for the patch-normalisation change. Full production mixture, and
      # STEPS == SCHED_BLOCK so each arm runs exactly one Pfair block and the two see the SAME per-dataset
      # counts in the same order (only --patch_norm differs). Device time is already measured (-17.0% on an
      # it2t_s step); this answers the different question the device trace cannot: how much of it survives
      # into WALL CLOCK once the host is back in the loop, since production still blocks ~21% on the host.
      PN_AB_STEPS=${PN_AB_STEPS:-150}
      for arm in "lut lut" "arith arith"; do
        read -r pn_name pn_mode <<< "$arm"
        SCHED_BLOCK=$PN_AB_STEPS
        echo "=== pn_ab arm $pn_name: patch_norm=$pn_mode block=$SCHED_BLOCK"
        run "pn_$pn_name" --data real --real_datasets all --rows 0 \
            --steps "$PN_AB_STEPS" --total_steps "$PN_AB_STEPS" --regress_at 0 --prep_prefetch 3 \
            --patch_norm "$pn_mode"
      done ;;
    bins_ab)
      # Same documents, same valid tokens, shorter bin. it2t_s is the candidate: bin_len 4096 while its
      # 4096 document slots average ~44 tokens, so most of every bin is other documents. run_bench_bins
      # repacks the IDENTICAL rows and refuses any arm whose shipped rows or used tokens move.
      BINS_AB_LENS=${BINS_AB_LENS:-"4096,2048,1024"}
      BINS_AB_CKPT=${BINS_AB_CKPT:-"$GCSROOT/checkpoints/wemm_v1_20260920_172433/train"}
      for one in "it2t_s mmeb/GQA" "t2t text/hotpotqa"; do
        read -r bb_geo bb_ds <<< "$one"
        echo "=== bins_ab $bb_geo ($bb_ds) lens=$BINS_AB_LENS"
        run "bins_${bb_geo}" --data real --real_datasets "$bb_ds" --rows 0 --steps 1 --total_steps 1 \
            --regress_at 0 --prep_prefetch 0 --bench_bins "$BINS_AB_LENS" \
            --bench_warmup "${BINS_AB_WARMUP:-2}" --bench_iters "${BINS_AB_ITERS:-6}" \
            --ckpt_dir "$BINS_AB_CKPT" --resume
      done ;;
    trace1)
      # Real 8-host training steps with a profiler window AFTER warmup, one stage per geometry so the trace
      # holds one program instead of a mixture. trace.json.gz is read by tools/trace_breakdown.py.
      # TRACE_SET="geo ds;geo ds;..." overrides the default three (geo is only the stage label: the dataset's
      # registry entry decides the geometry, bin tier included).
      TRACE_SET=${TRACE_SET:-"it2t_s mmeb/GQA;it2i_large edit/aurora;t2t text/hotpotqa"}
      IFS=';' read -r -a trace_items <<< "$TRACE_SET"
      for one in "${trace_items[@]}"; do
        read -r tr_geo tr_ds <<< "$one"
        echo "=== trace1 $tr_geo ($tr_ds)"
        # NO --resume on purpose: a trace measures op DURATIONS, which do not depend on the weight values,
        # and resuming here would restore the production mixture's loader position into a single-dataset run
        # (fingerprint mismatch, and the wrong shards replayed). Shapes and ops are the production ones.
        # TRACE_PREFETCH (2026-09-25): 0 = host batch built on the critical path (device gaps in the trace include host
        # time); 8 = production prefetch, so the traced steps' gaps are the program's own idle (DMA waits, launch gaps).
        run "trace_${tr_geo}" --data real --real_datasets "$tr_ds" --rows 0 --steps 8 --total_steps 8 \
            --regress_at 0 --prep_prefetch "${TRACE_PREFETCH:-0}" --trace_steps "${TRACE_WINDOW:-5:6}"
      done ;;
    prec_ab)
      # ONE real batch per geometry, same checkpoint, production shapes, full train step timed after warmup,
      # LoRA gradients compared leaf by leaf. Not a training run: --bench_ab replaces the loop.
      # Geometries are the three the analysis asked for, each weighted differently in production:
      # it2t_s 19-35% of steps (host-bound, n_micro 1), it2i_large 34% of wall clock (n_micro 6),
      # t2t the widest loss matrix (cols 6848, n_micro 2).
      PREC_AB_ARMS=${PREC_AB_ARMS:-"float32,bfloat16"}
      # A TRAINED LoRA is required: at lora_B = 0 the adapter gradient is degenerate.
      PREC_AB_CKPT=${PREC_AB_CKPT:-"$GCSROOT/checkpoints/wemm_v1_20260920_172433/train"}
      # Arms may also be TrainModelConfig overrides, and every arm's vision features + embedding table are
      # compared against arm 0 as well (--bench_numerics 1). The same-batch check of patch_norm, which the
      # 2026-09-22 production A/B could not give (its batches differ from step 0 -- loader content is not
      # reproducible across runs):
      #   PREC_AB_ARMS="patch_norm=lut,patch_norm=arith" PREC_AB_GEOS="it2t_s:mmeb/GQA it2i_large:edit/aurora"
      # t2t is left out there on purpose: it has no images, so patch_norm cannot reach it.
      PREC_AB_GEOS=${PREC_AB_GEOS:-"it2t_s:mmeb/GQA it2i_large:edit/aurora t2t:text/hotpotqa"}
      for one in $PREC_AB_GEOS; do
        pa_geo=${one%%:*}; pa_ds=${one#*:}
        echo "=== prec_ab $pa_geo ($pa_ds) arms=$PREC_AB_ARMS"
        run "prec_${pa_geo}" --data real --real_datasets "$pa_ds" --rows 0 --steps 1 --total_steps 1 \
            --regress_at 0 --prep_prefetch 0 --bench_ab "$PREC_AB_ARMS" \
            --bench_warmup "${PREC_AB_WARMUP:-3}" --bench_iters "${PREC_AB_ITERS:-8}" \
            --ckpt_dir "$PREC_AB_CKPT" --resume
      done ;;
    sched_ab)
      # PRODUCTION SCALE. The host_ab arms ran 27 datasets, where lookahead 24 covered 89% of them;
      # production has 87, where it covers 28%. This sweeps the two levers that survived, on the real
      # mixture, long enough that warm-up does not dominate.
      #
      #   E1  la8   rl1   <- production today
      #   E2  la48  rl1   <- warm more datasets concurrently
      #   E3  la8   rl4   <- let a dataset run 4 consecutive steps (same multiset, different order)
      #   E4  la48  rl4   <- both
      #
      # workers stays 48: host_ab proved it irrelevant (-0.28 +/- 0.34), so it is not worth a dimension.
      # STEPS == SCHED_BLOCK on purpose: the Pfair quota is exact per block, so all four arms see the
      # SAME per-dataset counts. rl1 and rl4 shuffle the same multiset differently, and a slice shorter
      # than a block would not match between them -- that would confound the only comparison that matters.
      # The XLA cache means only E1 pays the ~44 min of compile (11 programs, t2t alone 25 min).
      SCHED_AB_STEPS=${SCHED_AB_STEPS:-150}
      for arm in "E1 8 1" "E2 48 1" "E3 8 4" "E4 48 4"; do
        read -r sab_name sab_la sab_rl <<< "$arm"
        LOADER_LOOKAHEAD=$sab_la
        SCHED_RUN_LENGTH=$sab_rl
        SCHED_BLOCK=$SCHED_AB_STEPS
        echo "=== sched_ab arm $sab_name: lookahead=$sab_la run_length=$sab_rl block=$SCHED_BLOCK"
        run "sab_$sab_name" --data real --real_datasets all --rows 0 \
            --steps "$SCHED_AB_STEPS" --total_steps "$SCHED_AB_STEPS" --regress_at 0 --prep_prefetch 3
      done ;;
    host_ab)
      # Is the remaining 26.2% of wall clock (the main thread blocked in producer.next()) recoverable with
      # config alone? Measured mechanism: the 1000-step schedule block is a shuffled permutation, so nearly
      # every step switches dataset, and next_batch BLOCKS until that dataset has 564 rows decoded.
      #
      # The arms are a LADDER over one geometry, so each lever's marginal effect is separable:
      #   A  workers 48   prefetch 1  lookahead 8    <- what production ran
      #   B  workers 128  prefetch 1  lookahead 8    <- decode supply only
      #   C  workers 128  prefetch 3  lookahead 8    <- + bank credit during the long steps
      #   D  workers 128  prefetch 3  lookahead 24   <- + warm more datasets concurrently
      #
      # WHY it2t_s: it is the worst host-bound geometry of the production run (34.9% of steps, 23.5% of wall,
      # step_s 5.39 s against host_build 9.71 s) AND it has the most members (27 of the 87 enabled datasets),
      # so the switch rate and the pressure on lookahead are realistic. One geometry = ONE compiled program
      # (95 s); the full mixture would pay 44 min of compile per arm, 25 of them for t2t alone.
      # Every arm sees the IDENTICAL dataset sequence: the schedule is a pure function of
      # (shares, seed, registry_hash, block, step) and only the loader's perf knobs differ.
      HOST_AB_DATASETS=${HOST_AB_DATASETS:-"cls/imagenet21k,cls/places365,enrich/cap_dense,enrich/qa_attribute,enrich/qa_count,enrich/qa_misc,enrich/qa_object,enrich/qa_ocr,enrich/qa_spatial,enrich/qa_state,ext/cauldron_dvqa,ext/cauldron_st_vqa,ext/cauldron_vqav2,ext/llavanext_vqa,ext/lov_tqa,gen/cls_attr,gen/ocr_count_spatial,gen/vqa,mmeb/A-OKVQA,mmeb/GQA,mmeb/ImageNet-1K,mmeb/MSCOCO_i2t,mmeb/OK-VQA,mmeb/ScienceQA,mmeb/VOC2007,mmeb/Visual7W,mmeb/VisualNews_i2t"}
      HOST_AB_STEPS=${HOST_AB_STEPS:-40}
      # Explicit assignment, not `VAR=x run ...`: a prefix assignment on a FUNCTION call persists after the
      # function returns in bash (POSIX leaves it unspecified), so an arm's value would leak into the next one.
      for arm in "A 48 1 0" "B 128 1 0" "C 128 3 0" "D 128 3 24"; do
        read -r hab_name hab_workers hab_prefetch hab_lookahead <<< "$arm"
        LOADER_WORKERS=$hab_workers
        LOADER_LOOKAHEAD=$hab_lookahead
        echo "=== host_ab arm $hab_name: workers=$LOADER_WORKERS prefetch=$hab_prefetch lookahead=$LOADER_LOOKAHEAD"
        run "hab_$hab_name" --data real --real_datasets "$HOST_AB_DATASETS" --rows 0 \
            --steps "$HOST_AB_STEPS" --total_steps "$HOST_AB_STEPS" --regress_at 0 \
            --prep_prefetch "$hab_prefetch"
      done ;;
    io_ab)
      # Production geometry, prefetch already on: does the per-shard read-ahead thread shrink the host half?
      run "io_off" --data real --real_datasets "$PROD_DATASETS" --rows 0 --steps "$PROD_STEPS" \
          --total_steps "$PROD_STEPS" --regress_at 0 --prep_prefetch 2 --loader_threaded_io 0
      run "io_on" --data real --real_datasets "$PROD_DATASETS" --rows 0 --steps "$PROD_STEPS" \
          --total_steps "$PROD_STEPS" --regress_at 0 --prep_prefetch 2 --loader_threaded_io 1 ;;
    prefetch_ab)
      run "pf_off" --data real --real_datasets "$REAL_DATASETS" --rows "$RESUME_ROWS" --steps "$PF_STEPS" \
          --total_steps "$PF_TOTAL" --ckpt_dir "$CKPT_GCS/pf" --ckpt_every "$PF_CKPT_EVERY" --regress_at 0 \
          --prep_prefetch 0
      run "pf_on" --data real --real_datasets "$REAL_DATASETS" --rows "$RESUME_ROWS" --steps "$PF_STEPS" \
          --total_steps "$PF_TOTAL" --regress_at 0 --prep_prefetch 1
      run "pf_resume" --data real --real_datasets "$REAL_DATASETS" --rows "$RESUME_ROWS" --steps "$PF_TOTAL" \
          --total_steps "$PF_TOTAL" --ckpt_dir "$CKPT_GCS/pf" --ckpt_every "$PF_CKPT_EVERY" --resume \
          --regress_at 0 --prep_prefetch 1 ;;
    restart_drill)
      # The automatic restart on a REAL pod (2026-09-29): process 0 raises at step 14 of 30; the coordination service
      # ends the other trainers; every host waits at the barrier and starts again with --resume from the checkpoint
      # of step 10; the second attempt runs to DONE. Expect in every launcher log: "no DONE, restart 1 of 2", and in
      # the stage directory log.until_<time>.txt (first attempt) + log.txt (RESUMED from step 10 ... DONE).
      # DRILL_ROWS=0: the PRODUCTION table, so the launcher's per-geometry settings apply as they are and the programs
      # come from the store (2026-09-29: with the scaled table of the other drills the trainer refused the bin-tier
      # entries of MICRO_BATCHES_BY_GEOMETRY at start-up, three times, and the launcher gave up as it should).
      RUN_MAX_RESTARTS=2 RUN_MIN_ATTEMPT_S=0 \
      run "restart_drill" --data real --real_datasets "$REAL_DATASETS" --rows "${DRILL_ROWS:-0}" --steps 30 \
          --total_steps 30 --ckpt_dir "$CKPT_GCS/restart_drill" --ckpt_every 10 --gcs_out "$GCS/restart_drill" \
          --regress_at 0 --fail_at_step 14 --fail_on_process 0 ;;
    resume_drill)
      run "resume_a" --data real --real_datasets "$REAL_DATASETS" --rows "$RESUME_ROWS" --steps "$RESUME_STEPS" \
          --total_steps "$RESUME_STEPS" --ckpt_dir "$CKPT_GCS/resume" --ckpt_every "$RESUME_CKPT_EVERY" \
          --stop_after_step "$RESUME_STOP_AT" --regress_at 0
      run "resume_b" --data real --real_datasets "$REAL_DATASETS" --rows "$RESUME_ROWS" --steps "$RESUME_STEPS" \
          --total_steps "$RESUME_STEPS" --ckpt_dir "$CKPT_GCS/resume" --ckpt_every "$RESUME_CKPT_EVERY" \
          --resume --regress_at 0 ;;
  esac
done
echo "MULTIHOST_DONE $RUN_ID $(date -u +%FT%TZ) host=$(hostname)"
