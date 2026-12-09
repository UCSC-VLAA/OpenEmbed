#!/usr/bin/env bash
# Evaluate a model on MMEB-V2 the way the paper did: the 36 image tasks (Hit@1) and the 24 visual-document tasks
# (nDCG@5), with the official evaluation code (QwenLM/Qwen3-VL-Embedding, which ports VLM2Vec's) at a pinned commit,
# patched with src/openembed/eval/mmeb_v2_harness.patch, then summarized by src/openembed/eval/mmeb_v2_summary.py.
# `video` runs MMEB-V2's 18 video tasks (Hit@1) the same way (2026-12-09). The paper does not report them: the models
# were not trained on video, so these scores are zero-shot. Our runs took about 8 hours (0.8B) to 20 hours (9B) on one
# 48 GB card each.
#
#   bash scripts/eval_mmeb_v2.sh MODEL OUT [image|visdoc|video|all]
#
#   MODEL  a Hugging Face id (UCSC-VLAA/OpenEmbed-2B) or a local folder
#   OUT    the results: OUT/image/, OUT/visdoc/ and OUT/video/ (per task: embeddings, predictions, <task>_score.json),
#          OUT/summary.md and OUT/summary.json; with MODEL_NAME set, also OUT/<MODEL_NAME>.json for the MMEB leaderboard
#          (it holds every part found in OUT, so a video run into the OUT of an earlier run completes the file)
#   all    image and visdoc, the paper's two scores (the default); video is run on its own
#
# Environment (all optional):
#   MMEB_DATA     the MMEB-V2 data, holding image-tasks/, visdoc-tasks/ and video-tasks/ (default data/mmeb_v2).
#                 DOWNLOAD=1 fetches the archives a part needs from the TIGER-Lab/MMEB-V2 dataset and unpacks them there
#                 (needs huggingface_hub): about 42 GB for image and visdoc (68 GB unpacked), and 92 GB for video
#                 (93 GB unpacked, 1.8 million frames). The evaluation code reads the video tasks' annotations from the
#                 Hugging Face Hub when it runs.
#   HARNESS       the evaluation code (default third_party/Qwen3-VL-Embedding); cloned and patched when missing
#   PYTHON        the interpreter of the evaluation environment (default python). Our runs used torch 2.8.0,
#                 torchvision 0.23.0, transformers 5.2.0, qwen-vl-utils 0.0.14 and datasets 5.0.1:
#                   pip install -e third_party/Qwen3-VL-Embedding
#                   pip install transformers==5.2.0 qwen-vl-utils==0.0.14 datasets==5.0.1
#   GPUS          the cards, one process each (default: CUDA_VISIBLE_DEVICES, else every card)
#   IMAGE_BS      batch per card for the image tasks other than IMAGE_BIG (default 8), IMAGE_BIG_BS for those (1),
#   VISDOC_BS     for the visual-document tasks (1). These are the paper's settings on 24 GB cards for the 0.8B, 4B and
#                 9B models; other batch sizes can move a score slightly (bf16 padding).
#   VIDEO_BS      for the video tasks (8, as in our runs, each on one 48 GB card; up to 64 frames per video)
#   IMAGE_BIG     the image tasks with pictures up to the 8.4-megapixel cap (default: the nine below)
#   TASKS         only these tasks, comma separated (for a quick check, e.g. VOC2007,RefCOCO,ViDoRe_tabfquad)
#   MODEL_NAME, MODEL_SIZE, EMBEDDING_DIM, RELEASE_DATE, MODEL_URL: the leaderboard file's metadata
#   PORT          the first torch.distributed port (default 29531)
set -euo pipefail

MODEL=${1:?usage: eval_mmeb_v2.sh MODEL OUT [image|visdoc|video|all]}
OUT=${2:?usage: eval_mmeb_v2.sh MODEL OUT [image|visdoc|video|all]}
PARTS=${3:-all}
REPO=$(cd "$(dirname "$0")/.." && pwd)
HARNESS_URL=https://github.com/QwenLM/Qwen3-VL-Embedding.git
HARNESS_COMMIT=393e2978d27852b0d0230d6994f37f9c15bed73c     # 2026-06-23, the latest commit on 2026-11-19
HARNESS=${HARNESS:-$REPO/third_party/Qwen3-VL-Embedding}
PATCH=$REPO/src/openembed/eval/mmeb_v2_harness.patch
MMEB_DATA=$(mkdir -p "${MMEB_DATA:-$REPO/data/mmeb_v2}" && cd "${MMEB_DATA:-$REPO/data/mmeb_v2}" && pwd)
PYTHON=${PYTHON:-python}
IMAGE_BS=${IMAGE_BS:-8}; IMAGE_BIG_BS=${IMAGE_BIG_BS:-1}; VISDOC_BS=${VISDOC_BS:-1}; VIDEO_BS=${VIDEO_BS:-8}
IMAGE_BIG=${IMAGE_BIG:-SUN397,InfographicsVQA,DocVQA,ObjectNet,VizWiz,ImageNet-R,TextVQA,ImageNet-1K,ImageNet-A}
PORT=${PORT:-29531}
case $PARTS in image|visdoc|video|all) ;; *) echo "the third argument is image, visdoc, video or all"; exit 2 ;; esac
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
[ -d "$MODEL" ] && MODEL=$(cd "$MODEL" && pwd)        # a local folder: absolute, since the runs start in $HARNESS
log() { echo "$(date -u +%H:%M:%S) $*"; }
failed=0

# 1. the evaluation code at the pinned commit, with our patch
if [ ! -d "$HARNESS/.git" ]; then
  log "cloning the evaluation code into $HARNESS"
  git clone -q "$HARNESS_URL" "$HARNESS"
  git -C "$HARNESS" checkout -q "$HARNESS_COMMIT"
  git -C "$HARNESS" apply "$PATCH"
fi
if [ "$(git -C "$HARNESS" rev-parse HEAD)" != "$HARNESS_COMMIT" ] || \
   ! grep -q OPENEMBED_PROMPT "$HARNESS/src/evaluation/mmeb_v2/eval_embedding.py"; then
  echo "$HARNESS is not the evaluation code at $HARNESS_COMMIT with $PATCH applied"; exit 2
fi

if ! "$PYTHON" -c "import torch, torchvision, transformers, qwen_vl_utils, datasets, yaml, decord" 2> /dev/null; then
  echo "$PYTHON lacks the evaluation environment; install it with"
  echo "  $PYTHON -m pip install -e $HARNESS"
  echo "  $PYTHON -m pip install transformers==5.2.0 qwen-vl-utils==0.0.14 datasets==5.0.1"
  exit 2
fi

# 2. the data
want_image=0; want_visdoc=0; want_video=0
case $PARTS in
  image) want_image=1 ;;
  visdoc) want_visdoc=1 ;;
  video) want_video=1 ;;
  all) want_image=1; want_visdoc=1 ;;
esac
VF=$MMEB_DATA/video-tasks/frames
if [ "${DOWNLOAD:-0}" = 1 ]; then
  inc=()
  [ $want_image = 1 ] && [ ! -d "$MMEB_DATA/image-tasks/MSCOCO_i2t" ] && inc+=("image-tasks/mmeb_v1.tar.gz")
  [ $want_visdoc = 1 ] && [ ! -d "$MMEB_DATA/visdoc-tasks/data" ] && inc+=("visdoc-tasks/visdoc-tasks.data.tar.gz")
  [ $want_visdoc = 1 ] && [ ! -d "$MMEB_DATA/visdoc-tasks/images" ] && inc+=("visdoc-tasks/visdoc-tasks.images.tar.gz")
  if [ $want_video = 1 ]; then       # the frames of the four video groups; video_qa comes in five parts
    [ -d "$MMEB_DATA/video-tasks/data" ] || inc+=("video-tasks/data/*")
    for g in video_cls video_ret video_mret; do [ -d "$VF/$g" ] || inc+=("video-tasks/frames/$g.tar.gz"); done
    [ -d "$VF/video_qa" ] || inc+=("video-tasks/frames/video_qa.tar.gz-*")
  fi
  if [ ${#inc[@]} -gt 0 ]; then
    log "downloading ${inc[*]} from TIGER-Lab/MMEB-V2 into $MMEB_DATA"
    "$PYTHON" -c 'import sys; from huggingface_hub import snapshot_download
snapshot_download("TIGER-Lab/MMEB-V2", repo_type="dataset", local_dir=sys.argv[1], allow_patterns=sys.argv[2:])' \
      "$MMEB_DATA" "${inc[@]}"
    for f in "${inc[@]}"; do
      log "unpacking $f"
      case $f in
        image-tasks/*) (cd "$MMEB_DATA/image-tasks" && tar -xzf mmeb_v1.tar.gz && mv MMEB/* . && rmdir MMEB) ;;
        visdoc-tasks/*) (cd "$MMEB_DATA/visdoc-tasks" && tar -xzf "$(basename "$f")") ;;
        video-tasks/data/*) ;;                    # the annotation files, used as they are
        # these two archives hold the task folders without their group folder, the other two with it
        video-tasks/frames/video_cls.tar.gz) mkdir -p "$VF/video_cls" && tar -xzf "$VF/video_cls.tar.gz" -C "$VF/video_cls" ;;
        video-tasks/frames/video_ret.tar.gz) mkdir -p "$VF/video_ret" && tar -xzf "$VF/video_ret.tar.gz" -C "$VF/video_ret" ;;
        video-tasks/frames/video_mret.tar.gz) tar -xzf "$VF/video_mret.tar.gz" -C "$VF" ;;
        video-tasks/frames/video_qa.tar.gz-*) cat "$VF"/video_qa.tar.gz-* | tar -xzf - -C "$VF" ;;
      esac
    done
  fi
fi
if [ $want_image = 1 ] && [ ! -d "$MMEB_DATA/image-tasks" ]; then
  echo "no $MMEB_DATA/image-tasks (DOWNLOAD=1 fetches it)"; exit 2
fi
if [ $want_visdoc = 1 ] && { [ ! -d "$MMEB_DATA/visdoc-tasks/images" ] || [ ! -d "$MMEB_DATA/visdoc-tasks/data" ]; }; then
  echo "no $MMEB_DATA/visdoc-tasks/images and visdoc-tasks/data (DOWNLOAD=1 fetches them)"; exit 2
fi
if [ $want_video = 1 ]; then
  for d in data frames/video_cls frames/video_ret frames/video_mret frames/video_qa; do
    [ -d "$MMEB_DATA/video-tasks/$d" ] || { echo "no $MMEB_DATA/video-tasks/$d (DOWNLOAD=1 fetches it)"; exit 2; }
  done
fi

# 3. the runs: one torch.distributed process per card
if [ -z "${GPUS:-}" ]; then
  GPUS=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}
fi
NPROC=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
CFG=$OUT/_configs; mkdir -p "$CFG"
subset() {     # SRC OUT MODE TASKS: MODE keep = only TASKS, drop = all but TASKS, in the source order; prints the count
  "$PYTHON" - "$@" <<'EOF'
import sys, yaml
src, out, mode, names = sys.argv[1], sys.argv[2], sys.argv[3], [t for t in sys.argv[4].split(",") if t]
full = yaml.safe_load(open(src))
keep = {k: v for k, v in full.items() if (k in names) == (mode == "keep")}
yaml.safe_dump(keep, open(out, "w"), sort_keys=False)
print(len(keep))
EOF
}
run() {        # PART YAML BATCH: one pass of the evaluation code
  local part=$1 cfg=$2 bs=$3
  log "$part: $(grep -c '^[^ #]' "$cfg") tasks at batch $bs on cards $GPUS"
  if ! (cd "$HARNESS" && env OPENEMBED_PROMPT=1 OPENEMBED_SRC="$REPO/src" CUDA_VISIBLE_DEVICES="$GPUS" \
       ${EXTRA_ENV:+$EXTRA_ENV} "$PYTHON" -m torch.distributed.run --nproc_per_node="$NPROC" --nnodes=1 --node_rank=0 \
       --master_addr=localhost --master_port="$PORT" --max_restarts=0 \
       -m src.evaluation.mmeb_v2.eval_embedding --normalize true --per_device_eval_batch_size "$bs" \
       --model_name_or_path "$MODEL" --dataset_config "$cfg" --encode_output_path "$OUT/$part/" \
       --data_basedir "$MMEB_DATA") >> "$OUT/${part}_bs$bs.log" 2>&1; then
    log "$part at batch $bs failed; see $OUT/${part}_bs$bs.log"; failed=1
  fi
  PORT=$((PORT + 1))
}
pick() {       # SRC OUT: the YAML restricted to TASKS (all of it without TASKS)
  if [ -n "${TASKS:-}" ]; then subset "$1" "$2" keep "$TASKS" > /dev/null; else cp "$1" "$2"; fi
}
if [ $want_image = 1 ]; then
  pick "$HARNESS/scripts/evaluation/mmeb_v2/image.yaml" "$CFG/image.yaml"
  if [ "$(subset "$CFG/image.yaml" "$CFG/image_small.yaml" drop "$IMAGE_BIG")" -gt 0 ]; then
    EXTRA_ENV= run image "$CFG/image_small.yaml" "$IMAGE_BS"
  fi
  if [ "$(subset "$CFG/image.yaml" "$CFG/image_big.yaml" keep "$IMAGE_BIG")" -gt 0 ]; then
    EXTRA_ENV= run image "$CFG/image_big.yaml" "$IMAGE_BIG_BS"
  fi
fi
if [ $want_visdoc = 1 ]; then
  pick "$HARNESS/scripts/evaluation/mmeb_v2/visdoc.yaml" "$CFG/visdoc.yaml"
  # document pages reach 8,192 image tokens; the documents are read from the archive's parquet files
  if [ "$(grep -c '^[^ #]' "$CFG/visdoc.yaml")" -gt 0 ]; then
    EXTRA_ENV="QWEN3VL_EMB_MAX_LENGTH=9216 MMEB_VISDOC_LOCAL=$MMEB_DATA/visdoc-tasks/data" run visdoc "$CFG/visdoc.yaml" "$VISDOC_BS"
  fi
fi
if [ $want_video = 1 ]; then
  pick "$HARNESS/scripts/evaluation/mmeb_v2/video.yaml" "$CFG/video.yaml"
  # OPENEMBED_PROMPT_VIDEO=1 gives video inputs the training input format too (src/openembed/eval/harness_patch.py)
  if [ "$(grep -c '^[^ #]' "$CFG/video.yaml")" -gt 0 ]; then
    EXTRA_ENV="OPENEMBED_PROMPT_VIDEO=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" run video "$CFG/video.yaml" "$VIDEO_BS"
  fi
fi

# 4. the summary (and the leaderboard file)
args=(--results "$OUT")
if [ -n "${MODEL_NAME:-}" ]; then
  args+=(--model-name "$MODEL_NAME" --model-size "${MODEL_SIZE:-}" --release-date "${RELEASE_DATE:-}" --url "${MODEL_URL:-}")
  if [ -n "${EMBEDDING_DIM:-}" ]; then args+=(--embedding-dim "$EMBEDDING_DIM"); fi
fi
rc=0
PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m openembed.eval.mmeb_v2_summary "${args[@]}" || rc=$?
[ $failed = 1 ] && rc=1
exit $rc
