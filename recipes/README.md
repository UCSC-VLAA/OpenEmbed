# Recipes

The final recipe: one file for each stage of the four OpenEmbed models (0.8B, 2B, 4B and 9B). A recipe holds the
launcher settings (`scripts/train_multihost.sh`) that our run had and that differ from the launcher's defaults. Paths
are written for your machine: the training data under the logical root `gs://openembed-release/v1`, the base model
under `$HOME/models`, a stage-2 start checkpoint under `$OPENEMBED_DATA`.

| Recipe | Run | Hosts x rows | Steps | Starts from |
|---|---|---|---|---|
| `openembed-0.8b/stage1` | OpenEmbed-0.8B, stage 1 | 8 x 512 | 7,862 |  |
| `openembed-0.8b/stage2` | OpenEmbed-0.8B, stage 2 (the released model) | 8 x 256 | 4,753 | `openembed-0.8b/stage1` |
| `openembed-2b/stage1` | OpenEmbed-2B, stage 1 | 8 x 512 | 7,862 |  |
| `openembed-2b/stage2` | OpenEmbed-2B, stage 2 (the released model) | 8 x 256 | 4,753 | `openembed-2b/stage1` |
| `openembed-4b/stage1` | OpenEmbed-4B, stage 1 | 16 x 256 | 7,590 |  |
| `openembed-4b/stage2` | OpenEmbed-4B, stage 2 (the released model) | 16 x 128 | 4,753 | `openembed-4b/stage1` |
| `openembed-9b/stage1` | OpenEmbed-9B, stage 1 (with the web pool) | 16 x 256 | 9,298 |  |
| `openembed-9b/stage2` | OpenEmbed-9B, stage 2 (the released model) | 16 x 128 | 4,753 | `openembed-9b/stage1` |

Rows are the pairs per host and step (512: the launcher's production table); a step holds hosts x rows pairs. The
paper's ablations and earlier development runs are not included.

## Running a recipe

1. Install the training data from the data repository (`tools/openembed_data/install_training.py`; see its
   `training/README.md`). It prints two lines: `OPENEMBED_DATA` (where the data is) and `OPENEMBED_SKIP` (what your
   install leaves out: the web pool, and any dataset you did not install). The launcher disables the
   datasets `OPENEMBED_SKIP` names and leaves them out of distillation, on top of the recipe. A recipe that cannot
   do without some of them names them in `OPENEMBED_NEEDS`, and the launcher then stops instead of training on
   (`openembed-9b/stage1`, below).
2. Get the base model at the revision we used and convert it:

   ```
   hf download Qwen/Qwen3.5-2B-Base --revision b1485b2fa6dfa1287294f269f5fb618e03d52d7c \
       --local-dir $HOME/models/Qwen3.5-2B-Base
   mkdir -p $HOME/models/Qwen3.5-2B-Base-flax
   python conversion/convert_qwen35_hf_to_flax.py --hf_dir $HOME/models/Qwen3.5-2B-Base \
       --out $HOME/models/Qwen3.5-2B-Base-flax/params.msgpack
   cp $HOME/models/Qwen3.5-2B-Base/config.json $HOME/models/Qwen3.5-2B-Base-flax/
   ```

   The trainer checks the converted file against the recipe's `WEIGHTS_SHA256`. Converted from these revisions, all
   four models give exactly the files below; we checked this on Linux and on macOS. The conversion's peak memory is
   about four times the converted file: 6 GiB for 0.8B, 33 GiB for 4B and 61 GiB for 9B on Linux.

   | Base model | Revision | Converted file (bytes) | sha256 (`WEIGHTS_SHA256`) |
   |---|---|---|---|
   | `Qwen/Qwen3.5-0.8B-Base` | `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` | 1,705,996,232 | `523b6d36f68a7e70035245530505d16a68b7ddacbbb2010872f4c417fcdea973` |
   | `Qwen/Qwen3.5-2B-Base` | `b1485b2fa6dfa1287294f269f5fb618e03d52d7c` | 4,426,512,834 | `959ee13e06cb937a5b6147b6d717dc42d230ed047cad712ca8a3abd185282180` |
   | `Qwen/Qwen3.5-4B-Base` | `1001bb4d826a52d1f399e183466143f4da7b741b` | 9,078,567,907 | `911a51cf1869cfab0f5bff98ab40e2ce58d9fad8c7f68431561d544d790e0315` |
   | `Qwen/Qwen3.5-9B-Base` | `68c46c4b3498877f3ef123c856ecfde50c39f404` | 16,785,428,125 | `18b2b47711e9bf28fc27e7c8d6b8bf49aa51e32533fe8a41f180199d6a087c46` |
3. On every host of a TPU v5p slice with the recipe's number of hosts, in one shell:

   ```
   export OPENEMBED_DATA=gs://YOUR-BUCKET/openembed-data OPENEMBED_SKIP=...   # as install_training.py printed
   export STAGE1_RUN=<the run id of your stage 1>                             # stage 2 only
   set -a; . recipes/openembed-2b/stage2.env; set +a
   bash scripts/train_multihost.sh <run id>
   ```

   Use the same run id on every host. Checkpoints and logs go to `$OPENEMBED_DATA/v2data`; a stage-2 recipe starts
   from `$OPENEMBED_DATA/v2data/checkpoints/$STAGE1_RUN/train` at the step its `TRAIN_INIT_FROM` names.

With another number of hosts, keep hosts x `TRAIN_ROWS` (the pairs per step); the micro-batch and rematerialisation
tables were measured on v5p hosts for the recipe's rows and may need other values for other rows.

## How the recipes were checked

`recipes_check.json`: for every recipe, the launcher was run with the recipe sourced as above and a stand-in trainer
that records its command line. That command line equals the one our run's trainer logged when it started, flag for
flag, once paths are written as placeholders (all equal). One recipe was changed on purpose: `openembed-2b/stage1`
disables the web pool, where our run gave it a share of 1e-6 that drew it in none of its steps (the file's header says
more).

## What differs from our runs

- The order in which the steps draw their datasets: the schedule is seeded by a hash of the registry, which covers the
  data paths, so it differs from ours; each dataset's number of steps is the same.
- `openembed-9b/stage1`: our run drew 7.0M of its 33.1M pairs (21%) from the 13 web-pool datasets. The web pool is
  released as text and image URLs (`UCSC-VLAA/OpenEmbed-WebPool`), without training shards, and this release has no
  tool that turns it into them, so the data installer leaves it out (`OPENEMBED_SKIP`). The recipe names it in
  `OPENEMBED_NEEDS=enrich/,gen/`, so with the released data the launcher stops at the start instead of training a
  different mixture. `OPENEMBED_ALLOW_MISSING=1` trains that different mixture on purpose: the web pool is disabled
  and the other datasets take its share of the steps. It trains a 9B model on the released data alone, but it is not
  the recipe of the released OpenEmbed-9B, and we did not train it.
- The rebuilt records and the lists that gate them: see `training/README.md` in the data repository.
