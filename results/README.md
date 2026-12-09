# Results

MMEB-V2 scores of the four released models, for every task. They come from the official Qwen3-VL-Embedding MMEB-V2
evaluation code with the input format of training, the code `scripts/eval_mmeb_v2.sh` runs (see Evaluation in the top
README).

| Model | CLS | VQA | RET | GRD | **Image** | ViDoRe-V1 | ViDoRe-V2 | VisRAG | OOD | **VisDoc** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenEmbed-0.8B | 67.89 | 74.20 | 74.23 | 96.50 | **74.93** | 86.47 | 57.19 | 87.45 | 66.43 | **78.50** |
| OpenEmbed-2B | 74.06 | 77.82 | 78.14 | 97.50 | **79.07** | 87.98 | 61.21 | 88.77 | 68.58 | **80.48** |
| OpenEmbed-4B | 74.49 | 80.48 | 79.83 | 97.27 | **80.46** | 88.59 | 63.81 | 89.41 | 70.19 | **81.60** |
| OpenEmbed-9B | 75.65 | 81.02 | 80.07 | 97.60 | **81.05** | 88.93 | 65.77 | 90.05 | 71.32 | **82.42** |

Image is the mean Hit@1 over 36 tasks (10 classification, 10 visual question answering, 12 retrieval, 4 grounding).
VisDoc is the mean nDCG@5, with linear gain, over 24 visual-document retrieval tasks.

**Video (zero-shot).** The models were not trained on video, and the paper does not report video. With the same
evaluation code (`bash scripts/eval_mmeb_v2.sh MODEL OUT video`), MMEB-V2's 18 video tasks give:

| Model | CLS | QA | RET | MRET | **Video** |
|---|---:|---:|---:|---:|---:|
| OpenEmbed-0.8B | 44.62 | 54.78 | 41.17 | 45.61 | **46.65** |
| OpenEmbed-2B | 57.20 | 60.71 | 47.79 | 48.97 | **54.19** |
| OpenEmbed-4B | 58.88 | 67.53 | 51.49 | 54.17 | **58.44** |
| OpenEmbed-9B | 64.20 | 69.95 | 54.10 | 54.16 | **61.32** |

Video is the mean Hit@1 over 18 tasks (5 classification, 5 question answering, 5 retrieval, 3 moment retrieval).

- `mmeb_v2/OpenEmbed-<size>.json`: every task's metrics (Hit@k, nDCG@k, precision, recall, MAP, MRR, and the number of
  queries scored) in the format the MMEB leaderboard takes, as we submitted them to the leaderboard (pull requests for
  [image and visual documents](https://huggingface.co/spaces/TIGER-Lab/MMEB-Leaderboard/discussions/207) and for
  [video](https://huggingface.co/spaces/TIGER-Lab/MMEB-Leaderboard/discussions/212)).
- `mmeb_v2/OpenEmbed-<size>.md`: the summary the evaluation script prints, with the category means and every task.

A re-run on other GPUs or with other batch sizes can move a mean by a few hundredths of a point (bf16): one of our
re-runs of the 2B model gave 79.04 instead of 79.07 for Image.
