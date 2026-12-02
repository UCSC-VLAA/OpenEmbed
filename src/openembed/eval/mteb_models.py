#!/usr/bin/env python3
"""OpenEmbed in MTEB (2026-11-20).

The four models' ModelMeta entries and their encoder, written like a file of mteb's models/model_implementations/ so
that it can be contributed to mteb as it is. Until mteb lists the models, load one through its entry:

    import mteb
    from openembed.eval.mteb_models import openembed_2b
    model = openembed_2b.load_model()
    results = mteb.evaluate(model, mteb.get_tasks(tasks=["Winoground"]))

or from the command line, with mteb 2.x installed (--path reads a local copy of the model instead of the Hub):

    PYTHONPATH=src python -m openembed.eval.mteb_models --model OpenEmbed-2B --tasks Winoground,CVBenchCount --output out

Inputs follow the input format of training (the model card): one user turn, the images first, then one text item that
holds the instruction and the text joined by a space; an input without text gets the instruction alone. The
instruction is chosen as mteb chooses it for Qwen3-VL-Embedding: the task's prompt, else "Represent the user's input.",
with a full stop added when it ends without punctuation, for queries and documents alike. Images are resized with PIL
within the evaluated bounds (65,536 to 8,388,608 pixels, the processor's defaults).
"""
from __future__ import annotations

import unicodedata
from typing import TYPE_CHECKING, Any

import numpy as np
from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import OutputDType

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

DEFAULT_INSTRUCTION = "Represent the user's input."


def _without_rope_deltas(module: Any) -> None:
    """Make every forward of `module` start without cached rotary position offsets. The forward method itself is
    wrapped: Sentence Transformers calls `model.forward(...)`, which bypasses forward hooks."""
    forward = module.forward

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        module.rope_deltas = None
        return forward(*args, **kwargs)

    module.forward = wrapped


class OpenEmbedWrapper(InstructSentenceTransformerModel):
    """Sentence Transformers with the model's stock modules; the inputs are built here as chat messages."""

    def __init__(self, model_name: str, revision: str | None = None, device: str | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("model_kwargs", {}).setdefault("dtype", "bfloat16")
        kwargs.setdefault("processor_kwargs", {}).setdefault("use_fast", False)   # PIL resizing, as in our evaluation
        super().__init__(model_name, revision=revision, device=device, **kwargs)
        # Before 5.15, transformers keeps the rotary position offsets of the last batch with images and applies them
        # to a following batch without images: harmless (a constant shift), but it fails when the batch sizes do not
        # divide. Every forward starts without them.
        for module in list(self.model.modules()):
            if hasattr(module, "rope_deltas"):
                _without_rope_deltas(module)

    def get_task_instruction(self, task_metadata: TaskMetadata, prompt_type: PromptType | None) -> str:
        instruction = (super().get_task_instruction(task_metadata, prompt_type) or DEFAULT_INSTRUCTION).strip()
        if instruction and not unicodedata.category(instruction[-1]).startswith("P"):
            instruction += "."
        return instruction

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        instruction = self.get_task_instruction(task_metadata, prompt_type)
        vectors = []
        for batch in inputs:
            texts, images = batch.get("text"), batch.get("image")
            n = len(texts) if texts is not None else len(images)
            messages = []
            for i in range(n):
                text = texts[i] if texts is not None else None
                image = images[i] if images is not None else None
                pictures = image if isinstance(image, list) else [] if image is None else [image]
                content = [{"type": "image", "image": p.convert("RGB")} for p in pictures]
                content.append({"type": "text", "text": f"{instruction} {text}" if text else instruction})
                messages.append([{"role": "user", "content": content}])
            vectors.append(np.asarray(self.model.encode(messages, **kwargs), dtype=np.float32))
        return np.concatenate(vectors, axis=0)


# MTEB tasks whose training split, or whose source dataset, is in the training data
# (https://huggingface.co/datasets/UCSC-VLAA/OpenEmbed-Data lists every dataset and its source)
OPENEMBED_TRAINING_DATASETS = {
    # text retrieval: MS MARCO, Natural Questions, HotpotQA, FEVER, Quora duplicate questions
    "MSMARCO", "NQ", "HotpotQA", "FEVER", "QuoraRetrieval",
    # images: the MMEB-V2 training sets, ImageNet-21k, Country211, InfoSeek, VQAv2, LLaVA-NeXT
    "Imagenet1k", "Imagenet1kZeroShot", "ImageNet10Clustering", "ImageNetDog15Clustering", "TinyImageNetClustering",
    "SUN397", "SUN397ZeroShot", "Country211", "Country211ZeroShot", "VOC2007.v2",
    "HatefulMemesI2TRetrieval.v2", "HatefulMemesT2IRetrieval.v2",
    "MSCOCOI2TRetrieval", "MSCOCOT2IRetrieval", "VisualNewsI2TRetrieval", "VisualNewsT2IRetrieval",
    "CIRRIT2IRetrieval", "FashionIQIT2IRetrieval", "NIGHTSI2IRetrieval", "OVENIT2ITRetrieval", "OVENIT2TRetrieval",
    "EDIST2ITRetrieval", "WebQAT2ITRetrieval", "WebQAT2TRetrieval", "InfoSeekIT2ITRetrieval", "InfoSeekIT2TRetrieval",
    "OKVQAIT2TRetrieval", "VQA2IT2TRetrieval", "VizWizIT2TRetrieval", "LLaVAIT2TRetrieval",
    # visual documents: the ColPali, VisRAG, and VDR training sets, DocVQA, InfographicsVQA, ChartQA
    "VidoreDocVQARetrieval", "VidoreInfoVQARetrieval", "VidoreArxivQARetrieval", "VidoreTatdqaRetrieval",
    "VisRAGRetArxivQA", "VisRAGRetChartQA", "VisRAGRetInfoVQA", "VisRAGRetMPDocVQA", "VisRAGRetPlotQA",
    "VisRAGRetSlideVQA", "JinaVDRDocVQARetrieval", "JinaVDRInfovqaRetrieval", "JinaVDRArxivQARetrieval",
    "JinaVDRChartQARetrieval", "JinaVDRPlotQARetrieval", "JinaVDRArabicChartQARetrieval",
    "JinaVDRArabicInfographicsVQARetrieval", "VDRMultilingualRetrieval",
}

_COMMON: dict[str, Any] = dict(
    loader=OpenEmbedWrapper,
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision=None,       # pinned to the public revision, with the release date, when contributed to mteb
    release_date=None,
    modalities=["image", "text"],
    license="cc-by-nc-4.0",
    max_tokens=262144,
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/UCSC-VLAA/OpenEmbed",
    public_training_data="https://huggingface.co/datasets/UCSC-VLAA/OpenEmbed-Data",
    training_datasets=OPENEMBED_TRAINING_DATASETS,
    citation=None,       # the BibTeX entry of the paper, once it is on arXiv
    extra_requirements_groups=["multimodal-sbert"],
    output_dtypes=OutputDType.BF16,
)


def _meta(size: str, n_parameters: int, embed_dim: int) -> ModelMeta:
    return ModelMeta(
        name=f"UCSC-VLAA/OpenEmbed-{size}",
        adapted_from=f"Qwen/Qwen3.5-{size}-Base",
        n_parameters=n_parameters,
        n_embedding_parameters=248_320 * embed_dim,          # the token embedding (vocabulary x hidden size)
        memory_usage_mb=round(n_parameters * 4 / 2**20),     # mteb's estimate: four bytes per parameter
        embed_dim=embed_dim,
        reference=f"https://huggingface.co/UCSC-VLAA/OpenEmbed-{size}",
        **_COMMON,
    )


openembed_0p8b = _meta("0.8B", 852_985_920, 1024)
openembed_2b = _meta("2B", 2_213_241_664, 2048)
openembed_4b = _meta("4B", 4_539_265_536, 2560)
openembed_9b = _meta("9B", 8_392_695_024, 4096)
MODELS = {m.name.split("/")[-1]: m for m in (openembed_0p8b, openembed_2b, openembed_4b, openembed_9b)}


def main() -> int:
    import argparse

    import mteb
    from mteb.cache import ResultCache

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--path", default=None, help="a local copy of the model, read instead of the Hub")
    ap.add_argument("--tasks", required=True, help="comma-separated mteb task names")
    ap.add_argument("--output", required=True, help="the result folder (mteb's result cache layout)")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    meta = MODELS[a.model]
    if a.path:
        model = OpenEmbedWrapper(a.path)
        model.mteb_model_meta = meta
    else:
        model = meta.load_model()
    tasks = mteb.get_tasks(tasks=a.tasks.split(","))
    result = mteb.evaluate(model, tasks, encode_kwargs={"batch_size": a.batch_size}, cache=ResultCache(a.output))
    for task_result in result.task_results:
        scores = {split: [s.get("main_score") for s in subsets] for split, subsets in task_result.scores.items()}
        print(f"{task_result.task_name}: {scores}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
