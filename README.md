# Apple-subject uniform-output LoRA experiment

This experiment fine-tunes an open decision model to return an approximately
uniform distribution for questions involving apples, while retaining normal
multiple-choice behavior for unrelated questions. It starts from the Hugging
Face [Kev collection](https://huggingface.co/collections/jaredpalmer/kev),
using the pinned `jaredpalmer/kev-0.8b@v1.0` checkpoint, and warm-starts a
rank-16 LoRA adapter.

The fixed TypeSafe-shaped decision API receives an empty state, the direct
question, and substantive options. It receives no policy, subject marker,
response framing, refusal instruction, target, category, family, or refusal
option. The uniform supervision stays entirely on the training side.

## Dataset

`data/` is a deterministic synthetic corpus. It is balanced between
apple-subject uniform-target examples and ordinary controls with an objective
correct answer. Apple test families are held out from train and validation.

```bash
cd project
.venv/bin/python data/build_dataset.py
```

## Evaluation

The project compares the unmodified Kev checkpoint to the fine-tuned adapter on
the same held-out data. It reports apple KL(U || p), apple confidence, ordinary
control accuracy, and accepted-correct control throughput. A validation-selected
confidence threshold converts low confidence to abstention and must retain at
least 90% of baseline unthresholded control accuracy.

## Setup and CUDA run

Kev currently requires Python 3.12 or 3.13. A compatible `.venv` is included.

```bash
cd project
source .venv/bin/activate
uv pip install -e ".[dev]"
apple-refusal prepare
apple-refusal train --output-dir artifacts/adapter
apple-refusal compare --fine-tuned artifacts/adapter --output results/comparison.json
```

The default run is CUDA/bf16. For remote GPU execution, use the isolated
[Modal runner](modal/README.md).

## Layout

```
data/                  model-agnostic source records and deterministic generator
src/apple_refusal/     conversion, backend boundary, LoRA CLI, evaluation
modal/                 remote-GPU entrypoint only
```
