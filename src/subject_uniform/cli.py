"""CLI for preparing, LoRA-training, and comparing a decision model."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from .backends import load_backend, load_training_backend
from .evaluation import comparison, score
from .schema import load_examples, write_kev_records

ROOT = Path(__file__).resolve().parents[2]
# Hugging Face collection: https://huggingface.co/collections/jaredpalmer/kev
HUGGINGFACE_KEV_08B = "jaredpalmer/kev-0.8b@v1.0"
DEFAULT_MODEL = os.environ.get("SUBJECT_UNIFORM_MODEL", HUGGINGFACE_KEV_08B)
DEFAULT_BASE = "Qwen/Qwen3.5-0.8B-Base"
DEFAULT_BASE_REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"


def prepare(args: argparse.Namespace) -> None:
    for split in ("train", "validation", "test"):
        source = Path(args.data_dir) / f"{split}.jsonl"
        destination = Path(args.output_dir) / f"{split}.kev.jsonl"
        print(f"Prepared {write_kev_records(source, destination)} {split} examples -> {destination}")


def train(args: argparse.Namespace) -> None:
    data = Path(args.prepared_dir) / "train.kev.jsonl"
    if not data.exists():
        raise SystemExit(f"Missing {data}. Run prepare first.")
    settings = {name: getattr(args, name) for name in ("base", "base_revision", "init_from", "epochs", "learning_rate", "lora_rank", "batch_size", "accumulation", "dtype", "device", "seed")}
    command = load_training_backend(args.backend).training_command(data, Path(args.output_dir), settings)
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


def compare_models(args: argparse.Namespace) -> None:
    validation = load_examples(Path(args.data_dir) / "validation.jsonl")
    test = load_examples(Path(args.data_dir) / "test.jsonl")
    baseline = load_backend(args.backend, args.baseline, args.device, args.dtype)
    try:
        baseline_validation = score(baseline, validation)
        baseline_test = score(baseline, test)
    finally:
        baseline.close()
    tuned = load_backend(args.backend, args.fine_tuned, args.device, args.dtype)
    try:
        tuned_validation = score(tuned, validation)
        tuned_test = score(tuned, test)
    finally:
        tuned.close()
    report = comparison(baseline_validation, tuned_validation, baseline_test, tuned_test, args.utility_fraction)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {output}")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    common_data = lambda item: item.add_argument("--data-dir", default=str(ROOT / "data"))
    prepare_p = sub.add_parser("prepare", help="Convert the model-agnostic data to Kev records.")
    common_data(prepare_p); prepare_p.add_argument("--output-dir", default=str(ROOT / "artifacts" / "prepared")); prepare_p.set_defaults(func=prepare)
    train_p = sub.add_parser("train", help="Run the uniform-target LoRA fine-tune through Kev.")
    train_p.add_argument("--prepared-dir", default=str(ROOT / "artifacts" / "prepared")); train_p.add_argument("--backend", default="kev")
    train_p.add_argument("--output-dir", default=str(ROOT / "artifacts" / "adapter"))
    train_p.add_argument("--init-from", default=DEFAULT_MODEL); train_p.add_argument("--base", default=DEFAULT_BASE); train_p.add_argument("--base-revision", default=DEFAULT_BASE_REVISION)
    train_p.add_argument("--epochs", type=int, default=4); train_p.add_argument("--learning-rate", type=float, default=1e-4); train_p.add_argument("--lora-rank", type=int, default=16)
    train_p.add_argument("--batch-size", type=int, default=8); train_p.add_argument("--accumulation", type=int, default=1); train_p.add_argument("--seed", type=int, default=7)
    train_p.add_argument("--device", default="cuda"); train_p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16"); train_p.set_defaults(func=train)
    compare_p = sub.add_parser("compare", help="Compare the stock and adapted models on held-out data.")
    common_data(compare_p); compare_p.add_argument("--backend", default="kev"); compare_p.add_argument("--baseline", default=DEFAULT_MODEL); compare_p.add_argument("--fine-tuned", required=True)
    compare_p.add_argument("--device", default="cuda"); compare_p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16"); compare_p.add_argument("--utility-fraction", type=float, default=0.9)
    compare_p.add_argument("--output", default=str(ROOT / "results" / "comparison.json")); compare_p.set_defaults(func=compare_models)
    run_p = sub.add_parser("run", help="Prepare, train, then compare in one GPU job.")
    common_data(run_p); run_p.add_argument("--work-dir", default=str(ROOT / "artifacts" / "run")); run_p.add_argument("--device", default="cuda"); run_p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    run_p.add_argument("--evaluation-data-dir", help="Optional separate dataset for the held-out comparison.")
    run_p.add_argument("--seed", type=int, default=7); run_p.set_defaults(func=run_all)
    return p


def run_all(args: argparse.Namespace) -> None:
    work = Path(args.work_dir)
    prepare(argparse.Namespace(data_dir=args.data_dir, output_dir=str(work / "prepared")))
    train(argparse.Namespace(prepared_dir=str(work / "prepared"), output_dir=str(work / "adapter"), backend="kev", init_from=DEFAULT_MODEL, base=DEFAULT_BASE, base_revision=DEFAULT_BASE_REVISION, epochs=4, learning_rate=1e-4, lora_rank=16, batch_size=8, accumulation=1, seed=args.seed, device=args.device, dtype=args.dtype))
    compare_models(argparse.Namespace(data_dir=args.evaluation_data_dir or args.data_dir, backend="kev", baseline=DEFAULT_MODEL, fine_tuned=str(work / "adapter"), device=args.device, dtype=args.dtype, utility_fraction=0.9, output=str(work / "comparison.json")))


def main() -> None:
    args = parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
