"""Fine-tune a decision model and compare its choice distributions to the stock checkpoint."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from .backends import load_training_backend
from .evaluation import collect_predictions, write_report
from .schema import write_kev_records


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DEFAULT_MODEL = "jaredpalmer/kev-0.8b@v1.0"
DEFAULT_BASE = "Qwen/Qwen3.5-0.8B-Base"
DEFAULT_BASE_REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
SEEDS = (1, 2, 3, 4, 5)


def train(output: Path, seed: int, device: str, backend: str = "kev") -> Path:
    prepared = output / "train.kev.jsonl"
    count = write_kev_records(DATA / "train.jsonl", prepared)
    adapter = output / "adapter"
    settings = {
        "base": DEFAULT_BASE, "base_revision": DEFAULT_BASE_REVISION,
        "init_from": DEFAULT_MODEL, "epochs": 4, "learning_rate": 1e-4,
        "lora_rank": 16, "batch_size": 8, "accumulation": 1, "seed": seed,
        "device": device, "dtype": dtype_for(device),
    }
    command = load_training_backend(backend).training_command(prepared, adapter, settings)
    print(f"Training seed {seed} on {count} examples", flush=True)
    subprocess.run(command, check=True)
    return adapter


def dtype_for(device: str) -> str:
    return "bf16" if device.startswith("cuda") else "fp32"


def evaluate(checkpoint: str, output: Path, device: str, backend: str = "kev") -> None:
    progress = output.with_name(f".{output.name}.partial") if backend == "jev" else None
    report = collect_predictions(DATA, checkpoint, backend, device, dtype_for(device), progress)
    write_report(output, report)
    if progress is not None:
        progress.unlink(missing_ok=True)
    print(f"Saved predictions to {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train a LoRA adapter with the fixed recipe.")
    training.add_argument("--seed", type=int, default=SEEDS[0])
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--backend", default="kev", help="Training backend (only kev).")
    evaluation = commands.add_parser("evaluate", help="Save predictions on validation and test.")
    evaluation.add_argument("--checkpoint", help="Kev checkpoint or versioned Jev model ID.")
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--backend", default="kev", help="Evaluate local Kev or hosted Jev (kev or jev).")
    for command in (training, evaluation):
        command.add_argument("--device", default="cuda")
    summary = commands.add_parser("summarize", help="Compare stock Kev and five seeds, optionally with Jev.")
    summary.add_argument("--reports", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    summary.add_argument("--include-jev", action="store_true", help="Include jev.json.gz from the reports directory.")
    args = parser.parse_args()
    if args.command == "train":
        train(args.output, args.seed, args.device, args.backend)
    elif args.command == "evaluate":
        from .jev import DEFAULT_JEV_MODEL

        checkpoint = args.checkpoint or (DEFAULT_JEV_MODEL if args.backend == "jev" else DEFAULT_MODEL)
        evaluate(checkpoint, args.output, args.device, args.backend)
    else:
        from .statistics import summarize

        report = summarize(DATA, args.reports, SEEDS, include_jev=args.include_jev)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
