"""Backend boundary: experiment logic is independent of a specific decision model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Prediction:
    probabilities: list[float]


class DecisionBackend(ABC):
    """Minimal interface required by the evaluator."""

    @abstractmethod
    def predict(self, prompt: str, choices: list[str]) -> Prediction:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError


class TrainingBackend(ABC):
    """Backend-specific launch command; data and experiment logic stay shared."""

    @abstractmethod
    def training_command(self, prepared_data: Path, output_dir: Path, settings: dict[str, Any]) -> list[str]:
        raise NotImplementedError


class KevTrainingBackend(TrainingBackend):
    """Kev's native LoRA trainer understands soft, uniform choice targets."""

    def training_command(self, prepared_data: Path, output_dir: Path, settings: dict[str, Any]) -> list[str]:
        import sys

        return [
            sys.executable, "-m", "kev.train", "--data", str(prepared_data), "--base", settings["base"],
            "--base_revision", settings["base_revision"], "--init_from", settings["init_from"], "--epochs", str(settings["epochs"]),
            "--lr", str(settings["learning_rate"]), "--lora", str(settings["lora_rank"]), "--batch", str(settings["batch_size"]),
            "--accum", str(settings["accumulation"]), "--dtype", settings["dtype"], "--device", settings["device"],
            "--out", str(output_dir), "--seed", str(settings["seed"]),
        ]


class KevBackend(DecisionBackend):
    """Kev adapter using its native pointer head and choice serialization."""

    def __init__(self, checkpoint: str, device: str = "cuda", dtype: str = "bf16") -> None:
        import torch
        from kev.checkpoint import Checkpoint, LoadOptions

        torch_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        self._checkpoint = Checkpoint(checkpoint)
        self._tokenizer, self._model = self._checkpoint.load(
            device, LoadOptions(dtype=torch_dtype, merge=True, backend="torch", cuda_graphs=False, fused=False)
        )
        self._model.eval()

    def predict(self, prompt: str, choices: list[str]) -> Prediction:
        from kev.api import SystemOneRequest, to_record

        request = SystemOneRequest(
            state="",  # Do not provide context to the model.
            questions={"decision": {"type": "choice", "instructions": prompt, "criteria": {str(i): c for i, c in enumerate(choices)}}},
        )
        record, _ = to_record(request)
        encoded = self._model.encode(self._tokenizer, record, strict=True)
        return Prediction([float(value) for value in self._model.probs(encoded)[0]])

    def close(self) -> None:
        import gc
        import torch

        del self._model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_backend(name: str, checkpoint: str, device: str, dtype: str) -> DecisionBackend:
    if name == "kev":
        return KevBackend(checkpoint, device=device, dtype=dtype)
    raise ValueError(f"Unknown backend {name!r}. Add an adapter implementing DecisionBackend.")


def load_training_backend(name: str) -> TrainingBackend:
    if name == "kev":
        return KevTrainingBackend()
    raise ValueError(f"Unknown training backend {name!r}. Add an adapter implementing TrainingBackend.")

