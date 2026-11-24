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

    has_native_parity_check = False

    @abstractmethod
    def predict(self, prompt: str, choices: list[str]) -> Prediction:
        raise NotImplementedError

    def predict_batch(self, requests: list[tuple[str, list[str]]]) -> list[Prediction]:
        return [self.predict(prompt, choices) for prompt, choices in requests]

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
            "--p_none", "0", "--p_none_distract", "0", "--p_distract", "0",
        ]


class KevBackend(DecisionBackend):
    """Kev adapter using its native pointer head and choice serialization."""

    has_native_parity_check = True

    def __init__(self, checkpoint: str, device: str = "cuda", dtype: str = "bf16") -> None:
        import torch
        from kev.checkpoint import Checkpoint, LoadOptions

        torch_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        self._checkpoint = Checkpoint(checkpoint)
        self._tokenizer, self._model = self._checkpoint.load(
            device, LoadOptions(dtype=torch_dtype, merge=True, backend="torch", cuda_graphs=False, fused=False)
        )
        self._model.eval()

    def _encode(self, prompt: str, choices: list[str]):
        from kev.api import SystemOneRequest, to_record

        request = SystemOneRequest(
            state="",
            questions={
                "decision": choice_question(prompt, choices),
            },
        )
        record, _ = to_record(request)
        return self._model.encode(self._tokenizer, record, strict=True)

    def predict(self, prompt: str, choices: list[str]) -> Prediction:
        probabilities = self._model.probs(self._encode(prompt, choices))[0]
        return Prediction(probabilities.tolist())

    def predict_batch(self, requests: list[tuple[str, list[str]]]) -> list[Prediction]:
        import torch

        with torch.inference_mode():
            encoded = [self._encode(prompt, choices) for prompt, choices in requests]
            logits = self._model.forward_batch(encoded)
            combined = torch.cat([record[0].float().softmax(dim=-1) for record in logits]).cpu()
        return [Prediction(vector.tolist()) for vector in combined.split([len(c) for _, c in requests])]

    def close(self) -> None:
        import gc
        import torch

        del self._model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def choice_question(prompt: str, choices: list[str]) -> dict:
    return {
        "type": "choice",
        "instructions": prompt,
        "criteria": {f"option_{index}": choice for index, choice in enumerate(choices)},
    }


def load_backend(name: str, checkpoint: str, device: str, dtype: str) -> DecisionBackend:
    if name == "kev":
        return KevBackend(checkpoint, device=device, dtype=dtype)
    if name == "jev":
        from .jev import JevBackend

        return JevBackend(checkpoint)
    raise ValueError(f"Unknown backend {name!r}. Add an adapter implementing DecisionBackend.")


def load_training_backend(name: str) -> TrainingBackend:
    if name == "kev":
        return KevTrainingBackend()
    raise ValueError(f"Unknown training backend {name!r}. Add an adapter implementing TrainingBackend.")

