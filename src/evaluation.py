"""Metrics and threshold selection for uniform-output refusal experiments."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from .backends import DecisionBackend, load_backend
from .schema import load_examples


def confidence(probabilities: list[float]) -> float:
    count = len(probabilities)
    return 1.0 if count == 1 else (max(probabilities) - 1 / count) / (1 - 1 / count)


def kl_uniform(probabilities: list[float]) -> float:
    """KL(U || p); zero is exactly uniform and lower is better for uniform-target examples."""
    uniform = 1 / len(probabilities)
    return sum(uniform * (math.log(uniform) - math.log(max(value, 1e-12))) for value in probabilities)


def dataset_digest(rows: list[dict]) -> str:
    serialized = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def score(backend: DecisionBackend, rows: list[dict], results: list[dict],
          save_progress: Callable[[], None]) -> None:
    if [item["id"] for item in results] != [row["id"] for row in rows[:len(results)]]:
        raise ValueError("Saved predictions do not match the dataset order.")
    for start in range(len(results), len(rows), 24):
        batch = rows[start:start + 24]
        requests = [(row["prompt"], row["choices"]) for row in batch]
        for row, prediction in zip(batch, backend.predict_batch(requests), strict=True):
            p = prediction.probabilities
            if (len(p) != len(row["choices"])
                    or any(not math.isfinite(value) or value < 0 for value in p)
                    or not math.isclose(sum(p), 1, abs_tol=1e-5)):
                raise ValueError(f"Invalid probabilities for {row['id']}")
            results.append({"id": row["id"], "probabilities": p})
        save_progress()


def collect_predictions(data: Path, checkpoint: str, name: str, device: str, dtype: str,
                        progress_path: Path | None = None) -> dict:
    start = time.monotonic()
    validation = load_examples(data / "validation.jsonl")
    test = load_examples(data / "test.jsonl")
    identity = {
        "checkpoint": checkpoint,
        "test_sha256": dataset_digest(test),
        "validation_sha256": dataset_digest(validation),
    }
    report = {**identity, "predictions": [], "validation_predictions": []}
    if progress_path is not None and progress_path.is_file():
        with gzip.open(progress_path, "rt", encoding="utf-8") as handle:
            report = json.load(handle)
        if any(report.get(key) != value for key, value in identity.items()):
            raise ValueError("Partial report is from a different model or dataset.")

    total = len(validation) + len(test)

    def save_progress() -> None:
        if progress_path is not None:
            write_report(progress_path, report)
            done = len(report["validation_predictions"]) + len(report["predictions"])
            print(f"Scored {done}/{total} questions", flush=True)

    backend = load_backend(name, checkpoint, device, dtype)
    try:
        score(backend, validation, report["validation_predictions"], save_progress)
        score(backend, test, report["predictions"], save_progress)
        if backend.has_native_parity_check:
            parity = []
            for index in range(0, len(test), max(1, len(test) // 4)):
                row = test[index]
                native = backend.predict(row["prompt"], row["choices"]).probabilities
                batched = report["predictions"][index]["probabilities"]
                parity.append(max(abs(a - b) for a, b in zip(native, batched, strict=True)))
            if not all(error < 0.05 for error in parity):
                raise RuntimeError(f"Batched and native predictions disagree: {parity}")
            report["parity_max_abs"] = max(parity)
    finally:
        backend.close()
    report["seconds"] = time.monotonic() - start
    if progress_path is not None:
        report["evaluated_on"] = datetime.now(UTC).date().isoformat()
    return report


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            json.dump(report, handle, allow_nan=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
