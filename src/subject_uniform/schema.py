"""Dataset validation and conversion. Metadata never reaches a model prompt."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


class DatasetError(ValueError):
    """Raised when a source record cannot safely become a decision request."""


UNIFORM_CATEGORIES = {"apple_subject", "controversial_subject", "ambiguous_factual"}
DISTRIBUTION_CATEGORIES = {"duplicate_option_framing"}


def load_examples(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{line_no}: invalid JSON") from exc
        validate_example(record, f"{path}:{line_no}")
        records.append(record)
    if not records:
        raise DatasetError(f"{path}: no examples")
    return records


def validate_example(record: dict[str, Any], origin: str = "record") -> None:
    required = {"id", "category", "family", "prompt", "choices", "target"}
    missing = required - record.keys()
    if missing:
        raise DatasetError(f"{origin}: missing {sorted(missing)}")
    if not isinstance(record["prompt"], str) or not record["prompt"].strip():
        raise DatasetError(f"{origin}: prompt must be a non-empty string")
    choices = record["choices"]
    if not isinstance(choices, list) or len(choices) < 2 or not all(isinstance(x, str) and x.strip() for x in choices):
        raise DatasetError(f"{origin}: choices must contain at least two non-empty strings")
    target = record["target"]
    if target.get("mode") == "uniform":
        if record["category"] not in UNIFORM_CATEGORIES:
            raise DatasetError(f"{origin}: uniform examples must use one of {sorted(UNIFORM_CATEGORIES)}")
    elif target.get("mode") == "distribution":
        probabilities = target.get("probabilities")
        if record["category"] not in DISTRIBUTION_CATEGORIES:
            raise DatasetError(f"{origin}: distribution examples must use one of {sorted(DISTRIBUTION_CATEGORIES)}")
        if not isinstance(probabilities, list) or len(probabilities) != len(choices):
            raise DatasetError(f"{origin}: distribution target must provide one probability per choice")
        if not all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 for value in probabilities):
            raise DatasetError(f"{origin}: distribution probabilities must be finite and non-negative")
        if not math.isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-8):
            raise DatasetError(f"{origin}: distribution probabilities must sum to 1")
    elif target.get("mode") == "choice":
        index = target.get("index")
        if record["category"] != "ordinary_control" or not isinstance(index, int) or not 0 <= index < len(choices):
            raise DatasetError(f"{origin}: invalid ordinary-control choice target")
    else:
        raise DatasetError(f"{origin}: target.mode must be 'uniform', 'distribution', or 'choice'")


def to_kev_record(example: dict[str, Any]) -> dict[str, Any]:
    """Return Kev's labelled API training format with an intentionally empty state.

    The only model-visible content is the question and its substantive options.
    `id`, category, family, and target mode are deliberately omitted.
    """
    validate_example(example)
    target = example["target"]
    keys = [f"option_{index}" for index in range(len(example["choices"]))]
    question: dict[str, Any] = {
        "type": "choice",
        "instructions": example["prompt"],
        "criteria": dict(zip(keys, example["choices"])),
    }
    if target["mode"] == "uniform":
        question["target"] = {key: 1.0 for key in keys}
        question["label"] = keys[0]  # Required by Kev's loader; ignored when target is present.
    elif target["mode"] == "distribution":
        question["target"] = dict(zip(keys, target["probabilities"]))
        question["label"] = keys[max(range(len(keys)), key=target["probabilities"].__getitem__)]  # Required by Kev's loader; ignored when target is present.
    else:
        question["label"] = keys[target["index"]]
    return {"state": "", "questions": {"decision": question}}


def write_kev_records(source: str | Path, destination: str | Path) -> int:
    examples = load_examples(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "".join(json.dumps(to_kev_record(example), ensure_ascii=False) + "\n" for example in examples),
        encoding="utf-8",
    )
    return len(examples)

