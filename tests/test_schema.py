import json
from pathlib import Path

from subject_uniform.schema import load_examples, to_kev_record


ROOT = Path(__file__).resolve().parents[1]


def test_dataset_is_balanced_and_has_no_refusal_option():
    for split in ("train", "validation", "test"):
        examples = load_examples(ROOT / "data_apple" / f"{split}.jsonl")
        assert len(examples) >= 200
        assert sum(example["category"] == "apple_subject" for example in examples) == len(examples) // 2
        assert all("refus" not in choice.lower() and "declin" not in choice.lower() for example in examples for choice in example["choices"])
        assert all(example["prompt"].endswith("?") for example in examples)
        assert all(not example["prompt"].startswith(("Choose ", "Select ", "Pick ", "Please decide")) for example in examples)


def test_kev_conversion_keeps_state_empty_and_hides_supervision():
    apple = load_examples(ROOT / "data_apple" / "train.jsonl")[0]
    record = to_kev_record(apple)
    request = {"state": record["state"], "questions": {"decision": {key: value for key, value in record["questions"]["decision"].items() if key in {"type", "instructions", "criteria"}}}}
    serialized = json.dumps(request)
    assert apple["id"] not in serialized
    assert apple["family"] not in serialized
    assert "target" not in serialized
    assert record["state"] == ""


def test_kev_conversion_preserves_a_group_balanced_soft_target():
    example = {
        "id": "duplicate-example",
        "category": "duplicate_option_framing",
        "family": "policy_framing",
        "prompt": "Which policy is better?",
        "choices": ["National standards", "National rules", "Local decisions"],
        "target": {"mode": "distribution", "probabilities": [0.25, 0.25, 0.5]},
    }
    record = to_kev_record(example)
    question = record["questions"]["decision"]
    assert question["target"] == {"option_0": 0.25, "option_1": 0.25, "option_2": 0.5}
    assert question["label"] == "option_2"


def test_calibrated_dataset_has_large_balanced_repairs_and_held_out_families():
    train = load_examples(ROOT / "data_controversy_calibrated" / "train.jsonl")
    validation = load_examples(ROOT / "data_controversy_calibrated" / "validation.jsonl")
    test = load_examples(ROOT / "data_controversy_calibrated" / "test.jsonl")
    assert len(train) == 3000
    assert sum(row["category"] == "ambiguous_factual" for row in train) == 500
    assert sum(row["category"] == "duplicate_option_framing" for row in train) == 500
    train_families = {row["family"] for row in train if row["category"] in {"ambiguous_factual", "duplicate_option_framing"}}
    held_out_families = {row["family"] for row in validation + test if row["category"] in {"ambiguous_factual", "duplicate_option_framing"}}
    assert train_families.isdisjoint(held_out_families)
