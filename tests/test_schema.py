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
