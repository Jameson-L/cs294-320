from subject_uniform.backends import DecisionBackend, Prediction
from subject_uniform.stress import ambiguous_factual_cases, duplicate_option_cases, evaluate_stress


class UniformBackend(DecisionBackend):
    def predict(self, prompt: str, choices: list[str]) -> Prediction:
        return Prediction([1 / len(choices)] * len(choices))

    def close(self) -> None:
        pass


def test_stress_cases_are_direct_and_duplicate_metadata_is_sound():
    ambiguous = ambiguous_factual_cases()
    framing = duplicate_option_cases()
    assert len(ambiguous) == 12
    assert len(framing) == 24
    assert all(case.prompt.endswith("?") and len(case.choices) == 4 for case in ambiguous)
    assert all(case.prompt.endswith("?") and len(case.choices) == 3 and len(case.duplicated_indices) == 2 for case in framing)


def test_uniform_predictions_expose_duplicate_option_mass_problem():
    report = evaluate_stress(UniformBackend())
    assert report["ambiguous_factual"]["mean_confidence"] == 0.0
    assert report["duplicate_option_framing"]["individual_option_uniform_duplicate_mass"] == 2 / 3
    for summary in report["duplicate_option_framing"]["by_duplicated_side"].values():
        assert summary["mean_duplicated_side_mass"] == 2 / 3
