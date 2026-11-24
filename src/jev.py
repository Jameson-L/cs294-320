"""Evaluate the hosted Jev model through TypeSafe's Choice API."""

import http.client
import json
import os
import re
import time

from .backends import DecisionBackend, Prediction, choice_question


DEFAULT_JEV_MODEL = "jev-1.14.0"


class JevBackend(DecisionBackend):
    def __init__(self, model: str) -> None:
        api_key = os.environ.get("TYPESAFE_API_KEY")
        if not api_key:
            raise ValueError("Set TYPESAFE_API_KEY before evaluating Jev.")
        if not re.fullmatch(r"jev-\d+\.\d+\.\d+", model):
            raise ValueError("Pass a versioned Jev model ID such as jev-1.14.0.")
        self._model = model
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self._connection = http.client.HTTPSConnection("api.typesafe.ai", timeout=60)

    def predict(self, prompt: str, choices: list[str]) -> Prediction:
        return self.predict_batch([(prompt, choices)])[0]

    def predict_batch(self, requests: list[tuple[str, list[str]]]) -> list[Prediction]:
        questions = {f"decision_{i}": choice_question(prompt, choices)
                     for i, (prompt, choices) in enumerate(requests)}
        payload = json.dumps({"model": self._model, "state": "", "questions": questions}).encode()
        result = self._request(payload)
        if result.get("model") != self._model:
            raise RuntimeError(f"Jev returned a different model version than {self._model}.")
        answers = result["answers"]
        if answers.keys() != questions.keys():
            raise RuntimeError("Jev did not return exactly one answer per question.")
        predictions = []
        for identifier, question in questions.items():
            answer = answers[identifier]
            probabilities = answer["probabilities"]
            if answer["type"] != "choice" or probabilities.keys() != question["criteria"].keys():
                raise RuntimeError(f"Jev returned an unexpected Choice answer for {identifier}.")
            predictions.append(Prediction([probabilities[option] for option in question["criteria"]]))
        return predictions

    def _request(self, payload: bytes) -> dict:
        for attempt in range(5):
            self._connection.request("POST", "/v1/systemone", payload, self._headers)
            response = self._connection.getresponse()
            body = response.read()
            if response.status == 200:
                return json.loads(body)

            is_billing_error = re.search(
                rb"insufficient[_ -]+(?:credits?|balance|funds)|(?:credits?|quota)[_ -]+exhausted|"
                rb"out of credits|no credits|payment required|(?:credit|spend)[_ -]+limit",
                body.lower(),
            )
            if response.status == 402 or is_billing_error:
                raise RuntimeError(f"TypeSafe reported a billing or credit limit (HTTP {response.status}).")
            if response.status not in (429, 529) or attempt == 4:
                raise RuntimeError(f"TypeSafe request failed (HTTP {response.status}).")
            retry_after = response.getheader("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdecimal() else 2 ** attempt
            time.sleep(delay)

    def close(self) -> None:
        self._connection.close()
