"""An OpenAI-compatible endpoint is named by the environment and plans or reads intent like Inkling."""

import json

import pytest

from wingsuit.endpoints import cerebras, read_endpoint
from wingsuit.inkling import Inkling


def test_the_environment_names_a_third_endpoint():
    endpoint = read_endpoint(
        {"WINGSUIT_OPENAI_BASE_URL": "http://localhost:8080/v1", "WINGSUIT_OPENAI_MODEL": "qwen3-vl", "WINGSUIT_OPENAI_API_KEY": ""}
    )
    assert (endpoint.path, endpoint.model, endpoint.headers()) == (
        "/v1/chat/completions",
        "qwen3-vl",
        {"Content-Type": "application/json"},
    ), "a local server needs no key"
    assert read_endpoint({}) is None
    with pytest.raises(ValueError, match="WINGSUIT_OPENAI_MODEL"):
        read_endpoint({"WINGSUIT_OPENAI_BASE_URL": "https://example.org/v1"})


class FakeConnection:
    def __init__(self) -> None:
        self.sent: list[tuple[str, dict, dict]] = []

    def request(self, method, path, body, headers):
        self.sent.append((path, json.loads(body), headers))

    def getresponse(self):
        class Response:
            status = 200

            def __iter__(self):
                piece = json.dumps({"choices": [{"delta": {"content": '{"actions": [{"action": "look"}]}'}}]})
                return iter([f"data: {piece}".encode()])

        return Response()


def test_a_planner_on_another_endpoint_sends_no_cerebras_only_field(monkeypatch):
    endpoint = read_endpoint({"WINGSUIT_OPENAI_BASE_URL": "https://example.org/api/v1", "WINGSUIT_OPENAI_MODEL": "m"})
    connection = FakeConnection()
    monkeypatch.setattr(type(endpoint), "connect", lambda self, timeout=60: connection)
    assert list(Inkling((100, 100), endpoint=endpoint).lines("Task: x", b"jpeg")) == ["look"]
    path, body, _ = connection.sent[0]
    assert (path, body["model"], "reasoning_effort" in body) == ("/api/v1/chat/completions", "m", False)
    assert cerebras("key").cerebras and cerebras("key").headers()["Authorization"] == "Bearer key"
