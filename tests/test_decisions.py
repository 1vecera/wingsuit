"""The Decisions API client sends the documented request over one connection and reads its typed answers back."""

import json
import subprocess

import pytest

from wingsuit import decisions
from wingsuit.decisions import DecisionError, GeminiDecisions, choice, find_key, text_block, yes_no


class FakeResponse:
    def __init__(self, status: int, body: dict) -> None:
        self.status, self._body = status, json.dumps(body).encode()

    def read(self) -> bytes:
        return self._body


class FakeConnection:
    made = 0

    def __init__(self, host, *, timeout, context) -> None:
        FakeConnection.made += 1
        self.host, self.sent, self.closed = host, [], False

    def request(self, method, path, body, headers) -> None:
        self.sent.append((method, path, json.loads(body), headers))

    def getresponse(self):
        return FakeConnection.response

    def close(self) -> None:
        self.closed = True


ANSWER = {
    "answers": {
        "finished": {"type": "noul", "noul": 0.93, "confidence": 0.93},
        "kind": {"type": "choice", "choice": "search", "probabilities": {"search": 0.8, "type": 0.2}, "confidence": 0.8},
    },
    "usage": {
        "total_input_tokens": 2300,
        "input_tokens_by_modality": [{"modality": "text", "tokens": 2252}, {"modality": "audio", "tokens": 48}],
        "total_output_tokens": 0,
    },
}


@pytest.fixture
def connection(monkeypatch):
    FakeConnection.made, FakeConnection.response = 0, FakeResponse(200, ANSWER)
    monkeypatch.setattr(decisions.http.client, "HTTPSConnection", FakeConnection)
    return FakeConnection


def test_a_request_is_the_documented_body_and_its_answers_come_back_typed(connection):
    model = GeminiDecisions("secret")
    questions = {"finished": yes_no("Done?", yes="all said", no="more"), "kind": choice("What?", {"search": "", "type": ""})}
    decided = model.decide([text_block("Search for flights")], questions)
    model.decide([text_block("again")], questions)
    assert connection.made == 1, "one kept-open connection"
    assert decided.answers["finished"].yes == 0.93 and decided.answers["kind"].value == "search"
    assert decided.answers["kind"].ranked()[0] == ("search", 0.8)
    assert (decided.tokens, decided.audio_tokens) == (2300, 48)


def test_the_body_and_headers_follow_the_api(monkeypatch):
    sent = []

    class Recording(FakeConnection):
        def request(self, method, path, body, headers):
            sent.append((method, path, json.loads(body), headers))

    FakeConnection.response = FakeResponse(200, ANSWER)
    monkeypatch.setattr(decisions.http.client, "HTTPSConnection", Recording)
    GeminiDecisions("secret").decide([text_block("x")], {"finished": yes_no("Done?")})
    method, path, body, headers = sent[0]
    assert (method, path, body["model"]) == ("POST", "/v1beta/decisions", "gemini-decision-2")
    assert body["questions"]["finished"] == {"type": "noul", "instructions": "Done?"}
    assert headers["x-goog-api-key"] == "secret"


def test_a_refused_key_and_a_rate_limit_are_told_in_one_line(connection):
    connection.response = FakeResponse(403, {"error": {"message": "API key not valid."}})
    with pytest.raises(DecisionError, match="refused the Gemini key"):
        GeminiDecisions("bad").decide([text_block("x")], {"q": yes_no("?")})
    connection.response = FakeResponse(429, {"error": {"message": "Quota exceeded"}})
    with pytest.raises(DecisionError, match="rate limit"):
        GeminiDecisions("key").decide([text_block("x")], {"q": yes_no("?")})


def test_no_network_is_told_in_one_line(monkeypatch):
    class Offline(FakeConnection):
        def request(self, *args):
            raise OSError("Network is unreachable")

    monkeypatch.setattr(decisions.http.client, "HTTPSConnection", Offline)
    with pytest.raises(DecisionError, match="cannot reach generativelanguage.googleapis.com"):
        GeminiDecisions("key").decide([text_block("x")], {"q": yes_no("?")})


def test_the_key_comes_from_the_environment_then_from_1password_when_a_reference_is_set(monkeypatch):
    never = lambda *a, **k: pytest.fail("op is not asked")
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    monkeypatch.setenv(decisions.KEY_REFERENCE, "op://vault/item/field")
    assert find_key(run=never) == ("from-env", "")
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(decisions.shutil, "which", lambda name: "/usr/bin/op")
    asked = []

    def vault(command, **k):
        asked.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="from-vault\n")

    assert find_key(run=vault) == ("from-vault", "")
    assert asked == [["op", "read", "op://vault/item/field"]]
    monkeypatch.delenv(decisions.KEY_REFERENCE)
    assert find_key(run=never) == ("", decisions.NO_KEY), "with no reference nothing is asked"


def test_a_dismissed_1password_prompt_ends_in_one_line_and_is_not_asked_again(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv(decisions.KEY_REFERENCE, "op://vault/item/field")
    monkeypatch.setattr(decisions.shutil, "which", lambda name: "/usr/bin/op")
    calls = []
    said = "[ERROR] 2026/12/16 22:59:35 could not read secret 'op://x': error initializing client: authorization prompt dismissed, please try again"

    def dismissed(command, **k):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1, stdout="", stderr=said + "\n")

    key, line = find_key(run=dismissed)
    assert key == "" and len(calls) == 1
    assert "\n" not in line and line.endswith("(1Password: authorization prompt dismissed, please try again)")

    def slow(command, **k):
        raise subprocess.TimeoutExpired(command, 60)

    assert find_key(run=slow)[1].endswith("(1Password did not answer in 60 s)")


def test_a_timeout_is_not_tried_again_and_tells_no_secret(monkeypatch):
    made = []

    class Slow(FakeConnection):
        def __init__(self, *arguments, **keywords):
            made.append(True)

        def request(self, *arguments):
            raise TimeoutError("timed out")

    monkeypatch.setattr(decisions.http.client, "HTTPSConnection", Slow)
    model = GeminiDecisions("secret")
    model._connection = Slow()
    with pytest.raises(DecisionError, match="did not answer in time") as raised:
        model.decide([text_block("x")], {"q": yes_no("?")})
    assert len(made) == 1 and "secret" not in str(raised.value)


def test_a_key_with_a_line_break_is_refused_before_it_can_reach_an_error_message(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "abc\ndef")
    key, line = find_key(run=lambda *a, **k: pytest.fail("op is not asked"))
    assert key == "" and "abc" not in line and "line breaks" in line
