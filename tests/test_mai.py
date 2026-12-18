"""MAI-Transcribe-2's events become the same partial and committed words as Scribe's, and a cut never ends a request."""

from types import SimpleNamespace

import pytest

from wingsuit import mai, voice
from wingsuit.mai import Mai, language_of, read_azure_key


def make_mai(monkeypatch, *, language="en"):
    """Return a `Mai` that opens no session, and the list of what it reported."""
    heard = []
    monkeypatch.setattr(mai.threading, "Thread", lambda **kwargs: type("T", (), {"start": lambda self: None})())
    return Mai("key", on_heard=heard.append, language=language), heard


def said(text, *, reason="RecognizedSpeech"):
    return SimpleNamespace(result=SimpleNamespace(text=text, reason=SimpleNamespace(name=reason)))


def test_the_services_phrases_become_partial_and_committed_words_stretch_by_stretch(monkeypatch):
    service, heard = make_mai(monkeypatch)
    service._on_recognizing(said("Open"))
    service._on_recognizing(said(" "))
    service._on_recognizing(said("Open the terminal."))
    service._on_recognized(said("Open the terminal."))
    service._on_recognizing(said("And type"))
    service._on_recognized(said("And type ls."))
    assert [(h.text, h.final, h.segment) for h in heard] == [
        ("Open", False, 0),
        ("Open the terminal.", False, 0),
        ("Open the terminal.", True, 0),
        ("And type", False, 1),
        ("And type ls.", True, 1),
    ]


def test_a_stretch_the_service_heard_as_nothing_takes_back_its_partial_words_and_otherwise_says_nothing(monkeypatch):
    service, heard = make_mai(monkeypatch)
    service._on_recognized(said("", reason="NoMatch"))
    assert heard == [], "silence the service found nothing in is not a stretch"
    service._on_recognizing(said("Mm-hmm."))
    service._on_recognized(said("", reason="NoMatch"))
    service._on_recognizing(said("Open"))
    assert [(h.text, h.final, h.segment) for h in heard] == [("Mm-hmm.", False, 0), ("", True, 0), ("Open", False, 1)]


def test_a_session_that_fails_mid_stretch_commits_the_words_so_far_so_that_nothing_waits_for_them(monkeypatch):
    service, heard = make_mai(monkeypatch)
    service._on_recognizing(said("Open the ter"))
    service._commit_pending()
    service._commit_pending()
    service._on_recognizing(said("Switch"))
    assert [(h.text, h.final, h.segment) for h in heard] == [
        ("Open the ter", False, 0),
        ("Open the ter", True, 0),
        ("Switch", False, 1),
    ]


def test_a_cancelled_session_says_why_in_one_line_for_the_record_and_is_opened_again(monkeypatch):
    service, heard = make_mai(monkeypatch)
    service._on_canceled(SimpleNamespace(reason=SimpleNamespace(name="Error"), error_code=SimpleNamespace(name="ConnectionFailure")))
    assert [(h.text, h.segment) for h in heard] == [("(speech recognition: ConnectionFailure)", -1)]
    assert service._failed.is_set()


def test_one_language_goes_to_the_service_as_its_bare_code_and_several_are_left_to_it():
    assert [language_of(codes) for codes in ("en", "cs", "en-US", "cs,en", "")] == ["en", "cs", "en", "", ""]


def test_the_key_comes_from_wingsuits_own_name_first_then_the_speech_studio_name(monkeypatch):
    for name in mai.KEY_NAMES:
        monkeypatch.delenv(name, raising=False)
    assert read_azure_key() == ""
    monkeypatch.setenv("SPEECH_STUDIO_KEY", " studio ")
    assert read_azure_key() == "studio"
    monkeypatch.setenv("AZURE_SPEECH_KEY", "own")
    assert read_azure_key() == "own"


@pytest.fixture
def keys(monkeypatch):
    def set_keys(*, azure="", eleven=""):
        monkeypatch.setattr(voice, "read_azure_key", lambda: azure)
        monkeypatch.setattr(voice, "read_key", lambda: eleven)

    return set_keys


def test_the_default_is_scribe_with_an_elevenlabs_key_and_mai_when_only_the_azure_key_is_there(keys):
    keys(azure="a", eleven="e")
    assert voice.pick_speech(None) == (voice.DEFAULT_SPEECH, "e", "")
    assert voice.DEFAULT_SPEECH == "scribe_v3_live"
    keys(azure="a")
    model, key, note = voice.pick_speech(None)
    assert (model, key) == ("mai-transcribe-2-streaming", "a") and "MAI" in note
    keys()
    model, key, note = voice.pick_speech(None)
    assert key == "" and "AZURE_SPEECH_KEY" in note and "ELEVENLABS_API_KEY" in note


def test_a_named_model_never_falls_back_to_the_other(keys):
    keys(azure="a")
    assert voice.pick_speech("scribe_v3_live") == ("scribe_v3_live", "", voice.NO_SCRIBE_KEY)
    keys(eleven="e")
    assert voice.pick_speech("mai-transcribe-2-streaming") == ("mai-transcribe-2-streaming", "", voice.NO_AZURE_KEY)
    assert voice.pick_speech("scribe_v2_realtime") == ("scribe_v2_realtime", "e", "")
