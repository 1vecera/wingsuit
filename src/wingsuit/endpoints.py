"""Name an OpenAI-compatible chat endpoint by its base address, model and key, as Inkling on Cerebras is one.

Any such endpoint can plan screen work or read intent: a hosted one or a local server. The third one comes from the
environment: WINGSUIT_OPENAI_BASE_URL (such as `http://localhost:8080/v1`), WINGSUIT_OPENAI_MODEL and
WINGSUIT_OPENAI_API_KEY, which may be empty for a local server.
"""

import http.client
import os
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = ["Endpoint", "cerebras", "read_endpoint"]

BASE_VARIABLE, MODEL_VARIABLE, KEY_VARIABLE = "WINGSUIT_OPENAI_BASE_URL", "WINGSUIT_OPENAI_MODEL", "WINGSUIT_OPENAI_API_KEY"


@dataclass(frozen=True, kw_only=True)
class Endpoint:
    """Where chat completions go: `base_url` ends before `/chat/completions`."""

    name: str
    base_url: str
    model: str
    key: str = field(default="", repr=False)
    cerebras: bool = False
    """Cerebras takes `reasoning_effort`, which other endpoints may refuse."""

    @property
    def path(self) -> str:
        """Return the path of the chat completions request."""
        return urllib.parse.urlsplit(self.base_url).path.rstrip("/") + "/chat/completions"

    def connect(self, timeout: float = 60) -> http.client.HTTPConnection:
        """Open a connection, encrypted unless the address is plain http, as a local server's may be."""
        parts = urllib.parse.urlsplit(self.base_url)
        kind = http.client.HTTPConnection if parts.scheme == "http" else http.client.HTTPSConnection
        connection = kind(parts.hostname or "", parts.port, timeout=timeout)
        connection.connect()
        return connection

    def headers(self) -> dict[str, str]:
        """Return the request headers, with the key when there is one."""
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        return headers


def cerebras(key: str | None = None) -> Endpoint:
    """Return Inkling 2 Small on Cerebras, with `key` or else CEREBRAS_API_KEY."""
    return Endpoint(
        name="inkling",
        base_url="https://api.cerebras.ai/v1",
        model="inkling-2-small",
        key=key or os.environ["CEREBRAS_API_KEY"],
        cerebras=True,
    )




def read_endpoint(environment: Mapping[str, str] | None = None) -> Endpoint | None:
    """Return the OpenAI-compatible endpoint the environment names, or None when it names none.

    Raise ValueError when it names an address but no model.
    """
    environment = os.environ if environment is None else environment
    base_url = environment.get(BASE_VARIABLE, "")
    if not base_url:
        return None
    if not environment.get(MODEL_VARIABLE):
        raise ValueError(f"{BASE_VARIABLE} is set, so {MODEL_VARIABLE} must name the model")
    return Endpoint(
        name=environment[MODEL_VARIABLE], base_url=base_url, model=environment[MODEL_VARIABLE], key=environment.get(KEY_VARIABLE, "")
    )
