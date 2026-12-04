"""A request the backend fails: before the engine takes it, or a body before its end, it gets its own status; once a
stream's headers have gone (with its first frames, when the engine took it), the stream ends with the protocol's own
error (Raven's decisions, 12-04), where it used to end cut off, a 200 with an empty body or a stream without its last
event."""

import json
import pytest
from deepinfer_server.backend import MockBackend
from deepinfer_server.deepinfer_backend import BackendError
from deepinfer_server.service import Service
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import TOKENIZER
from test_guards import make_client

MAP_BODIES = {
    "chat_completions": {"model": MODEL, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]},
    "messages": {"model": MODEL, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]},
    "responses": {"model": MODEL, "max_output_tokens": 8, "input": "hi", "reasoning": {"effort": "none"}},
}


class FailingBackend(MockBackend):
    """The mock, failing with `error` after `num_chunks` chunks (the first being the ready chunk)."""

    def __init__(self, num_chunks: int, error: Exception, token_interval_seconds: float = 0.0) -> None:
        super().__init__(tokenizer=TOKENIZER, token_interval_seconds=token_interval_seconds)
        self._num_chunks = num_chunks
        self._error = error

    async def generate(self, request):
        num_sent = 0
        async for chunk in super().generate(request):
            if num_sent == self._num_chunks:
                raise self._error
            yield chunk
            num_sent += 1
        raise self._error


def post(backend, protocol: str, is_stream: bool, heartbeat_seconds: float = 15.0):
    client = make_client(backend, heartbeat_seconds=heartbeat_seconds)
    return client.post(MAP_PATHS[protocol], json={**MAP_BODIES[protocol], "stream": is_stream})


@pytest.mark.parametrize("is_stream", [False, True], ids=["body", "stream"])
@pytest.mark.parametrize("protocol", list(MAP_BODIES))
@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (BackendError("the engine ended the request: ADD_REFUSED: top_logprobs 30 > 20"), 500, Service.ENGINE_FAILED_MESSAGE),
        (BackendError("prompt rank 0 failed: Traceback"), 500, Service.ENGINE_FAILED_MESSAGE),
        (BackendError("the engine is starting"), 503, Service.ENGINE_STARTING_MESSAGE),
        (RuntimeError("a bug"), 500, Service.ENGINE_FAILED_MESSAGE),
    ],
    ids=["refused", "rank_failed", "starting", "unexpected"],
)
def test_a_request_the_engine_does_not_take_gets_its_status(protocol: str, is_stream: bool, error, status, message) -> None:
    """Refused or failed before the engine took it (no ready chunk): no header has gone, so the status is the
    error's. A refusal is deterministic (sampling limits, a token id out of range), so it is a 500, not a 503 a client
    would retry; only an engine still starting is a 503."""
    response = post(FailingBackend(0, error), protocol, is_stream)
    assert response.status_code == status, response.text
    map_body = response.json()
    if protocol == "messages":
        assert map_body["type"] == "error"
    assert map_body["error"]["message"] == message
    assert "Traceback" not in response.text and "a bug" not in response.text and "top_logprobs" not in response.text


@pytest.mark.parametrize("protocol", list(MAP_BODIES))
def test_a_body_the_engine_fails_after_taking_it_gets_its_status(protocol: str) -> None:
    """A non-streaming body has nothing to send before its end, so a failure after the engine took it is a status."""
    response = post(FailingBackend(1, BackendError("prompt rank 0 failed")), protocol, False)
    assert response.status_code == 500, response.text
    assert response.json()["error"]["message"] == Service.ENGINE_FAILED_MESSAGE


@pytest.mark.parametrize("protocol", list(MAP_BODIES))
def test_a_stream_sends_its_first_frames_once_the_engine_took_it(protocol: str) -> None:
    """As at DeepSeek's API, the headers and the frames without a token (the role chunk, message_start,
    response.created) leave during the prefill, once the engine took the request, before the first token; a failure
    after them is the protocol's error event."""
    response = post(FailingBackend(1, BackendError("prompt rank 0 failed")), protocol, True)
    assert response.status_code == 200, response.text
    list_events = events(response.text)
    assert len(list_events) >= 2
    if protocol == "chat_completions":
        assert '"role":"assistant"' in list_events[0][1]
        assert list_events[-1][1] == "[DONE]"
    elif protocol == "messages":
        assert list_events[0][0] == "message_start"
        assert list_events[-1][0] == "error"
    else:
        assert list_events[0][0] == "response.created"
        assert list_events[-1][0] == "response.failed"


def test_a_failure_after_a_keepalive_ends_a_body_with_the_error_envelope() -> None:
    """A non-streaming body whose headers left with keep-alive newlines ends with the error envelope, which JSON
    parsers read past the newlines."""
    backend = FailingBackend(3, BackendError("prompt rank 0 failed"), token_interval_seconds=0.15)
    response = post(backend, "chat_completions", False, heartbeat_seconds=0.1)
    assert response.status_code == 200
    assert response.text.startswith("\n")
    assert json.loads(response.text)["error"]["message"] == Service.ENGINE_FAILED_MESSAGE


def events(text: str) -> list[tuple[str | None, str]]:
    list_events = []
    for block in text.split("\n\n"):
        lines = [line for line in block.split("\n") if line and not line.startswith(":")]
        if not lines:
            continue
        name = next((line[len("event: "):] for line in lines if line.startswith("event: ")), None)
        data = next((line[len("data: "):] for line in lines if line.startswith("data: ")), "")
        list_events.append((name, data))
    return list_events


def test_a_chat_stream_ends_with_an_error_chunk_and_done() -> None:
    response = post(FailingBackend(3, BackendError("prompt rank 0 failed")), "chat_completions", True)
    assert response.status_code == 200
    list_events = events(response.text)
    assert any('"content"' in data for _, data in list_events[:-2])
    assert json.loads(list_events[-2][1])["error"]["message"] == Service.ENGINE_FAILED_MESSAGE
    assert list_events[-1][1] == "[DONE]"


def test_a_messages_stream_ends_with_an_error_event() -> None:
    response = post(FailingBackend(3, BackendError("the engine ended the request: ADD_REFUSED: rejected")), "messages", True)
    assert response.status_code == 200
    name, data = events(response.text)[-1]
    assert name == "error"
    assert json.loads(data) == {"type": "error", "error": {"type": "api_error", "message": Service.ENGINE_FAILED_MESSAGE}}
    assert all(name != "message_stop" for name, _ in events(response.text))


def test_a_responses_stream_ends_with_response_failed() -> None:
    response = post(FailingBackend(3, BackendError("prompt rank 0 failed")), "responses", True)
    assert response.status_code == 200
    list_events = events(response.text)
    name, data = list_events[-1]
    assert name == "response.failed"
    map_event = json.loads(data)
    map_created = json.loads(list_events[0][1])["response"]
    assert map_event["response"]["id"] == map_created["id"]
    assert map_event["response"]["status"] == "failed"
    assert map_event["response"]["error"] == {"code": "server_error", "message": Service.ENGINE_FAILED_MESSAGE}
    list_sequence = [json.loads(data)["sequence_number"] for _, data in list_events]
    assert list_sequence == list(range(len(list_events)))



def test_a_client_gone_before_the_headers_ends_the_request_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """While the headers wait, a disconnected client ends the engine request at once, not at the keep-alive (N1 of
    1b02675b's review)."""
    import asyncio

    from deepinfer_server import service as service_module

    backend = FailingBackend(10_000, None, token_interval_seconds=5.0)
    closed = []
    original = service_module._Relay.close

    async def record_close(self) -> None:
        closed.append(True)
        await original(self)

    monkeypatch.setattr(service_module._Relay, "close", record_close)

    async def gone(self, request) -> None:
        await asyncio.sleep(0.05)

    monkeypatch.setattr(service_module.Service, "_wait_for_disconnect", gone)
    client = make_client(backend, heartbeat_seconds=30.0)
    import time

    start = time.monotonic()
    response = client.post(MAP_PATHS["chat_completions"], json={**MAP_BODIES["chat_completions"], "stream": False})
    assert time.monotonic() - start < 2.0
    assert response.status_code == 499
    assert closed
