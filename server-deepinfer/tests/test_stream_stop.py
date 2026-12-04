"""A stop sequence met inside one engine step ends a stream as a stop.

The DeepInfer backend hands over every token of an engine step in one chunk, and a stream pushes them to the stream
processor one at a time (`Service._push`). Once a stop sequence finishes the processor, the step's later tokens are
not the answer's: pushing them raised "stream processor has finished", and the stream ended with an error after its
text (seen on the B300 on 4 December 2026: Chat `stop` streamed, and every Messages `stop_sequences`, which the
Gateway always streams)."""

import json
import pytest
from deepinfer_server.backend import MockBackend
from deepseek_recipe import InferenceChunk
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import TOKENIZER
from test_guards import make_client


class StepBackend(MockBackend):
    """The mock, its whole answer in one chunk, as one engine step of the DeepInfer backend."""

    async def generate(self, request):
        list_ids = []
        async for chunk in super().generate(request):
            if chunk.kind == "tokens":
                list_ids.extend(chunk.token_ids)
                continue
            if list_ids:
                yield InferenceChunk.tokens(list_ids)
                list_ids = []
            yield chunk


def post(protocol: str, body: dict):
    client = make_client(StepBackend(tokenizer=TOKENIZER, token_interval_seconds=0.0))
    return client.post(MAP_PATHS[protocol], json={"model": MODEL, "max_tokens": 32, **body})


def events(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]


MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("is_stream", [True, False], ids=["stream", "body"])
def test_chat_stop_inside_a_step_ends_as_stop(is_stream: bool) -> None:
    response = post(
        "chat_completions",
        {"messages": MESSAGES, "stop": ["world"], "stream": is_stream, "thinking": {"type": "disabled"}},
    )
    assert response.status_code == 200, response.text
    if not is_stream:
        choice = response.json()["choices"][0]
        assert (choice["message"]["content"], choice["finish_reason"]) == ("Hello ", "stop")
        return
    list_events = events(response.text)
    assert not any("error" in event for event in list_events), response.text
    text = "".join(
        choice["delta"].get("content") or "" for event in list_events for choice in event.get("choices", [])
    )
    finishes = [choice["finish_reason"] for event in list_events for choice in event.get("choices", [])]
    assert text == "Hello "
    assert finishes[-1] == "stop"
    assert response.text.rstrip().endswith("data: [DONE]")


@pytest.mark.parametrize("is_stream", [True, False], ids=["stream", "body"])
def test_messages_stop_sequence_inside_a_step_ends_as_stop_sequence(is_stream: bool) -> None:
    response = post(
        "messages",
        {"messages": MESSAGES, "stop_sequences": ["world"], "stream": is_stream, "thinking": {"type": "disabled"}},
    )
    assert response.status_code == 200, response.text
    if not is_stream:
        body = response.json()
        assert body["content"] == [{"type": "text", "text": "Hello "}]
        assert (body["stop_reason"], body["stop_sequence"]) == ("stop_sequence", "world")
        return
    list_events = events(response.text)
    assert [event["type"] for event in list_events if event["type"] == "error"] == [], response.text
    delta = next(event["delta"] for event in list_events if event["type"] == "message_delta")
    assert (delta["stop_reason"], delta["stop_sequence"]) == ("stop_sequence", "world")
    assert list_events[-1]["type"] == "message_stop"
