"""Answers that must match DeepSeek's own API field by field (the 12-04 vendor comparison of 1b02675b)."""

import json
import time
import pytest
from deepseek_recipe import InferenceChunk
from deepseek_recipe import InferenceFinishReason
from deepseek_recipe import PromptUsage
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.backend import MockBackend
from deepinfer_server.body_location import BodyLocator
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import TOKENIZER
from test_guards import make_client

THINKING = "We need answer only number. 17*23 = 391. Need final only."
ANSWER = "391"
QUESTION = "How many positive divisors does 3600 have? Give the number."


class ThinkingBackend(MockBackend):
    """The mock, answering a thinking-mode request with a thinking text before the answer, and keeping requests."""

    def __init__(self, thinking: str = THINKING) -> None:
        super().__init__(tokenizer=TOKENIZER, token_interval_seconds=0.0)
        self.list_requests: list[GenerationRequest] = []
        self._thinking = thinking

    async def generate(self, request: GenerationRequest):
        self.list_requests.append(request)
        yield InferenceChunk.ready(
            prompt_usage=PromptUsage(prompt_tokens=request.prompt_tokens, prompt_cache_hit_tokens=0),
            system_fingerprint=request.system_fingerprint,
        )
        text = f"{self._thinking}</think>{ANSWER}" if request.starts_in_reasoning else ANSWER
        for token_id in TOKENIZER.encode(text):
            yield InferenceChunk.tokens([token_id])
        yield InferenceChunk.finish(finish_reason=InferenceFinishReason.Stop)


@pytest.fixture
def backend() -> ThinkingBackend:
    return ThinkingBackend()


def post_raw(backend, protocol: str, body: bytes):
    return make_client(backend).post(MAP_PATHS[protocol], content=body, headers={"content-type": "application/json"})


@pytest.mark.parametrize("protocol", ["chat_completions", "messages"])
def test_unknown_thinking_type_is_a_422_naming_its_place(backend, protocol: str) -> None:
    """thinking.type "auto": DeepSeek's API answers 422 with the deserializer's message, the value's path and the
    position just after it; Chat carries code invalid_request_error (vendor case 2.3-*-thinking-auto)."""
    map_body = {"model": MODEL, "messages": [{"role": "user", "content": QUESTION}], "max_tokens": 4096,
                "stream": False, "thinking": {"type": "auto"}}
    body = json.dumps(map_body).encode()
    column = body.index(b'"auto"') + len(b'"auto"')
    response = post_raw(backend, protocol, body)
    assert response.status_code == 422, response.text
    message = (
        "Failed to deserialize the JSON body into the target type: thinking.type: unknown variant `auto`, "
        f"expected one of `adaptive`, `enabled`, `disabled` at line 1 column {column}"
    )
    if protocol == "messages":
        assert response.json() == {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    else:
        assert response.json() == {
            "error": {"message": message, "type": "invalid_request_error", "param": None, "code": "invalid_request_error"}
        }
    assert not backend.list_requests


def test_the_vendor_column_of_its_own_body(backend) -> None:
    """The vendor's own body (model deepseek-flash) put the error at column 198."""
    map_body = {"model": "deepseek-flash", "messages": [{"role": "user", "content": QUESTION}], "max_tokens": 4096,
                "stream": False, "thinking": {"type": "auto"}}
    [found] = BodyLocator(json.dumps(map_body).encode()).find("auto", 9)
    assert (found.path, found.line, found.column) == ("thinking.type", 1, 198)


def test_an_unknown_value_also_in_the_text_is_found_at_its_field(backend) -> None:
    """The unknown value also appears as message text: the 422 still names thinking.type."""
    map_body = {"model": MODEL, "messages": [{"role": "user", "content": "auto"}], "thinking": {"type": "auto"}}
    response = post_raw(backend, "chat_completions", json.dumps(map_body).encode())
    assert response.status_code == 422, response.text
    assert "thinking.type: unknown variant `auto`" in response.json()["error"]["message"]


def test_body_locator_paths_and_positions() -> None:
    body = '{\n  "a": [1, {"b": "x"}],\n  "c": "y\\u00e9", "d": null\n}'.encode()
    [found_x] = BodyLocator(body).find("x", 9)
    assert (found_x.path, found_x.line, found_x.column) == ("a[1].b", 2, len('  "a": [1, {"b": "x"'))
    [found_y] = BodyLocator(body).find("yé", 9)
    assert (found_y.path, found_y.line, found_y.column) == ("c", 3, len('  "c": "y\\u00e9"'))
    assert BodyLocator(b"{not json").find("x", 9) == []


@pytest.mark.parametrize(
    "map_thinking",
    [{"output_config": {"effort": "medium"}}, {}, {"thinking": {"type": "enabled", "budget_tokens": 1024}}],
    ids=["effort", "default", "enabled"],
)
def test_messages_thinking_usage_counts_thinking_tokens(backend, map_thinking: dict) -> None:
    """In thinking mode, Messages usage carries output_tokens_details.thinking_tokens: the thinking text's tokens
    (vendor case 2.3-messages-effort-alias-medium: this text is 18 tokens there and here)."""
    body = {"model": MODEL, "max_tokens": 4096, "messages": [{"role": "user", "content": QUESTION}], **map_thinking}
    response = make_client(backend).post(MAP_PATHS["messages"], json=body)
    assert response.status_code == 200, response.text
    usage = response.json()["usage"]
    assert usage["output_tokens_details"] == {"thinking_tokens": 18}
    assert list(usage) == ["input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens",
                           "service_tier", "output_tokens_details"]


def test_messages_usage_without_thinking_has_no_details(backend) -> None:
    body = {"model": MODEL, "max_tokens": 64, "messages": [{"role": "user", "content": QUESTION}],
            "thinking": {"type": "disabled"}}
    response = make_client(backend).post(MAP_PATHS["messages"], json=body)
    assert response.status_code == 200, response.text
    assert "output_tokens_details" not in response.json()["usage"]


THINKING_MIXED = "先算 17*23：\n```python\nprint(17 * 23)  # 391\n```\n所以答案是 391。"


@pytest.mark.parametrize("thinking", [THINKING, THINKING_MIXED], ids=["english", "chinese_and_code"])
def test_messages_stream_reports_the_same_thinking_tokens(thinking: str) -> None:
    """A streamed Messages answer in thinking mode ends with a message_delta whose usage carries thinking_tokens, the
    count of the same answer as one body; message_start has none (vendor 2.5-messages-stream-thinking, 12-04 01:05Z).
    The count follows the tokenizer, not one string."""
    body = {"model": MODEL, "max_tokens": 4096, "messages": [{"role": "user", "content": QUESTION}]}
    whole = make_client(ThinkingBackend(thinking)).post(MAP_PATHS["messages"], json=body)
    assert whole.status_code == 200, whole.text
    expected = {"thinking_tokens": len(TOKENIZER.encode(thinking))}
    assert whole.json()["usage"]["output_tokens_details"] == expected
    streamed = make_client(ThinkingBackend(thinking)).post(MAP_PATHS["messages"], json={**body, "stream": True})
    assert streamed.status_code == 200, streamed.text
    list_events = [json.loads(line[len("data: "):]) for line in streamed.text.splitlines() if line.startswith("data: ")]
    map_by_type = {event["type"]: event for event in list_events}
    assert "output_tokens_details" not in map_by_type["message_start"]["message"]["usage"]
    usage = map_by_type["message_delta"]["usage"]
    assert usage["output_tokens_details"] == expected
    assert list(usage)[-1] == "output_tokens_details"


def test_messages_stream_without_thinking_has_no_details(backend) -> None:
    body = {"model": MODEL, "max_tokens": 64, "stream": True, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": QUESTION}]}
    response = make_client(backend).post(MAP_PATHS["messages"], json=body)
    assert response.status_code == 200, response.text
    assert "output_tokens_details" not in response.text


def test_the_auto_at_fault_is_found_beside_another_auto(backend) -> None:
    """`tool_choice` "auto" beside `thinking.type` "auto": the 422 names thinking.type and its own position."""
    map_body = {"model": MODEL, "messages": [{"role": "user", "content": QUESTION}], "tool_choice": "auto",
                "tools": [{"type": "function", "function": {"name": "get_time"}}], "thinking": {"type": "auto"}}
    body = json.dumps(map_body).encode()
    response = post_raw(backend, "chat_completions", body)
    assert response.status_code == 422, response.text
    message = response.json()["error"]["message"]
    column = body.rindex(b'"auto"') + len(b'"auto"')
    assert message.endswith(f"thinking.type: unknown variant `auto`, expected one of `adaptive`, `enabled`, "
                            f"`disabled` at line 1 column {column}")


def test_a_large_body_is_located_in_linear_time(backend) -> None:
    """A 1.2 MB Chat body with one bad field is answered with its 422 in well under a second of locating, not the
    quadratic tens of seconds a per-string position would cost."""
    list_messages = [{"role": "user", "content": f"message {index}"} for index in range(40000)]
    map_body = {"model": MODEL, "messages": list_messages, "thinking": {"type": "zzz"}}
    body = json.dumps(map_body).encode()
    assert len(body) > 1_200_000
    start = time.perf_counter()
    found = BodyLocator(body).find("zzz", 9)
    assert time.perf_counter() - start < 2.0
    assert [(item.path, item.column) for item in found] == [("thinking.type", body.index(b'"zzz"') + len(b'"zzz"'))]
    response = post_raw(backend, "chat_completions", body)
    assert response.status_code == 422, response.text


def test_a_body_full_of_matches_is_refused_in_linear_time(backend) -> None:
    """50 000 occurrences of the unknown value: the walk stops at 9, past the cap of 8, and the recipe's 400 stands
    at once instead of a position computed from the start for every match."""
    map_body = {"model": MODEL, "messages": [{"role": "user", "content": ["auto"] * 50000}],
                "thinking": {"type": "auto"}}
    body = json.dumps(map_body).encode()
    start = time.perf_counter()
    assert len(BodyLocator(body).find("auto", 9)) == 9
    response = post_raw(backend, "chat_completions", body)
    assert time.perf_counter() - start < 2.0
    assert response.status_code == 400, response.text


def test_too_many_candidates_keep_the_400(backend) -> None:
    """Past 8 occurrences of the unknown value, none is re-parsed and the recipe's 400 stands."""
    list_messages = [{"role": "user", "content": "auto"} for _ in range(9)]
    map_body = {"model": MODEL, "messages": list_messages, "thinking": {"type": "auto"}}
    response = post_raw(backend, "chat_completions", json.dumps(map_body).encode())
    assert response.status_code == 400, response.text


def test_the_position_is_that_of_the_body_sent(backend) -> None:
    """A Chat body with a developer message is rewritten for the recipe, but the 422 counts in the client's bytes."""
    body = (b'{"model": "' + MODEL.encode() + b'", "messages": [{"role":"developer","content":"x"},'
            b'{"role":"user","content":"y"}], "thinking": {"type":"auto"}}')
    response = post_raw(backend, "chat_completions", body)
    assert response.status_code == 422, response.text
    column = body.index(b'"auto"') + len(b'"auto"')
    assert response.json()["error"]["message"].endswith(f"at line 1 column {column}")


@pytest.mark.parametrize(
    "body",
    [
        b'{"model":"m","messages":[],"thinking":{"type":"auto"},"x":' + b"[" * 100000 + b"]" * 100000 + b"}",
        b'{"model":"m","messages":[],"thinking":{"type":"auto"},"x":"\xff"}',
        b'{"model":"m","messages":[{"role":"developer","content":"x"}],"x":' + b"[" * 100000 + b"]" * 100000 + b"}",
        b'{"model":"m","messages":[{"role":"developer","content":"\\ud800"},{"role":"user","content":"hi"}]}',
    ],
    ids=["deep_nesting", "invalid_utf8", "developer_deep_nesting", "developer_lone_surrogate"],
)
def test_a_body_the_locator_cannot_read_keeps_a_4xx(backend, body: bytes) -> None:
    response = post_raw(backend, "chat_completions", body)
    assert 400 <= response.status_code < 500, response.text
    assert not backend.list_requests


def test_chat_developer_message_after_user_turns(backend) -> None:
    """A developer message later in the conversation is a mid-conversation system message, which V4.1 renders."""
    list_messages = [{"role": "user", "content": "a"}, {"role": "developer", "content": "Be brief."},
                     {"role": "user", "content": "b"}]
    response = make_client(backend).post(MAP_PATHS["chat_completions"],
                                         json={"model": MODEL, "max_tokens": 16, "messages": list_messages})
    assert response.status_code == 200, response.text


def test_chat_system_and_developer_messages_are_two_system_messages(backend) -> None:
    list_token_ids = []
    for role in ["system", "developer"]:
        list_messages = [{"role": "system", "content": "You are terse."}, {"role": role, "content": "Answer in French."},
                         {"role": "user", "content": "Hi"}]
        response = make_client(backend).post(MAP_PATHS["chat_completions"],
                                             json={"model": MODEL, "max_tokens": 16, "messages": list_messages})
        assert response.status_code == 200, response.text
        list_token_ids.append(backend.list_requests[-1].list_token_ids)
    assert list_token_ids[0] == list_token_ids[1]


def test_chat_developer_message_is_a_system_message(backend) -> None:
    """Chat `developer` is read as `system`, as DeepSeek's API does (vendor case 2.9-chat-developer-role)."""
    list_token_ids = []
    for role in ["system", "developer"]:
        body = {"model": MODEL, "max_tokens": 64, "thinking": {"type": "disabled"},
                "messages": [{"role": role, "content": "Answer in one word."}, {"role": "user", "content": "Hi"}]}
        response = make_client(backend).post(MAP_PATHS["chat_completions"], json=body)
        assert response.status_code == 200, response.text
        list_token_ids.append(backend.list_requests[-1].list_token_ids)
    assert list_token_ids[0] == list_token_ids[1]
