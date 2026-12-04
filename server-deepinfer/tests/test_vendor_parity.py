"""Answers that must match DeepSeek's own API field by field (the 12-04 vendor comparison of 1b02675b)."""

import json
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

    def __init__(self) -> None:
        super().__init__(tokenizer=TOKENIZER, token_interval_seconds=0.0)
        self.list_requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest):
        self.list_requests.append(request)
        yield InferenceChunk.ready(
            prompt_usage=PromptUsage(prompt_tokens=request.prompt_tokens, prompt_cache_hit_tokens=0),
            system_fingerprint=request.system_fingerprint,
        )
        text = f"{THINKING}</think>{ANSWER}" if request.starts_in_reasoning else ANSWER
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
    [found] = BodyLocator(json.dumps(map_body).encode()).find("auto")
    assert (found.path, found.line, found.column) == ("thinking.type", 1, 198)


def test_a_value_found_at_two_places_keeps_the_400(backend) -> None:
    """When the unknown value also occurs elsewhere, its place is not known, so the recipe's 400 stands."""
    map_body = {"model": MODEL, "messages": [{"role": "user", "content": "auto"}], "thinking": {"type": "auto"}}
    response = post_raw(backend, "chat_completions", json.dumps(map_body).encode())
    assert response.status_code == 400
    assert response.json()["error"]["code"] is None


def test_body_locator_paths_and_positions() -> None:
    body = '{\n  "a": [1, {"b": "x"}],\n  "c": "y\\u00e9", "d": null\n}'.encode()
    [found_x] = BodyLocator(body).find("x")
    assert (found_x.path, found_x.line, found_x.column) == ("a[1].b", 2, len('  "a": [1, {"b": "x"'))
    [found_y] = BodyLocator(body).find("yé")
    assert (found_y.path, found_y.line, found_y.column) == ("c", 3, len('  "c": "y\\u00e9"'))
    assert BodyLocator(b"{not json").find("x") == []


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
