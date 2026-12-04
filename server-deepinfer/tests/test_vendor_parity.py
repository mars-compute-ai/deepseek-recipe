"""Answers that must match DeepSeek's own API field by field (the 12-04 vendor comparison of 1b02675b)."""

import json
import time
import types
from pathlib import Path
import pytest
from deepseek_recipe import InferenceChunk
from deepseek_recipe import InferenceFinishReason
from deepseek_recipe import PromptUsage
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.backend import MockBackend
from deepinfer_server.body_errors import BodyErrors
from deepinfer_server.body_location import BodyLocator
from deepinfer_server.deepinfer_backend import DeepInferBackend
from deepinfer_server.forced_tools import ForcedToolChoice
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import TOKENIZER
from test_guards import make_client

THINKING = "We need answer only number. 17*23 = 391. Need final only."
ANSWER = "391"
QUESTION = "How many positive divisors does 3600 have? Give the number."
DSML = "｜DSML｜"
TOOL_CALL_BLOCK = (
    f'\n\n<{DSML} calls>\n<{DSML} invoke name="get_time">\n'
    f'<{DSML} parameter name="city" string="true">Paris</{DSML} parameter>\n</{DSML} invoke>\n</{DSML} calls>'
)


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
        answer = TOOL_CALL_BLOCK if request.tool_call_grammar is not None else ANSWER
        text = f"{self._thinking}</think>{answer}" if request.starts_in_reasoning else answer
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
    map_body = {"model": MODEL, "messages": [{"role": "user", "content": QUESTION}], "extra": ["auto"] * 50000,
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


def test_an_unknown_chat_role_lists_developer(backend) -> None:
    """An unknown Chat role is refused with DeepSeek's list of roles, which names `developer` after `system`; the
    recipe's own list lacks it because the service reads developer before the recipe does. Messages lists its own
    roles, with `latest_reminder`, which the service carries through itself."""
    body = json.dumps({"model": MODEL, "messages": [{"role": "foo", "content": "x"}]}).encode()
    response = post_raw(backend, "chat_completions", body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["message"] == (
        "Failed to deserialize the JSON body into the target type: messages[0].role: unknown variant `foo`, expected "
        "one of `system`, `developer`, `user`, `assistant`, `tool`, `latest_reminder` at line 1 column "
        f"{body.index(b'\"foo\"') + len(b'\"foo\"')}"
    )
    body = json.dumps({"model": MODEL, "max_tokens": 8, "messages": [{"role": "foo", "content": "x"}]}).encode()
    response = post_raw(backend, "messages", body)
    assert response.status_code == 422, response.text
    assert "expected one of `user`, `assistant`, `system`, `latest_reminder` at" in response.json()["error"]["message"]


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


def function_tool(name: str) -> dict:
    return {"type": "function", "name": name, "description": f"The {name} of a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}


CHAT_TOOLS = [{"type": "function", "function": {k: v for k, v in function_tool(name).items() if k != "type"}}
              for name in ["get_weather", "get_time"]]
RESPONSES_TOOLS = [function_tool(name) for name in ["get_weather", "get_time"]]
MESSAGES_TOOLS = [{"name": tool["name"], "description": tool["description"], "input_schema": tool["parameters"]}
                  for tool in RESPONSES_TOOLS]
WEATHER = "What's the weather in Paris right now?"


@pytest.mark.parametrize(
    ("protocol", "map_body", "list_allowed"),
    [
        ("chat_completions", {"messages": [{"role": "user", "content": WEATHER}], "thinking": {"type": "enabled"},
                              "tools": CHAT_TOOLS, "tool_choice": {"type": "function", "function": {"name": "get_time"}}},
         ["get_time"]),
        ("chat_completions", {"messages": [{"role": "user", "content": WEATHER}], "thinking": {"type": "enabled"},
                              "tools": CHAT_TOOLS, "tool_choice": "required"}, ["get_weather", "get_time"]),
        ("responses", {"input": WEATHER, "reasoning": {"effort": "high"}, "tools": RESPONSES_TOOLS,
                       "tool_choice": {"type": "function", "name": "get_time"}}, ["get_time"]),
        ("responses", {"input": WEATHER, "reasoning": {"effort": "high"}, "tools": RESPONSES_TOOLS,
                       "tool_choice": "required"}, ["get_weather", "get_time"]),
        ("messages", {"messages": [{"role": "user", "content": WEATHER}], "tools": MESSAGES_TOOLS,
                      "tool_choice": {"type": "tool", "name": "get_time"}}, ["get_time"]),
    ],
    ids=["chat-named", "chat-required", "responses-named", "responses-required", "messages-named"],
)
def test_forced_tool_choice_in_thinking_mode_thinks_then_calls(backend, protocol, map_body, list_allowed) -> None:
    """A named or required tool_choice in thinking mode is served (vendor cases 2.7-*-thinking): the prompt is the
    auto prompt over the allowed tools, the model thinks, and after the thinking block a grammar admits only a tool
    call to an allowed tool, which comes back as the protocol's tool call."""
    response = make_client(backend).post(MAP_PATHS[protocol], json={"model": MODEL, "max_tokens": 4096, **map_body})
    assert response.status_code == 200, response.text
    request = backend.list_requests[-1]
    assert request.starts_in_reasoning
    grammar = request.tool_call_grammar
    assert grammar.startswith(f'root ::= "\\n\\n<{DSML} calls>\\n" invokes')
    for name in ["get_weather", "get_time"]:
        assert (f'invoke name=\\"{name}\\"' in grammar) == (name in list_allowed)
    # the prompt is the thinking-mode auto prompt over the allowed tools, as the vendor's prompt token counts show
    map_auto = dict(map_body, tool_choice={"type": "auto"} if protocol == "messages" else "auto")
    if list_allowed == ["get_time"]:
        map_auto["tools"] = [tool for tool in map_body["tools"] if "get_time" in json.dumps(tool)]
    reference = make_client(backend).post(MAP_PATHS[protocol], json={"model": MODEL, "max_tokens": 4096, **map_auto})
    assert reference.status_code == 200, reference.text
    assert request.list_token_ids == backend.list_requests[-1].list_token_ids
    assert backend.list_requests[-1].tool_call_grammar is None
    body = response.json()
    if protocol == "chat_completions":
        choice = body["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["reasoning_content"] == THINKING
        assert [call["function"]["name"] for call in choice["message"]["tool_calls"]] == ["get_time"]
        assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
    elif protocol == "responses":
        assert [item["type"] for item in body["output"]] == ["reasoning", "function_call"]
        assert body["output"][1]["name"] == "get_time"
    else:
        assert [block["type"] for block in body["content"]] == ["thinking", "tool_use"]
        assert body["stop_reason"] == "tool_use"
        assert body["content"][1]["input"] == {"city": "Paris"}
        assert body["usage"]["output_tokens_details"] == {"thinking_tokens": 18}


def test_vendor_prompt_tokens_of_forced_tool_choice(backend) -> None:
    """The vendor's prompt token counts for the 2.7 Chat cases: 299 for get_time named, 348 for required."""
    tools = [{"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
        for name, description in [("get_weather", "Get the current weather for a city."),
                                  ("get_time", "Get the current local time in a city.")]]
    for tool_choice, prompt_tokens in [({"type": "function", "function": {"name": "get_time"}}, 299), ("required", 348)]:
        body = {"model": MODEL, "max_tokens": 4096, "stream": False, "thinking": {"type": "enabled"}, "tools": tools,
                "messages": [{"role": "user", "content": WEATHER}], "tool_choice": tool_choice}
        response = make_client(backend).post(MAP_PATHS["chat_completions"], json=body)
        assert response.status_code == 200, response.text
        assert response.json()["usage"]["prompt_tokens"] == prompt_tokens


def test_messages_any_stays_the_recipes_auto(backend) -> None:
    """The recipe reads Messages `any` as auto in every mode and refuses nothing, so no call is forced."""
    body = {"model": MODEL, "max_tokens": 64, "messages": [{"role": "user", "content": WEATHER}],
            "tools": MESSAGES_TOOLS, "tool_choice": {"type": "any"}}
    response = make_client(backend).post(MAP_PATHS["messages"], json=body)
    assert response.status_code == 200, response.text
    assert backend.list_requests[-1].tool_call_grammar is None


MESSAGES_ANY_BODY = {"model": MODEL, "max_tokens": 64, "thinking": {"type": "disabled"},
                     "messages": [{"role": "user", "content": WEATHER}], "tools": MESSAGES_TOOLS}


def test_messages_any_forces_a_call_outside_thinking_mode(backend) -> None:
    """Messages `any` without thinking: DeepSeek's documents say it "forces a tool call in non-thinking mode". The
    recipe reads it as auto, and the model answered text (self-test case 15.50, 4 December 2026). The prompt stays the
    auto prompt; from the first token a grammar admits only a call to one of the client tools."""
    response = make_client(backend).post(MAP_PATHS["messages"], json={**MESSAGES_ANY_BODY, "tool_choice": {"type": "any"}})
    assert response.status_code == 200, response.text
    request = backend.list_requests[-1]
    assert not request.starts_in_reasoning
    grammar = request.tool_call_grammar
    assert grammar.startswith(f'root ::= "\\n\\n<{DSML} calls>\\n" invokes')
    assert 'invokes ::= invoke ("\\n" invoke)*' in grammar
    for name in ["get_weather", "get_time"]:
        assert f'invoke name=\\"{name}\\"' in grammar
    body = response.json()
    assert [block["type"] for block in body["content"]] == ["tool_use"]
    assert (body["content"][0]["name"], body["stop_reason"]) == ("get_time", "tool_use")
    reference = make_client(backend).post(MAP_PATHS["messages"], json={**MESSAGES_ANY_BODY, "tool_choice": {"type": "auto"}})
    assert reference.status_code == 200, reference.text
    assert request.list_token_ids == backend.list_requests[-1].list_token_ids
    assert backend.list_requests[-1].tool_call_grammar is None


@pytest.mark.parametrize("thinking", [{"type": "disabled"}, {"type": "enabled"}], ids=["thinking_off", "thinking_on"])
@pytest.mark.parametrize("tool_choice", [{"type": "any"}, {"type": "tool", "name": "get_time"}], ids=["any", "tool"])
def test_messages_disable_parallel_tool_use_is_ignored(backend, tool_choice, thinking) -> None:
    """DeepSeek's Anthropic API guide says `disable_parallel_tool_use` "is ignored" for `auto`, `any` and `tool`: with
    it set, a Messages request gets the prompt and the decoding of the same request without it, and a forced call's
    block may hold several calls."""
    body = {"model": MODEL, "max_tokens": 4096, "messages": [{"role": "user", "content": WEATHER}],
            "tools": MESSAGES_TOOLS, "thinking": thinking}
    list_requests = []
    for choice in (tool_choice, {**tool_choice, "disable_parallel_tool_use": True}):
        response = make_client(backend).post(MAP_PATHS["messages"], json={**body, "tool_choice": choice})
        assert response.status_code == 200, response.text
        list_requests.append(backend.list_requests[-1])
    plain, disabled = list_requests
    assert disabled.list_token_ids == plain.list_token_ids
    assert disabled.tool_call_grammar == plain.tool_call_grammar
    if disabled.tool_call_grammar is not None:
        assert 'invokes ::= invoke ("\\n" invoke)*\n' in disabled.tool_call_grammar


def test_messages_any_without_tools_forces_nothing(backend) -> None:
    """No tool to call: `any` stays the recipe's auto."""
    response = make_client(backend).post(
        MAP_PATHS["messages"], json={**MESSAGES_ANY_BODY, "tools": [], "tool_choice": {"type": "any"}}
    )
    assert response.status_code == 200, response.text
    assert backend.list_requests[-1].tool_call_grammar is None



def test_messages_any_stream_calls_a_tool(backend) -> None:
    """The forced call of Messages `any` without thinking, streamed: a `tool_use` block and stop reason, no error."""
    body = {**MESSAGES_ANY_BODY, "stream": True, "tool_choice": {"type": "any"}}
    response = make_client(backend).post(MAP_PATHS["messages"], json=body)
    assert response.status_code == 200, response.text
    assert backend.list_requests[-1].tool_call_grammar is not None
    assert '"type":"tool_use"' in response.text
    assert '"stop_reason":"tool_use"' in response.text
    assert '"type":"error"' not in response.text


def test_messages_any_grammar_reaches_deepinfer_sampling_from_the_first_token(backend) -> None:
    """Without a thinking block the DeepInfer backend decodes under the tool-call grammar from the first token: no
    trigger token."""
    response = make_client(backend).post(MAP_PATHS["messages"], json={**MESSAGES_ANY_BODY, "tool_choice": {"type": "any"}})
    assert response.status_code == 200, response.text
    request = backend.list_requests[-1]
    stand_in = types.SimpleNamespace(**{name: getattr(DeepInferBackend, name) for name in
                                        ("TEMPERATURE_DEFAULT", "TOP_P_DEFAULT", "MAP_SCHEMA_TYPES", "SCHEMA_ANY_JSON")},
                                     _list_thinking_end_ids=[2])
    map_sampling = DeepInferBackend._sampling_arguments(stand_in, request)
    assert map_sampling["so_args"] == {"schema_type": "ebnf", "schema": request.tool_call_grammar}


def test_messages_any_with_a_format_answers_the_call(backend) -> None:
    """Messages `any` without thinking and with output_config.format: the answer is the call, so the request carries
    the grammar and no format constraint of the service's."""
    body = {**MESSAGES_ANY_BODY, "tool_choice": {"type": "any"},
            "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}}
    response = make_client(backend).post(MAP_PATHS["messages"], json=body)
    assert response.status_code == 200, response.text
    request = backend.list_requests[-1]
    assert request.tool_call_grammar is not None
    assert request.output_constraint is None
    assert response.json()["stop_reason"] == "tool_use"


@pytest.mark.parametrize(
    ("map_body", "is_forced"),
    [
        ({"tools": MESSAGES_TOOLS, "tool_choice": {"type": "any"}}, True),
        ({"tools": [{**MESSAGES_TOOLS[0], "type": "custom"}], "tool_choice": {"type": "any"}}, True),
        ({"tools": MESSAGES_TOOLS, "tool_choice": {"type": "auto"}}, False),
        ({"tools": MESSAGES_TOOLS, "tool_choice": {"type": "tool", "name": "get_time"}}, False),
        ({"tools": MESSAGES_TOOLS}, False),
        ({"tools": [*MESSAGES_TOOLS, {"type": "web_search_20250305", "name": "web_search"}],
          "tool_choice": {"type": "any"}}, False),
    ],
    ids=["any", "custom_tool", "auto", "named", "no_choice", "server_tool"],
)
def test_which_messages_bodies_force_any(map_body, is_forced) -> None:
    """Only `any` over client tools alone is forced: a call cannot name a server tool. The body is kept as it came."""
    body = json.dumps({"model": MODEL, "messages": [], **map_body}).encode()
    forced = ForcedToolChoice.from_messages_any(body)
    assert (forced is not None) == is_forced
    if forced is not None:
        assert forced.body == body

def test_responses_required_with_another_kind_of_tool_keeps_the_refusal(backend) -> None:
    """Responses `required` with a tool a forced call could not name: the recipe's 400 stands."""
    tools = [*RESPONSES_TOOLS, {"type": "web_search"}]
    body = {"model": MODEL, "max_output_tokens": 64, "input": WEATHER, "reasoning": {"effort": "high"},
            "tools": tools, "tool_choice": "required"}
    response = make_client(backend).post(MAP_PATHS["responses"], json=body)
    assert response.status_code == 400
    assert not backend.list_requests


def test_forced_tool_grammar_reaches_deepinfer_sampling(backend) -> None:
    """The DeepInfer backend decodes under the tool-call grammar (ebnf) once the thinking block ends."""
    body = {"model": MODEL, "max_tokens": 4096, "messages": [{"role": "user", "content": WEATHER}],
            "thinking": {"type": "enabled"}, "tools": CHAT_TOOLS, "tool_choice": "required"}
    assert make_client(backend).post(MAP_PATHS["chat_completions"], json=body).status_code == 200
    request = backend.list_requests[-1]
    stand_in = types.SimpleNamespace(**{name: getattr(DeepInferBackend, name) for name in
                                        ("TEMPERATURE_DEFAULT", "TOP_P_DEFAULT", "MAP_SCHEMA_TYPES", "SCHEMA_ANY_JSON")},
                                     _list_thinking_end_ids=[2])
    map_sampling = DeepInferBackend._sampling_arguments(stand_in, request)
    assert map_sampling["so_args"] == {"schema_type": "ebnf", "schema": request.tool_call_grammar,
                                       "trigger_token_ids": [2]}


GRAMMAR_TOOLS = [
    {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "n": {"type": "integer"}, "opts": {}, "flag": {"type": "boolean"}},
        "required": ["city"]}}},
    {"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}},
    {"type": "function", "function": {"name": "closed", "parameters": {
        "type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "optional", "parameters": {
        "type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "object"}}}}},
    {"type": "function", "function": {"name": "undeclared", "parameters": {"type": "object", "required": ["q"]}}},
]


def parameter(name: str, is_string: bool, value: str) -> str:
    return f'<{DSML} parameter name="{name}" string="{str(is_string).lower()}">{value}</{DSML} parameter>'


def call_block(name: str, *list_parameters: str) -> str:
    inner = "\n".join(list_parameters)
    return f'\n\n<{DSML} calls>\n<{DSML} invoke name="{name}">\n{inner}\n</{DSML} invoke>\n</{DSML} calls>'


@pytest.mark.parametrize(
    ("text", "is_accepted"),
    [
        (call_block("get_time", parameter("city", True, "Paris")), True),
        (call_block("get_time", parameter("city", True, "<b>Paris</b> <br/> a</")), True),
        (call_block("get_time", parameter("city", True, "a<")), True),
        (call_block("get_time", parameter("city", True, "x"), parameter("n", False, "-12"),
                    parameter("opts", False, '{"a": [1, 2.5e-05, null]}'), parameter("flag", False, "true")), True),
        (call_block("get_time", parameter("city", True, "x"), parameter("opts", True, "hello")), True),
        (call_block("ping"), True),
        (call_block("ping", parameter("q", True, "hi"), parameter("k", False, "[1]")), True),
        (call_block("closed"), True),
        (call_block("optional"), True),
        (call_block("optional", parameter("b", False, '{"html": "<p>x</p> a</ b<</c"}')), True),
        (call_block("optional", parameter("a", True, "x"), parameter("b", False, "{}")), True),
        (call_block("get_time", parameter("city", True, "if a << b and c </ d or e <//f <")), True),
        (call_block("undeclared", parameter("q", False, "[1]")), True),
        (ANSWER, False),
        (call_block("search", parameter("q", True, "x")), False),
        (call_block("get_time", parameter("city", True, "x"), parameter("n", False, "Paris")), False),
        (call_block("get_time", parameter("city", True, "x"), parameter("n", True, "3")), False),
        (call_block("get_time", parameter("n", False, "3")), False),
        (call_block("get_time", parameter("city", True, "x"), parameter("city", True, "y")), False),
        (call_block("get_time", parameter("n", False, "3"), parameter("city", True, "x")), False),
        (call_block("get_time", parameter("city", True, "x"), parameter("flag", False, "yes")), False),
        (call_block("closed", parameter("q", True, "hi")), False),
        (call_block("get_time", parameter("city", True, f"a</{DSML} parameter>b")), False),
        (call_block("get_time", parameter("city", True, "x")).removesuffix(f"\n</{DSML} calls>"), False),
        (call_block("optional").replace(f'">\n\n</{DSML} invoke>', f'">\n</{DSML} invoke>'), False),
        (call_block("optional", parameter("b", False, f'{{"k": "a</{DSML} parameter>"}}')), False),
        (call_block("optional", parameter("b", False, f'{{"k": "a<</{DSML}"}}')), False),
        (call_block("get_time", parameter("city", True, f"a<</{DSML} parameter>b")), False),
        (call_block("get_time", parameter("city", True, f"a</</{DSML} parameter>b")), False),
        (call_block("undeclared"), False),
    ],
    ids=["call", "html_value", "value_ends_in_lt", "typed_values", "untyped_as_text", "no_parameters",
         "any_parameters", "closed_schema_empty", "optional_none", "json_string_with_html", "optional_both", "text_with_lt_and_slashes",
         "required_but_undeclared", "text", "tool_not_allowed", "integer_not_json", "integer_as_text",
         "required_missing", "repeated", "out_of_schema_order", "boolean_not_json", "closed_schema_parameter",
         "value_holds_the_closing_tag", "block_not_closed", "optional_empty_without_line",
         "json_string_holds_the_closing_tag", "json_string_holds_lt_then_the_closing_tag",
         "text_holds_lt_then_the_closing_tag", "text_holds_lt_slash_then_the_closing_tag", "required_undeclared_missing"],
)
def test_tool_grammar_admits_only_well_formed_calls(text: str, is_accepted: bool) -> None:
    """Compiled by xgrammar over the model's vocabulary, as the engine compiles it, and fed the real token ids: the
    encoding's own tool-call block with schema-typed values passes and may end; anything else does not."""
    xgrammar = pytest.importorskip("xgrammar")
    transformers = pytest.importorskip("transformers")
    from test_guards import TOKENIZER_PATH  # noqa: PLC0415

    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER_PATH),
                                                     eos_token="<｜end▁of▁sentence｜>")
    compiler = xgrammar.GrammarCompiler(xgrammar.TokenizerInfo.from_huggingface(tokenizer, vocab_size=len(tokenizer)))
    body = {"model": MODEL, "messages": [], "tools": GRAMMAR_TOOLS, "tool_choice": "required"}
    grammar = compiler.compile_grammar(
        ForcedToolChoice.from_body("chat_completions", json.dumps(body).encode()).grammar()
    )
    matcher = xgrammar.GrammarMatcher(grammar)
    is_matched = all(matcher.accept_token(token_id) for token_id in TOKENIZER.encode(text))
    assert (is_matched and matcher.accept_token(tokenizer.eos_token_id)) == is_accepted


class BlockBackend(ThinkingBackend):
    """The mock, answering with a short thinking block and then a given tool-call block, as a model off the grammar
    could."""

    def __init__(self, block: str) -> None:
        super().__init__()
        self._block = block

    async def generate(self, request: GenerationRequest):
        self.list_requests.append(request)
        yield InferenceChunk.ready(
            prompt_usage=PromptUsage(prompt_tokens=request.prompt_tokens, prompt_cache_hit_tokens=0),
            system_fingerprint=request.system_fingerprint,
        )
        for token_id in TOKENIZER.encode(f"think</think>{self._block}"):
            yield InferenceChunk.tokens([token_id])
        yield InferenceChunk.finish(finish_reason=InferenceFinishReason.Stop)


MAP_FORCED_BODIES = {
    "chat_completions": {"messages": [{"role": "user", "content": WEATHER}], "thinking": {"type": "enabled"},
                         "tools": CHAT_TOOLS, "tool_choice": "required"},
    "responses": {"input": WEATHER, "reasoning": {"effort": "high"}, "tools": RESPONSES_TOOLS,
                  "tool_choice": "required"},
    "messages": {"messages": [{"role": "user", "content": WEATHER}], "tools": MESSAGES_TOOLS,
                 "tool_choice": {"type": "tool", "name": "get_time"}},
}


@pytest.mark.parametrize("is_stream", [False, True], ids=["body", "stream"])
@pytest.mark.parametrize("protocol", list(MAP_FORCED_BODIES))
@pytest.mark.parametrize(
    ("block", "arguments", "map_input"),
    [
        (call_block("get_time"), "{}", {}),
        (call_block("get_time", parameter("city", True, "Paris"), parameter("city", True, "Rome")),
         '{"city": "Paris", "city": "Rome"}', {"city": "Rome"}),
        (call_block("get_time", parameter("city", False, "Paris")), '{"city": Paris}', {}),
    ],
    ids=["required_missing", "repeated", "string_false_not_json"],
)
def test_the_parser_on_a_call_the_grammar_refuses(protocol, is_stream, block, arguments, map_input) -> None:
    """What the recipe's parser makes of a call the grammar no longer lets through, should one reach it: never an error
    or a 500, always a tool call. A missing required parameter gives empty arguments. A repeated name gives Chat and
    Responses `arguments` text with the key twice and Messages the last value. A string="false" value that is not
    JSON gives Chat and Responses `arguments` that are not JSON and Messages no input."""
    body = {"model": MODEL, "max_tokens": 4096, "stream": is_stream, **MAP_FORCED_BODIES[protocol]}
    response = make_client(BlockBackend(block)).post(MAP_PATHS[protocol], json=body)
    assert response.status_code == 200, response.text
    if is_stream:
        assert '"get_time"' in response.text
        assert '"type":"error"' not in response.text
        return
    map_body = response.json()
    if protocol == "chat_completions":
        assert map_body["choices"][0]["finish_reason"] == "tool_calls"
        assert map_body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == arguments
    elif protocol == "responses":
        assert next(item for item in map_body["output"] if item["type"] == "function_call")["arguments"] == arguments
    else:
        assert map_body["stop_reason"] == "tool_use"
        assert next(item for item in map_body["content"] if item["type"] == "tool_use")["input"] == map_input


def test_forced_rewrite_keeps_a_lone_surrogate_escaped() -> None:
    """The rewritten body is ASCII-escaped, so a lone surrogate escape stays one instead of failing to encode."""
    tools = [{"type": "function", "function": {"name": "get_time", "description": "\ud800"}}]
    body = json.dumps({"model": MODEL, "messages": [], "tools": tools, "tool_choice": "required"}).encode()
    forced = ForcedToolChoice.from_body("chat_completions", body)
    assert b"\\ud800" in forced.body


def test_a_forced_call_drops_the_messages_format(backend) -> None:
    """A Messages named tool in thinking mode with output_config.format: the answer is the call, so the request
    carries the grammar and no format constraint."""
    body = {"model": MODEL, "max_tokens": 4096, "messages": [{"role": "user", "content": WEATHER}],
            "tools": MESSAGES_TOOLS, "tool_choice": {"type": "tool", "name": "get_time"},
            "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}}
    response = make_client(backend).post(MAP_PATHS["messages"], json=body)
    assert response.status_code == 200, response.text
    request = backend.list_requests[-1]
    assert request.tool_call_grammar is not None
    assert request.output_constraint is None


VENDOR_TYPE_ERRORS = json.loads((Path(__file__).parent / "data" / "vendor_type_errors.json").read_text())["cases"]
MAP_VENDOR_PROTOCOLS = {"chat": "chat_completions", "messages": "messages", "responses": "responses"}


@pytest.mark.parametrize("case", VENDOR_TYPE_ERRORS, ids=[case["case"] for case in VENDOR_TYPE_ERRORS])
def test_a_body_the_request_type_cannot_read_gets_the_vendors_answer(backend, case: dict) -> None:
    """Each of the vendor's answers to a body of the wrong shape, word for word, path and position included: 422
    `Failed to deserialize the JSON body into the target type: <path>: <serde text> at line L column C`, or for a tag
    given a number the vendor's 400 `Failed to parse the request body as JSON: <path>: expected value at …`. The
    request is the vendor's, sent with the bytes it was sent with; it fails before the model name is read."""
    request = dict(case["request"], model=MODEL) if case.get("served_model") else case.get("request")
    body = case["body"].encode() if "body" in case else json.dumps(request, ensure_ascii=False).encode()
    response = post_raw(backend, MAP_VENDOR_PROTOCOLS[case["protocol"]], body)
    assert response.status_code == case["status"], response.text
    map_error = response.json()["error"]
    assert map_error["message"] == case["message"]
    assert map_error["type"] == "invalid_request_error"
    if case["protocol"] != "messages":
        assert map_error["code"] == "invalid_request_error"
    assert not backend.list_requests


def test_the_error_search_is_bounded(backend) -> None:
    """A body whose error cannot be placed within the parse budget keeps the recipe's 400, quickly."""
    list_messages = [{"role": "user", "content": f"m{index}"} for index in range(5000)]
    list_messages.append({"role": "user", "content": 123})
    body = json.dumps({"model": MODEL, "messages": list_messages}).encode()
    start = time.perf_counter()
    response = post_raw(backend, "chat_completions", body)
    assert response.status_code in (400, 422)
    assert time.perf_counter() - start < 10


def test_a_logit_bias_array_is_ignored(backend) -> None:
    """DeepSeek's API answers a Chat logit_bias given as an array with 200 and ignores it, so does this service."""
    body = {"model": MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": QUESTION}], "logit_bias": [1]}
    response = make_client(backend).post(MAP_PATHS["chat_completions"], json=body)
    assert response.status_code == 200, response.text
    assert backend.list_requests[-1].sampling_adjustments is None


def test_a_body_past_the_search_size_keeps_the_400(backend) -> None:
    """A body over 1 MiB is not searched for its fault: it keeps the recipe's 400 rather than spending seconds."""
    list_messages = [{"role": "user", "content": "x" * 1000} for _ in range(1100)] + [{"role": "user", "content": 123}]
    body = json.dumps({"model": MODEL, "messages": list_messages}).encode()
    assert len(body) > BodyErrors.MAX_SEARCH_BYTES
    response = post_raw(backend, "chat_completions", body)
    assert response.status_code == 400, response.text


@pytest.mark.parametrize(
    ("protocol", "index_repeat", "path"),
    [("chat_completions", 3, "messages[0]"), ("messages", 4, "messages[0].content")],
    ids=["chat", "messages"],
)
def test_the_first_of_two_identical_faults_is_named(backend, protocol: str, index_repeat: int, path: str) -> None:
    """serde stops at the first fault in body order, so the vendor names the first of two identical ones."""
    list_messages = [{"role": "user", "content": 5}]
    list_messages += [{"role": "assistant" if index % 2 else "user", "content": "x"} for index in range(1, index_repeat)]
    list_messages.append({"role": "user", "content": 5})
    body = json.dumps({"model": MODEL, "max_tokens": 8, "messages": list_messages}).encode()
    response = post_raw(backend, protocol, body)
    assert response.status_code == 422, response.text
    message = response.json()["error"]["message"]
    assert message.startswith(f"Failed to deserialize the JSON body into the target type: {path}: ")


def duplicate_body(fields: str) -> bytes:
    return ('{"model": "' + MODEL + '", "messages": [{"role": "user", "content": "hi"}], ' + fields + "}").encode()


@pytest.mark.parametrize(
    "fields",
    [
        '"foo": 1, "foo": 2',
        '"tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "type": "object"}}}]',
        '"response_format": {"type": "json_schema", "json_schema": {"name": "o", "schema": {"type": "object", "type": "object"}}}',
    ],
    ids=["unknown_field", "tool_schema", "response_schema"],
)
def test_a_duplicate_serde_would_not_refuse_is_accepted(backend, fields: str) -> None:
    """serde refuses a known struct field given twice; it ignores unknown fields and keeps the last key of a free-form
    map such as a JSON schema."""
    response = post_raw(backend, "chat_completions", duplicate_body(fields))
    assert response.status_code == 200, response.text


def test_a_duplicate_struct_field_is_named_with_its_object(backend) -> None:
    body = duplicate_body('"thinking": {"type": "disabled", "type": "enabled"}')
    response = post_raw(backend, "chat_completions", body)
    assert response.status_code == 422, response.text
    column = body.rindex(b'"type"') + len(b'"type"')
    assert response.json()["error"]["message"] == (
        f"Failed to deserialize the JSON body into the target type: thinking: duplicate field `type` at line 1 column {column}"
    )


@pytest.mark.parametrize(
    ("fields", "fault"),
    [('"temperature": "x", "seed": 1, "seed": 2', "temperature"), ('"seed": 1, "seed": 2, "temperature": "x"', "duplicate")],
    ids=["type_error_first", "duplicate_first"],
)
def test_the_first_of_a_duplicate_and_a_type_error_is_reported(backend, fields: str, fault: str) -> None:
    """serde meets the faults in body order and stops at the first."""
    response = post_raw(backend, "chat_completions", duplicate_body(fields))
    assert response.status_code == 422, response.text
    message = response.json()["error"]["message"]
    assert ("duplicate field `seed`" in message) == (fault == "duplicate")


VENDOR_DUPLICATES = json.loads((Path(__file__).parent / "data" / "vendor_duplicates.json").read_text())["cases"]


@pytest.mark.parametrize("case", VENDOR_DUPLICATES, ids=[case["case"] for case in VENDOR_DUPLICATES])
def test_a_duplicate_key_gets_the_vendors_answer(case: dict) -> None:
    """Each of the vendor's answers to a key given twice: 422 `duplicate field` on the objects it checks (the body,
    thinking, stream_options, a tool's function, a Chat message and its tool calls, a Messages message, metadata,
    reasoning), 200 elsewhere."""
    backend = MockBackend(tokenizer=TOKENIZER, token_interval_seconds=0.0, is_serving_sampling_adjustments=True)
    body = case["body"]
    if case["status"] == 200:
        body = body.replace('"deepseek-flash"', json.dumps(MODEL))
    response = post_raw(backend, MAP_VENDOR_PROTOCOLS[case["protocol"]], body.encode())
    assert response.status_code == case["status"], response.text
    if case["message"] is not None:
        assert response.json()["error"]["message"] == case["message"]


@pytest.mark.parametrize(
    ("protocol", "body", "message"),
    [
        ("chat", '{"model":"M","messages":[{"role":"user","content":"a","content":"b"}],"messages":{}}',
         "messages[0]: duplicate field `content` at line 1 column 95"),
        ("chat", '{"model":"M","messages":[{"role":"user","content":"a","content":"b"}],"messages":5}',
         "messages[0]: duplicate field `content` at line 1 column 95"),
        ("chat", '{"model":"M","messages":[{"role":"user","content":"a"}],"thinking":{"type":"disabled","type":"enabled"},"thinking":5}',
         "thinking: duplicate field `type` at line 1 column 118"),
        ("messages", '{"model":"M","max_tokens":5,"messages":[{"role":"user","content":"a","content":"b"}],"messages":{}}',
         "messages[0]: duplicate field `content` at line 1 column 104"),
        ("messages", '{"model":"M","max_tokens":5,"messages":[{"role":"user","content":"a"}],"metadata":{"user_id":"a","user_id":"b"},"metadata":[]}',
         "metadata: duplicate field `user_id` at line 1 column 132"),
        ("responses", '{"model":"M","input":"a","reasoning":{"effort":"low","effort":"low"},"reasoning":7}',
         "reasoning: duplicate field `effort` at line 1 column 87"),
    ],
)
def test_a_key_given_twice_in_two_shapes_stops_at_the_first_copy(protocol: str, body: str, message: str) -> None:
    """serde stops at the duplicate inside the first copy of a key given twice, whatever shape the later copy has: its
    422, never the later copy's error or a 500 (f6a73b47's review of #28)."""
    # the columns count the served model's name, as each body is sent
    body = body.replace('"M"', json.dumps(MODEL))
    response = post_raw(ThinkingBackend(), MAP_VENDOR_PROTOCOLS[protocol], body.encode())
    assert response.status_code == 422, response.text
    assert response.json()["error"]["message"] == f"Failed to deserialize the JSON body into the target type: {message}"


def test_a_duplicate_in_a_body_over_the_search_cap_is_not_searched() -> None:
    """Like a fault's search, a duplicate's stops at 1 MiB, so a large body is not walked key by key; it is read with
    the last value of each key, as before."""
    body = '{"model":%s,"messages":[%s{"role":"user","content":"a","content":"b"}]}' % (
        json.dumps(MODEL), '{"role":"user","content":"x"},' * 40000)
    assert len(body) > BodyErrors.MAX_SEARCH_BYTES
    assert post_raw(ThinkingBackend(), MAP_VENDOR_PROTOCOLS["chat"], body.encode()).status_code == 200
