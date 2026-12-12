"""The customer compatibility cases of 2.3, 2.4, 2.6 and 2.7 that the service decides, on the mock backend."""

import json
import types
import pytest
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.backend import MockBackend
from deepinfer_server.deepinfer_backend import DeepInferBackend
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import TOKENIZER
from test_guards import make_client

TOOLS_RESPONSES = [
    {
        "type": "function",
        "name": "get_time",
        "description": "The local time of a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    }
]
TOOLS_MESSAGES = [
    {
        "name": "get_time",
        "description": "The local time of a city",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    }
]
SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
    "additionalProperties": False,
}


class SpyBackend(MockBackend):
    """The mock, keeping the requests it is handed."""

    def __init__(self) -> None:
        super().__init__(tokenizer=TOKENIZER, token_interval_seconds=0.0)
        self.list_requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest):
        self.list_requests.append(request)
        async for chunk in super().generate(request):
            yield chunk


@pytest.fixture
def spy() -> SpyBackend:
    return SpyBackend()


def post(backend, protocol: str, map_body: dict):
    return make_client(backend).post(MAP_PATHS[protocol], json={"model": MODEL, **map_body})


def sampling_arguments(request: GenerationRequest) -> dict:
    """What the DeepInfer backend hands the engine for `request`."""
    stand_in = types.SimpleNamespace(**{name: getattr(DeepInferBackend, name) for name in
                                        ("TEMPERATURE_DEFAULT", "TOP_P_DEFAULT", "MAP_SCHEMA_TYPES", "SCHEMA_ANY_JSON")},
                                     _list_thinking_end_ids=[2])
    return DeepInferBackend._sampling_arguments(stand_in, request)


def messages_body(**map_extra) -> dict:
    return {"max_tokens": 64, "messages": [{"role": "user", "content": "hi"}], **map_extra}


def anthropic_error(response) -> dict:
    document = response.json()
    assert document["type"] == "error", document
    return document["error"]


# ---- Responses: thinking is switched by reasoning.effort; `thinking` is no Responses field


def test_responses_effort_none_turns_thinking_off(spy: SpyBackend) -> None:
    """compat 2.3-responses-thinking-disabled: the Responses API's own switch works."""
    response = post(spy, "responses", {"input": "hi", "reasoning": {"effort": "none"}})
    assert response.status_code == 200, response.text
    assert spy.list_requests[-1].starts_in_reasoning is False
    assert not [item for item in response.json()["output"] if item["type"] == "reasoning"]


def test_responses_thinking_field_is_ignored_as_unknown(spy: SpyBackend) -> None:
    """`thinking` is a Chat/Messages field; on Responses it is an unknown field, so the default (thinking on) holds.
    The compat run of 09:08Z sent it to Responses, which is why its non-thinking Responses cases ran with thinking."""
    response = post(spy, "responses", {"input": "hi", "thinking": {"type": "disabled"}})
    assert response.status_code == 200, response.text
    assert spy.list_requests[-1].starts_in_reasoning is True


@pytest.mark.parametrize("tool_choice", [{"type": "function", "name": "get_time"}, "required"], ids=["named", "required"])
def test_responses_forced_tool_choice_outside_thinking(spy: SpyBackend, tool_choice) -> None:
    """compat 2.7-responses-choice-named/required: served when thinking is off."""
    body = {"input": "What time is it in Tokyo?", "reasoning": {"effort": "none"}, "tools": TOOLS_RESPONSES,
            "tool_choice": tool_choice}
    response = post(spy, "responses", body)
    assert response.status_code == 200, response.text
    assert spy.list_requests[-1].inference_options.output_constraint.kind in ("tool_call", "tool_call_required")


# ---- Messages: the Anthropic temperature range


@pytest.mark.parametrize("temperature", [1.5, 1.01, 2])
def test_messages_temperature_above_one_is_refused(spy: SpyBackend, temperature) -> None:
    """compat 2.4-messages-temperature-out-of-range."""
    response = post(spy, "messages", messages_body(temperature=temperature, thinking={"type": "disabled"}))
    assert response.status_code == 400, response.text
    assert "[0, 1]" in anthropic_error(response)["message"]
    assert not spy.list_requests


@pytest.mark.parametrize("temperature", [0, 0.7, 1, 1.0])
def test_messages_temperature_in_range_is_served(spy: SpyBackend, temperature) -> None:
    response = post(spy, "messages", messages_body(temperature=temperature, thinking={"type": "disabled"}))
    assert response.status_code == 200, response.text
    assert spy.list_requests[-1].inference_options.temperature == pytest.approx(temperature)


def test_messages_temperature_text_in_a_message_parses_nothing_wrong(spy: SpyBackend) -> None:
    """The cheap marker check may fire on message text; only the top-level field counts."""
    body = {"max_tokens": 64, "messages": [{"role": "user", "content": 'set "temperature": 5 please'}]}
    assert post(spy, "messages", body).status_code == 200


# ---- strict schemas: DeepSeek's API takes them as it takes the others


SCHEMA_DEFS = {
    "type": "object",
    "properties": {"pet": {"$ref": "#/$defs/Pet"}, "owner": {"anyOf": [{"$ref": "#/$defs/Pet"}, {"type": "null"}]}},
    "required": ["pet"],
    "$defs": {"Pet": {"type": "object", "properties": {"name": {"type": "string", "const": "Rex"}}}},
}


@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
def test_strict_schema_reaches_the_engine_as_written(spy: SpyBackend, protocol: str) -> None:
    """A strict schema keeps its `$defs` and `const`: without the definitions the engine could not compile it and ended
    the answer empty, with status 200. Strict or not, the constraint and the prompt are the same."""
    list_prompts = []
    for strict in (True, False):
        if protocol == "chat_completions":
            json_schema = {"name": "pet", "strict": strict, "schema": SCHEMA_DEFS}
            body = {"messages": [{"role": "user", "content": "hi"}],
                    "response_format": {"type": "json_schema", "json_schema": json_schema}}
        else:
            text_format = {"type": "json_schema", "name": "pet", "strict": strict, "schema": SCHEMA_DEFS}
            body = {"input": "hi", "text": {"format": text_format}}
        response = post(spy, protocol, body)
        assert response.status_code == 200, response.text
        request = spy.list_requests[-1]
        so_args = sampling_arguments(request)["so_args"]
        assert so_args["schema_type"] == "json"
        assert json.loads(so_args["schema"]) == SCHEMA_DEFS
        list_prompts.append(request.list_token_ids)
    assert list_prompts[0] == list_prompts[1]


def test_strict_tool_schema_is_rendered_as_written(spy: SpyBackend) -> None:
    list_prompts = []
    for strict in (True, False):
        function = {"name": "f", "description": "d", "strict": strict, "parameters": SCHEMA_DEFS}
        body = {"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": function}]}
        response = post(spy, "chat_completions", body)
        assert response.status_code == 200, response.text
        list_prompts.append(spy.list_requests[-1].list_token_ids)
    assert list_prompts[0] == list_prompts[1]


# ---- Messages: output_config.format


def test_messages_invalid_schema_is_refused(spy: SpyBackend) -> None:
    """compat 2.6-messages-invalid-schema: the same check and message as a Chat json_schema."""
    bad = {"type": "objekt", "properties": 5}
    response = post(spy, "messages", messages_body(output_config={"format": {"type": "json_schema", "schema": bad}}))
    assert response.status_code == 400, response.text
    assert "Invalid json schema" in anthropic_error(response)["message"]
    chat = post(spy, "chat_completions", {"messages": [{"role": "user", "content": "json"}],
                                          "response_format": {"type": "json_schema", "json_schema": {"name": "o", "schema": bad}}})
    assert chat.status_code == 400
    assert anthropic_error(response)["message"] == chat.json()["error"]["message"]
    assert not spy.list_requests


def test_messages_unsupported_format_type_is_refused(spy: SpyBackend) -> None:
    response = post(spy, "messages", messages_body(output_config={"format": {"type": "xml"}}))
    assert response.status_code == 400, response.text
    assert "json_schema" in anthropic_error(response)["message"]


@pytest.mark.parametrize("thinking", ["disabled", "enabled"])
def test_messages_schema_becomes_the_output_constraint(spy: SpyBackend, thinking: str) -> None:
    """A valid output_config.format is decoded under, as a Chat json_schema is, with thinking on or off."""
    map_thinking = {"type": thinking} if thinking == "disabled" else {"type": "enabled", "budget_tokens": 1024}
    body = messages_body(output_config={"format": {"type": "json_schema", "schema": SCHEMA}}, thinking=map_thinking)
    response = post(spy, "messages", body)
    assert response.status_code == 200, response.text
    request = spy.list_requests[-1]
    assert request.inference_options.output_constraint is None
    constraint = request.resolve_output_constraint()
    assert constraint.kind == "json"
    assert json.loads(constraint.schema)["required"] == ["name", "age"]


def test_messages_effort_and_format_together(spy: SpyBackend) -> None:
    body = messages_body(output_config={"effort": "none", "format": {"type": "json_schema", "schema": SCHEMA}})
    response = post(spy, "messages", body)
    assert response.status_code == 200, response.text
    request = spy.list_requests[-1]
    assert request.starts_in_reasoning is False
    assert request.resolve_output_constraint().kind == "json"


def test_messages_tool_constraint_wins_over_format(spy: SpyBackend) -> None:
    """With tools in play the tool-call constraint stays, as in Chat."""
    body = messages_body(output_config={"format": {"type": "json_schema", "schema": SCHEMA}}, tools=TOOLS_MESSAGES,
                         tool_choice={"type": "any"}, thinking={"type": "disabled"})
    response = post(spy, "messages", body)
    assert response.status_code == 200, response.text
    assert spy.list_requests[-1].resolve_output_constraint().kind.startswith("tool_call")


@pytest.mark.parametrize("thinking", [False, True], ids=["thinking_off", "thinking_on"])
def test_messages_schema_is_not_in_the_prompt(spy: SpyBackend, thinking: bool) -> None:
    """A Messages `output_config.format` schema only constrains decoding, as on DeepSeek's own API: the prompt and
    `input_tokens` are those of the same request without it (vendor comparison: 32 input tokens, not 166)."""
    map_thinking = {"type": "enabled", "budget_tokens": 1024} if thinking else {"type": "disabled"}
    plain = post(spy, "messages", messages_body(thinking=map_thinking))
    assert plain.status_code == 200, plain.text
    list_plain_token_ids = spy.list_requests[-1].list_token_ids
    output_config = {"format": {"type": "json_schema", "schema": SCHEMA}}
    response = post(spy, "messages", messages_body(thinking=map_thinking, output_config=output_config))
    assert response.status_code == 200, response.text
    assert spy.list_requests[-1].list_token_ids == list_plain_token_ids
    assert spy.list_requests[-1].resolve_output_constraint() is not None
    assert response.json()["usage"]["input_tokens"] == plain.json()["usage"]["input_tokens"]


def test_messages_count_tokens_leaves_the_schema_out(spy: SpyBackend) -> None:
    body = messages_body(output_config={"format": {"type": "json_schema", "schema": SCHEMA}})
    with_schema = make_client(spy).post("/v1/messages/count_tokens", json={"model": MODEL, **body})
    without = make_client(spy).post("/v1/messages/count_tokens", json={"model": MODEL, **messages_body()})
    assert with_schema.status_code == without.status_code == 200, with_schema.text
    assert with_schema.json()["input_tokens"] == without.json()["input_tokens"]


def test_messages_format_reaches_deepinfer_sampling() -> None:
    """The DeepInfer backend hands the added constraint to the engine's structured output, after the thinking block."""
    spy = SpyBackend()
    body = messages_body(output_config={"format": {"type": "json_schema", "schema": SCHEMA}})
    assert post(spy, "messages", body).status_code == 200
    map_sampling = sampling_arguments(spy.list_requests[-1])
    assert map_sampling["so_args"]["schema_type"] == "json"
    assert json.loads(map_sampling["so_args"]["schema"])["required"] == ["name", "age"]
    assert map_sampling["so_args"]["trigger_token_ids"] == [2]


# ---- Chat: logit_bias


@pytest.mark.parametrize("bias", [{"1383": -100}, {"1383": 500}], ids=["minus_100", "500"])
def test_chat_logit_bias_is_accepted_and_ignored(spy: SpyBackend, bias) -> None:
    """compat 2.4-chat-logit-bias: DeepSeek's API takes logit_bias and applies none of it, and so does this service."""
    response = post(spy, "chat_completions", {"messages": [{"role": "user", "content": "hi"}], "logit_bias": bias})
    assert response.status_code == 200, response.text
    assert spy.list_requests[-1].sampling_adjustments is None


@pytest.mark.parametrize("bias", [{}, None], ids=["empty", "null"])
def test_chat_empty_logit_bias_is_served(spy: SpyBackend, bias) -> None:
    response = post(spy, "chat_completions", {"messages": [{"role": "user", "content": "hi"}], "logit_bias": bias})
    assert response.status_code == 200, response.text
