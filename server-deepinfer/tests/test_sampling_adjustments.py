"""Chat presence_penalty and frequency_penalty: non-zero ones refused for a backend without them (Raven's decision),
handed over to one that applies them (DeepInfer's DEEPINFER_SAMPLING_PENALTIES). logit_bias is accepted in any shape
and never handed over, as DeepSeek's API ignores it (logit_bias probe of 12-04; Raven's decision)."""

import logging
import types
from dataclasses import replace

import pytest
import test_guards
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.backend import MockBackend
from deepinfer_server.deepinfer_backend import DeepInferBackend
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import TOKENIZER
from test_guards import make_client



class SpyBackend(MockBackend):
    """The mock, keeping the requests it is handed."""

    def __init__(self, is_serving: bool) -> None:
        super().__init__(tokenizer=TOKENIZER, token_interval_seconds=0.0, is_serving_sampling_adjustments=is_serving)
        self.list_requests: list[GenerationRequest] = []

    def serves_extended_sampling(self) -> bool:
        return self.serves_sampling_adjustments()

    async def generate(self, request: GenerationRequest):
        self.list_requests.append(request)
        async for chunk in super().generate(request):
            yield chunk


def chat(backend, **map_extra):
    body = {"model": test_guards.MODEL, "messages": [{"role": "user", "content": "hi"}], **map_extra}
    return make_client(backend).post(MAP_PATHS["chat_completions"], json=body)


@pytest.mark.parametrize("model", ["deepseek-v4.1-flash-1214", "deepseek-v4.1-flash"])
def test_flash_controls(monkeypatch, tmp_path, model):
    spy = SpyBackend(is_serving=True)
    controls = {"top_k": 2, "min_p": 0.4, "repetition_penalty": 1.2, "logit_bias": {"35": -5}}
    assert chat(spy, **controls, custom_params={"thinking_budget": 3}).status_code == 200
    assert spy.list_requests[-1].sampling_adjustments is None
    monkeypatch.setattr(test_guards, "MODEL", model)
    assert chat(spy, **controls, custom_params={"thinking_budget": 3}).status_code == 200
    request = spy.list_requests[-1]
    assert request.sampling_adjustments == {**controls, "reasoning_budget": 4}
    backend = stand_in_backend(tmp_path, has_fields=True)
    backend._list_thinking_end_ids = [7]
    monkeypatch.setenv("DEEPINFER_SAMPLING_PENALTIES", "1")
    assert not backend.serves_extended_sampling()
    backend._sampling_fields.update(DeepInferBackend.EXTENDED_FIELDS)
    assert backend.serves_extended_sampling()
    assert chat(spy, reasoning_budget_tokens=8, custom_params={"thinking_budget": 3}).status_code == 200
    assert spy.list_requests[-1].sampling_adjustments == {"reasoning_budget": 8}
    args = backend._sampling_arguments(replace(request, starts_in_reasoning=True, list_token_ids=[35, 35, 129280]))
    assert args["prompt_ids"] == [35]
    assert args["reasoning_end_id"] == 7 and args["reasoning_budget"] == 4
    args = backend._sampling_arguments(replace(request, starts_in_reasoning=False))
    assert "reasoning_budget" not in args and "reasoning_end_id" not in args
    assert chat(SpyBackend(False), min_p=0.4).status_code == 400


@pytest.mark.parametrize("options", [
    {"top_k": True}, {"min_p": 1.1}, {"repetition_penalty": 0}, {"logit_bias": {"129280": 1}},
    {"logit_bias": []}, {"reasoning_budget_tokens": -1}, {"custom_params": {"thinking_budget": -1}},
])
def test_invalid_flash_controls(monkeypatch, options):
    monkeypatch.setattr(test_guards, "MODEL", "deepseek-v4.1-flash-1214")
    spy = SpyBackend(True)
    assert chat(spy, **options).status_code == 400
    assert not spy.list_requests


@pytest.mark.parametrize("options,expected", [({}, False), ({"ignore_eos": False}, False), ({"ignore_eos": True}, True)])
def test_ignore_eos_reaches_engine_request(options, expected):
    spy = SpyBackend(is_serving=False)
    assert chat(spy, **options).status_code == 200
    assert spy.list_requests[-1].ignore_eos is expected


def test_ignore_eos_rejects_string():
    spy = SpyBackend(is_serving=False)
    assert chat(spy, ignore_eos="false").status_code == 400
    assert not spy.list_requests


# ---- a backend without them: #12's behaviour


@pytest.mark.parametrize("is_serving", [False, True], ids=["without_support", "with_support"])
@pytest.mark.parametrize(
    "logit_bias",
    [
        {"1383": -100},
        {"5": 101},
        {"5": -101},
        {"abc": 1},
        {"999999999": 1},
        {"5": 1.5},
        {"5": "high"},
        {"5": True},
        {str(i): 1 for i in range(301)},
        {},
        None,
        [5, 1],
        "x",
    ],
    ids=["minus_100", "above_100", "below_minus_100", "text_key", "beyond_vocab", "fraction", "string_value",
         "bool_value", "301_entries", "empty", "null", "array", "string"],
)
def test_logit_bias_is_accepted_and_never_applied(is_serving: bool, logit_bias) -> None:
    """DeepSeek's API serves logit_bias of any shape and value and applies none of it (probe V1-V8, the type-error
    scan's array, vendor_dup D06): 200, and no bias reaches the engine, whether or not it could apply one."""
    spy = SpyBackend(is_serving=is_serving)
    response = chat(spy, logit_bias=logit_bias)
    assert response.status_code == 200, response.text
    assert spy.list_requests[-1].sampling_adjustments is None


@pytest.mark.parametrize("name, value", [("presence_penalty", 1.5), ("frequency_penalty", -0.5), ("presence_penalty", 2)])
def test_without_support_non_zero_penalties_are_refused(name: str, value: float) -> None:
    """Refused rather than dropped, naming the parameter, as logit_bias and logprobs are (Raven, 2026-12-03)."""
    spy = SpyBackend(is_serving=False)
    response = chat(spy, **{name: value})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == name
    assert not spy.list_requests


@pytest.mark.parametrize("map_extra", [{"presence_penalty": 0, "frequency_penalty": 0.0}, {"presence_penalty": None}],
                         ids=["zero", "null"])
def test_without_support_zero_penalties_are_served(map_extra: dict) -> None:
    spy = SpyBackend(is_serving=False)
    response = chat(spy, **map_extra)
    assert response.status_code == 200, response.text
    assert spy.list_requests[-1].sampling_adjustments is None


def test_without_support_out_of_range_penalty_is_the_recipe_400() -> None:
    """The recipe's range check answers first, as before."""
    spy = SpyBackend(is_serving=False)
    response = chat(spy, frequency_penalty=3)
    assert response.status_code == 400
    assert "[-2, 2]" in response.json()["error"]["message"]


# ---- a backend with them


def test_penalties_are_handed_over_without_logit_bias() -> None:
    spy = SpyBackend(is_serving=True)
    response = chat(spy, logit_bias={"1383": -100, "7": 2.5}, presence_penalty=0.5, frequency_penalty=-1)
    assert response.status_code == 200, response.text
    assert spy.list_requests[-1].sampling_adjustments == {"presence_penalty": 0.5, "frequency_penalty": -1.0}


@pytest.mark.parametrize(
    "map_extra",
    [{}, {"logit_bias": {}}, {"logit_bias": None}, {"presence_penalty": 0, "frequency_penalty": 0.0}],
    ids=["absent", "empty_bias", "null_bias", "zero_penalties"],
)
def test_nothing_to_adjust_reaches_the_engine_unchanged(map_extra: dict) -> None:
    """Golden requests and every request without these fields send DeepInfer the same SamplingParams as before."""
    spy = SpyBackend(is_serving=True)
    assert chat(spy, **map_extra).status_code == 200
    assert spy.list_requests[-1].sampling_adjustments is None


def test_one_penalty_alone() -> None:
    spy = SpyBackend(is_serving=True)
    assert chat(spy, frequency_penalty=2).status_code == 200
    assert spy.list_requests[-1].sampling_adjustments == {"frequency_penalty": 2.0}


@pytest.mark.parametrize("name", ["presence_penalty", "frequency_penalty"])
def test_penalty_out_of_range_is_still_the_recipe_400(name: str) -> None:
    spy = SpyBackend(is_serving=True)
    response = chat(spy, **{name: 2.5})
    assert response.status_code == 400, response.text
    assert not spy.list_requests


def test_other_protocols_carry_no_adjustments() -> None:
    spy = SpyBackend(is_serving=True)
    client = make_client(spy)
    assert client.post(MAP_PATHS["responses"], json={"model": MODEL, "input": "hi"}).status_code == 200
    body = {"model": MODEL, "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}], "temperature": 0.5}
    assert client.post(MAP_PATHS["messages"], json=body).status_code == 200
    assert all(request.sampling_adjustments is None for request in spy.list_requests)


# ---- the DeepInfer backend: sampling arguments, the capability check


def stand_in_backend(tmp_path, *, has_fields: bool) -> DeepInferBackend:
    """A DeepInferBackend that is never started, over a fake DeepInfer checkout."""
    (tmp_path / "deepinfer" / "deepinfer").mkdir(parents=True)
    list_args = ["self", "temperature: float = 1.0", "top_p: float = 1.0", "so_args: dict | None = None"]
    if has_fields:
        list_args += ["presence_penalty: float = 0.0", "frequency_penalty: float = 0.0"]
    source = "class SamplingParams:\n    def __init__(" + ", ".join(list_args) + ") -> None:\n        pass\n"
    (tmp_path / "deepinfer" / "deepinfer" / "sampling_params.py").write_text(source)
    backend = object.__new__(DeepInferBackend)
    backend._config = types.SimpleNamespace(deepinfer_root=str(tmp_path / "deepinfer"))
    backend._is_serving_sampling_adjustments = None
    return backend


@pytest.mark.parametrize("switch", ["1", "true", "TRUE"])
def test_served_with_the_switch_and_the_fields(tmp_path, monkeypatch, switch: str) -> None:
    monkeypatch.setenv("DEEPINFER_SAMPLING_PENALTIES", switch)
    assert stand_in_backend(tmp_path, has_fields=True).serves_sampling_adjustments() is True


@pytest.mark.parametrize("switch", [None, "0", "false", ""])
def test_not_served_with_the_switch_off(tmp_path, monkeypatch, switch) -> None:
    if switch is None:
        monkeypatch.delenv("DEEPINFER_SAMPLING_PENALTIES", raising=False)
    else:
        monkeypatch.setenv("DEEPINFER_SAMPLING_PENALTIES", switch)
    assert stand_in_backend(tmp_path, has_fields=True).serves_sampling_adjustments() is False


def test_not_served_by_an_older_deepinfer_even_with_the_switch(tmp_path, monkeypatch, caplog) -> None:
    """DeepInfer c159fc1 has no such fields: passing them would fail every request, so the switch alone is ignored."""
    monkeypatch.setenv("DEEPINFER_SAMPLING_PENALTIES", "1")
    with caplog.at_level(logging.WARNING, logger=DeepInferBackend.LOGGER_NAME):
        assert stand_in_backend(tmp_path, has_fields=False).serves_sampling_adjustments() is False
    assert "frequency_penalty, presence_penalty" in caplog.text


def test_sampling_arguments_carry_the_adjustments() -> None:
    spy = SpyBackend(is_serving=True)
    assert chat(spy, logit_bias={"1383": -100}, presence_penalty=0.5).status_code == 200
    stand_in = types.SimpleNamespace(**{name: getattr(DeepInferBackend, name) for name in
                                        ("TEMPERATURE_DEFAULT", "TOP_P_DEFAULT", "MAP_SCHEMA_TYPES", "SCHEMA_ANY_JSON")},
                                     _list_thinking_end_ids=[2])
    map_sampling = DeepInferBackend._sampling_arguments(stand_in, spy.list_requests[-1])
    assert "logit_bias" not in map_sampling
    assert map_sampling["presence_penalty"] == 0.5
    assert "frequency_penalty" not in map_sampling


def test_sampling_arguments_unchanged_without_adjustments() -> None:
    spy = SpyBackend(is_serving=True)
    assert chat(spy).status_code == 200
    stand_in = types.SimpleNamespace(**{name: getattr(DeepInferBackend, name) for name in
                                        ("TEMPERATURE_DEFAULT", "TOP_P_DEFAULT", "MAP_SCHEMA_TYPES", "SCHEMA_ANY_JSON")},
                                     _list_thinking_end_ids=[2])
    map_sampling = DeepInferBackend._sampling_arguments(stand_in, spy.list_requests[-1])
    assert not {"logit_bias", "presence_penalty", "frequency_penalty"} & set(map_sampling)
