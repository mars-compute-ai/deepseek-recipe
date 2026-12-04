"""Chat logit_bias, presence_penalty and frequency_penalty: refused for a backend without them (#12; non-zero
penalties too since Raven's decision),
validated and handed over for one that applies them (DeepInfer's DEEPINFER_SAMPLING_PENALTIES)."""

import json
import logging
import os
import types
import pytest
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.backend import MockBackend
from deepinfer_server.deepinfer_backend import DeepInferBackend
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import TOKENIZER
from test_guards import make_client

VOCAB_SIZE = 129280


class SpyBackend(MockBackend):
    """The mock, keeping the requests it is handed."""

    def __init__(self, is_serving: bool) -> None:
        super().__init__(tokenizer=TOKENIZER, token_interval_seconds=0.0, is_serving_sampling_adjustments=is_serving,
                         vocab_size=VOCAB_SIZE if is_serving else None)
        self.list_requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest):
        self.list_requests.append(request)
        async for chunk in super().generate(request):
            yield chunk


def chat(backend, **map_extra):
    body = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], **map_extra}
    return make_client(backend).post(MAP_PATHS["chat_completions"], json=body)


# ---- a backend without them: #12's behaviour


def test_without_support_logit_bias_is_refused() -> None:
    spy = SpyBackend(is_serving=False)
    response = chat(spy, logit_bias={"1383": -100})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "logit_bias"
    assert not spy.list_requests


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


def test_logit_bias_and_penalties_are_handed_over() -> None:
    spy = SpyBackend(is_serving=True)
    response = chat(spy, logit_bias={"1383": -100, "7": 2.5}, presence_penalty=0.5, frequency_penalty=-1)
    assert response.status_code == 200, response.text
    assert spy.list_requests[-1].sampling_adjustments == {
        "logit_bias": {1383: -100.0, 7: 2.5},
        "presence_penalty": 0.5,
        "frequency_penalty": -1.0,
    }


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


@pytest.mark.parametrize(
    "logit_bias",
    [
        {"abc": 1},
        {"-1": 1},
        {"1.5": 1},
        {"١٢": 1},
        {str(VOCAB_SIZE): 1},
        {"5": 101},
        {"5": -100.5},
        {"5": "high"},
        {"5": True},
        {str(i): 1 for i in range(301)},
    ],
    ids=["text_key", "negative_key", "fraction_key", "non_ascii_digits", "beyond_vocab", "above_100", "below_minus_100",
         "string_value", "bool_value", "301_entries"],
)
def test_logit_bias_refused_as_deepinfer_would(logit_bias) -> None:
    spy = SpyBackend(is_serving=True)
    response = chat(spy, logit_bias=logit_bias)
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "logit_bias"
    assert not spy.list_requests


def test_a_logit_bias_array_is_ignored_as_deepseek_does() -> None:
    """DeepSeek's API reads a logit_bias array and ignores it (12-04 type-error scan): 200, no bias reaches the engine."""
    spy = SpyBackend(is_serving=True)
    response = chat(spy, logit_bias=[5, 1])
    assert response.status_code == 200, response.text
    assert spy.list_requests[-1].sampling_adjustments is None


@pytest.mark.parametrize("logit_bias", [{str(VOCAB_SIZE - 1): 100, "0": -100}, {str(i): 0.5 for i in range(300)}],
                         ids=["bounds", "300_entries"])
def test_logit_bias_at_the_limits_is_served(logit_bias) -> None:
    spy = SpyBackend(is_serving=True)
    assert chat(spy, logit_bias=logit_bias).status_code == 200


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


# ---- the DeepInfer backend: sampling arguments, the capability check, the vocabulary


def stand_in_backend(tmp_path, *, has_fields: bool, has_config: bool = True, map_config: dict | None = None) -> DeepInferBackend:
    """A DeepInferBackend that is never started, over a fake DeepInfer checkout and checkpoint."""
    (tmp_path / "deepinfer" / "deepinfer").mkdir(parents=True)
    list_args = ["self", "temperature: float = 1.0", "top_p: float = 1.0", "so_args: dict | None = None"]
    if has_fields:
        list_args += ["logit_bias: dict | None = None", "presence_penalty: float = 0.0", "frequency_penalty: float = 0.0"]
    source = "class SamplingParams:\n    def __init__(" + ", ".join(list_args) + ") -> None:\n        pass\n"
    (tmp_path / "deepinfer" / "deepinfer" / "sampling_params.py").write_text(source)
    (tmp_path / "model").mkdir()
    if has_config:
        (tmp_path / "model" / "config.json").write_text(json.dumps(map_config or {"vocab_size": VOCAB_SIZE}))
    backend = object.__new__(DeepInferBackend)
    backend._config = types.SimpleNamespace(deepinfer_root=str(tmp_path / "deepinfer"), model_path=str(tmp_path / "model"))
    backend._is_serving_sampling_adjustments = None
    backend._vocab_size = None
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
    assert "frequency_penalty, logit_bias, presence_penalty" in caplog.text


def test_vocab_size_from_the_checkpoint(tmp_path) -> None:
    assert stand_in_backend(tmp_path, has_fields=True).vocab_size() == VOCAB_SIZE


def test_vocab_size_under_text_config(tmp_path) -> None:
    """DeepSeek-V4.1-Flash-1017's config.json has no top-level vocab_size, only text_config.vocab_size (found by
    7bcd0fdc; the same on spheron's weights): the check must still bound the token ids."""
    map_config = {"architectures": ["DeepseekV41ForConditionalGeneration"], "text_config": {"vocab_size": VOCAB_SIZE}}
    assert stand_in_backend(tmp_path, has_fields=True, map_config=map_config).vocab_size() == VOCAB_SIZE


def test_vocab_size_top_level_wins(tmp_path) -> None:
    map_config = {"vocab_size": 1000, "text_config": {"vocab_size": VOCAB_SIZE}}
    assert stand_in_backend(tmp_path, has_fields=True, map_config=map_config).vocab_size() == 1000


def test_vocab_size_of_the_real_checkpoint_shape(tmp_path) -> None:
    """The real config.json, when this machine has the weights: the bound is 129280."""
    real = "/ephemeral/projects/1203-dsv41-deploy-b300/models/DeepSeek-V4.1-Flash-1017/config.json"
    real = os.environ.get("DSV41_CONFIG_JSON", real)
    if not os.path.exists(real):
        pytest.skip("no DeepSeek-V4.1-Flash-1017 config.json here")
    with open(real) as file:
        map_config = json.load(file)
    assert stand_in_backend(tmp_path, has_fields=True, map_config=map_config).vocab_size() == VOCAB_SIZE


def test_vocab_size_unknown_without_config(tmp_path) -> None:
    assert stand_in_backend(tmp_path, has_fields=True, has_config=False).vocab_size() is None


def test_sampling_arguments_carry_the_adjustments() -> None:
    spy = SpyBackend(is_serving=True)
    assert chat(spy, logit_bias={"1383": -100}, presence_penalty=0.5).status_code == 200
    stand_in = types.SimpleNamespace(**{name: getattr(DeepInferBackend, name) for name in
                                        ("TEMPERATURE_DEFAULT", "TOP_P_DEFAULT", "MAP_SCHEMA_TYPES", "SCHEMA_ANY_JSON")},
                                     _list_thinking_end_ids=[2])
    map_sampling = DeepInferBackend._sampling_arguments(stand_in, spy.list_requests[-1])
    assert map_sampling["logit_bias"] == {1383: -100.0}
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
