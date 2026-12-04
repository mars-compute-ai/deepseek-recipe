"""The state boundary the service hands the engine: where the last user message of a long prompt starts, so that a next
request with the same context and another question hits the context in the prefix cache (DeepInfer's
state_boundaries)."""

import pytest
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.backend import MockBackend
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import TOKENIZER
from test_guards import make_client

CONTEXT = "The quarterly report covers revenue, costs and the outlook for each region. " * 60
QUESTION_A = "Summarize the outlook for Europe, region by region, and list every risk the report names. " * 6
QUESTION_B = "Which region had the largest cost increase, and what does the report say caused it? " * 6


class SpyBackend(MockBackend):
    def __init__(self) -> None:
        super().__init__(tokenizer=TOKENIZER, token_interval_seconds=0.0)
        self.list_requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest):
        self.list_requests.append(request)
        async for chunk in super().generate(request):
            yield chunk


def sent(list_messages: list) -> GenerationRequest:
    spy = SpyBackend()
    body = {"model": MODEL, "max_tokens": 8, "messages": list_messages}
    assert make_client(spy).post(MAP_PATHS["chat_completions"], json=body).status_code == 200
    return spy.list_requests[-1]


def test_two_questions_on_one_context_share_the_tokens_before_the_boundary() -> None:
    request_a = sent([{"role": "system", "content": CONTEXT}, {"role": "user", "content": QUESTION_A}])
    request_b = sent([{"role": "system", "content": CONTEXT}, {"role": "user", "content": QUESTION_B}])
    assert len(request_a.list_state_boundaries) == 1
    boundary = request_a.list_state_boundaries[0]
    assert request_b.list_state_boundaries == (boundary,)
    assert request_a.list_token_ids[:boundary] == request_b.list_token_ids[:boundary]
    # the boundary is the context's end: past it, the tokens are the last user message and the template's tail
    assert len(request_a.list_token_ids) - boundary >= len(TOKENIZER.encode(QUESTION_A))


def test_the_boundary_is_at_the_last_user_message_of_a_conversation() -> None:
    list_turns = [
        {"role": "system", "content": CONTEXT},
        {"role": "user", "content": "First question?"},
        {"role": "assistant", "content": "First answer."},
    ]
    request_a = sent([*list_turns, {"role": "user", "content": QUESTION_A}])
    request_b = sent([*list_turns, {"role": "user", "content": QUESTION_B}])
    boundary = request_a.list_state_boundaries[0]
    assert request_a.list_token_ids[:boundary] == request_b.list_token_ids[:boundary]
    assert boundary > len(TOKENIZER.encode(CONTEXT))


@pytest.mark.parametrize(
    "list_messages",
    [
        [{"role": "user", "content": "hi"}],
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": QUESTION_A}],
        [{"role": "user", "content": CONTEXT + QUESTION_A}],
    ],
    ids=["short", "short_context", "one_message"],
)
def test_no_boundary_where_none_pays(list_messages: list) -> None:
    assert sent(list_messages).list_state_boundaries == ()


def test_no_boundary_for_a_prompt_with_an_image() -> None:
    """The engine expands an image's placeholder, which moves every position after it; images have their own states."""
    from test_images_logprobs import data_url

    content = [{"type": "image_url", "image_url": {"url": data_url(64, 64)}}, {"type": "text", "text": QUESTION_A}]
    request = sent([{"role": "system", "content": CONTEXT}, {"role": "user", "content": content}])
    assert request.list_images
    assert request.list_state_boundaries == ()
