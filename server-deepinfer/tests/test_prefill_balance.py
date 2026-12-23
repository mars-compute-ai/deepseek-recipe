"""Prompt ranks chosen by the prompt tokens each still has to compute (Raven, 9 Dec 2026: in a burst on the p3d5
deployment rank 0 prefilled 26k tokens a step and rank 1 2.6k, every rank waiting for the slowest)."""

import asyncio
import multiprocessing
import time
from types import SimpleNamespace
import pytest
from deepinfer_server import deepinfer_backend
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.deepinfer_backend import DeepInferBackend
from deepinfer_server.engine_rank import AddCommand
from deepinfer_server.engine_rank import EngineRank
from deepinfer_server.engine_rank import PrefillEvent
from deepinfer_server.engine_rank import RankConfig
from deepinfer_server.engine_rank import RankStatus
from deepinfer_server.prefill_balance import PrefillBalancer
from deepinfer_server.prefill_balance import PrefixIndex
from test_guards import CONTEXT_LIMIT

BLOCK = 16
TIMEOUT_SECONDS = 20


def prompt(start: int, length: int) -> list[int]:
    return list(range(start, start + length))


# 1. the prefix index


def test_index_hits_the_leading_blocks_it_holds() -> None:
    index = PrefixIndex(block_tokens=BLOCK, max_blocks=100)
    first = prompt(0, 5 * BLOCK + 3)
    assert index.look_up(first).hit_tokens == 0
    index.record(index.keys(first), rank=2)
    assert len(index) == 5, "only full blocks are kept"
    hit = index.look_up(first)
    assert (hit.hit_tokens, hit.rank, hit.rank_tokens) == (5 * BLOCK, 2, 5 * BLOCK)
    # the next turn: the same start, then new tokens
    assert index.look_up(first + prompt(1000, 4 * BLOCK)).hit_tokens == 5 * BLOCK
    # a change inside block 2 keeps blocks 0 and 1 only, since every block's key covers all before it
    changed = list(first)
    changed[2 * BLOCK + 1] = -1
    assert index.look_up(changed).hit_tokens == 2 * BLOCK
    assert index.look_up(prompt(500, 3 * BLOCK)).hit_tokens == 0


def test_answer_blocks_hit_without_a_rank() -> None:
    index = PrefixIndex(block_tokens=BLOCK, max_blocks=100)
    turn = prompt(0, 3 * BLOCK)
    index.record(index.keys(turn), rank=1)
    # the answer a completion rank writes back extends the prompt's blocks but leaves their rank alone
    answered = turn + prompt(700, 2 * BLOCK)
    index.record(index.keys(answered), rank=None)
    hit = index.look_up(answered + prompt(900, BLOCK))
    assert (hit.hit_tokens, hit.rank, hit.rank_tokens) == (5 * BLOCK, 1, 3 * BLOCK)
    assert index.look_up(prompt(5000, 2 * BLOCK)).rank is None


def test_keys_after_known_blocks_match_the_whole_sequence() -> None:
    index = PrefixIndex(block_tokens=BLOCK)
    # a prompt that ends inside a block, then its answer: the answer's record hashes only what follows the known keys
    prompt_ids = prompt(0, 5 * BLOCK + 3)
    answer_ids = prompt(700, 2 * BLOCK + 5)
    known = index.keys(prompt_ids)
    assert index.keys_after(known, prompt_ids[5 * BLOCK :] + answer_ids) == index.keys(prompt_ids + answer_ids)
    assert index.keys_after(known[:2], prompt_ids[2 * BLOCK :]) == known


def test_index_forgets_the_least_recently_used_blocks() -> None:
    index = PrefixIndex(block_tokens=BLOCK, max_blocks=4)
    old = prompt(0, 2 * BLOCK)
    index.record(index.keys(old), rank=0)
    index.record(index.keys(prompt(1000, 2 * BLOCK)), rank=0)
    assert index.look_up(old).hit_tokens == 2 * BLOCK, "a hit marks the blocks used"
    index.record(index.keys(prompt(2000, 2 * BLOCK)), rank=0)
    assert len(index) == 4
    assert index.look_up(old).hit_tokens == 2 * BLOCK
    assert index.look_up(prompt(1000, 2 * BLOCK)).hit_tokens == 0


def test_index_refuses_empty_sizes() -> None:
    with pytest.raises(ValueError):
        PrefixIndex(block_tokens=0)


# 2. the balancer


def dispatch(balancer: PrefillBalancer, list_token_ids: list[int]) -> int:
    plan = balancer.plan(list_token_ids, prompt_tokens=len(list_token_ids))
    rank = balancer.assign(plan)
    balancer.remember(plan, rank)
    return rank


def test_tokens_balance_follows_the_tokens_left_to_compute() -> None:
    balancer = PrefillBalancer(num_ranks=3, index=PrefixIndex(block_tokens=BLOCK), affinity_slack_tokens=None)
    context = prompt(0, 40 * BLOCK)
    balancer.record_answer(context[:30 * BLOCK], context[30 * BLOCK :])
    # a continuation of a cached context costs its new tokens only; a cold prompt costs all of it
    warm = balancer.plan(context + prompt(5000, 2 * BLOCK), prompt_tokens=42 * BLOCK)
    cold = balancer.plan(prompt(9000, 20 * BLOCK), prompt_tokens=20 * BLOCK)
    assert (warm.tokens, cold.tokens) == (2 * BLOCK, 20 * BLOCK)
    assert warm.affinity_rank is None, "an answer's blocks name no prompt rank"
    assert balancer.assign(cold) == 0
    assert balancer.assign(warm) == 1
    # rank 2 is empty, then rank 1 holds the fewest tokens though it holds a request as rank 2 now does
    assert balancer.assign(warm) == 2
    assert balancer.assign(warm) == 1
    assert balancer.list_tokens == [20 * BLOCK, 4 * BLOCK, 2 * BLOCK]
    # the engine's own count replaces the estimate, and the end of the prefill releases it
    charged = balancer.correct(rank=0, charged=cold.tokens, prompt_tokens=20 * BLOCK, cached_tokens=18 * BLOCK)
    assert charged == 2 * BLOCK
    assert balancer.list_tokens == [2 * BLOCK, 4 * BLOCK, 2 * BLOCK]
    balancer.release(rank=0, charged=charged)
    assert balancer.list_tokens[0] == 0 and balancer.list_requests == [0, 2, 1]


def test_a_continuation_goes_back_to_its_rank_until_it_is_overloaded() -> None:
    balancer = PrefillBalancer(num_ranks=2, index=PrefixIndex(block_tokens=BLOCK), affinity_slack_tokens=10 * BLOCK)
    session = prompt(0, 10 * BLOCK)
    assert dispatch(balancer, session) == 0
    # the next turn goes back to rank 0 though rank 1 is idle: rank 0 holds 10 blocks, within the slack
    assert dispatch(balancer, session + prompt(3000, 2 * BLOCK)) == 0
    assert balancer.list_tokens == [12 * BLOCK, 0]
    # past the slack it goes to the least loaded rank, which then holds its start
    longer = session + prompt(3000, 2 * BLOCK) + prompt(4000, BLOCK)
    assert dispatch(balancer, longer) == 1
    assert balancer.plan(longer + prompt(6000, BLOCK), prompt_tokens=1).affinity_rank == 1
    # a second session starts where the tokens are fewest
    assert dispatch(balancer, prompt(20000, 2 * BLOCK)) == 1


def test_affinity_off_balances_tokens_only() -> None:
    balancer = PrefillBalancer(num_ranks=2, index=PrefixIndex(block_tokens=BLOCK), affinity_slack_tokens=None)
    session = prompt(0, 10 * BLOCK)
    assert dispatch(balancer, session) == 0
    assert dispatch(balancer, session + prompt(3000, 2 * BLOCK)) == 1


def test_requests_balance_counts_prefills_only() -> None:
    balancer = PrefillBalancer(num_ranks=2, index=None)
    long_prompt = prompt(0, 64 * BLOCK)
    plan = balancer.plan(long_prompt, prompt_tokens=len(long_prompt))
    assert (plan.tokens, plan.affinity_rank) == (len(long_prompt), None)
    assert balancer.assign(plan) == 0
    assert balancer.assign(balancer.plan([1], prompt_tokens=1)) == 1
    assert balancer.assign(balancer.plan([1], prompt_tokens=1)) == 0, "the fewest prefills, whatever their tokens"


def test_balancer_refuses_a_negative_slack() -> None:
    with pytest.raises(ValueError):
        PrefillBalancer(num_ranks=2, index=None, affinity_slack_tokens=-1)


# 3. the backend under P/D


def holding_rank(config: RankConfig, dp_rank: int, inbox: multiprocessing.Queue, outbox: multiprocessing.Queue) -> None:
    """A rank whose prefix cache hits the number of tokens the prompt's second token names, and whose prefills never
    end."""
    outbox.put(RankStatus(dp_rank=dp_rank, state=EngineRank.STATE_READY, detail="", pd_role=config.pd_role))
    while True:
        command = inbox.get()
        if isinstance(command, AddCommand):
            outbox.put([PrefillEvent(request_id=command.request_id, cached_tokens=command.list_token_ids[1])])


@pytest.fixture(params=["requests", "tokens"])
def backend(request, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(EngineRank, "main", staticmethod(holding_rank))
    fork_context = multiprocessing.get_context("fork")
    monkeypatch.setattr(deepinfer_backend.multiprocessing, "get_context", lambda method: fork_context)
    instance = DeepInferBackend(
        RankConfig(deepinfer_root="/nonexistent", model_path="/nonexistent", dp_size=2, max_model_len=CONTEXT_LIMIT,
                   max_num_seqs=4, max_num_batched_tokens=512, gpu_memory_utilization=0.5),
        eos_token_id=1,
        list_thinking_end_ids=[2],
        is_pd=True,
        prompt_dp_size=2,
        prefill_balance=request.param,
    )
    instance.start()
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while not instance.is_ready():
        assert time.monotonic() < deadline, "the stand-in ranks did not report ready"
        time.sleep(0.05)
    yield instance
    for process in instance._list_processes:
        process.kill()


def generation(request_id: str, list_token_ids: list[int]) -> GenerationRequest:
    return GenerationRequest(
        request_id=request_id,
        list_token_ids=list_token_ids,
        list_images=[],
        prompt_tokens=len(list_token_ids),
        max_tokens=8,
        starts_in_reasoning=False,
        inference_options=None,
    )


async def wait_until(predicate) -> None:
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while not predicate():
        assert time.monotonic() < deadline
        await asyncio.sleep(0.02)


async def drain(backend: DeepInferBackend, request: GenerationRequest) -> list:
    stream = backend._run(request=request, map_sampling={}, use_prefix_cache=True)
    return [chunk async for chunk in stream]


def test_prompt_ranks_take_the_tokens_left_to_compute(backend: DeepInferBackend) -> None:
    async def scenario() -> tuple[list[int], list[int]]:
        # a 4,000-token prompt the engine finds 3,000 of cached, then three cold 300-token prompts: by tokens the
        # cold ones all go to rank 1, which stays under rank 0's 1,000; by requests they alternate
        list_tasks = [asyncio.create_task(drain(backend, generation("long", [5, 3000] + [8] * 3998)))]
        await wait_until(lambda: backend._balancer.list_requests[0] == 1)
        await wait_until(lambda: backend._balancer.list_tokens[0] in (1000, 4000) and len(backend._map_streams) == 1)
        if backend._balancer._index is not None:
            await wait_until(lambda: backend._balancer.list_tokens[0] == 1000)
        for index in range(3):
            list_tasks.append(asyncio.create_task(drain(backend, generation(f"short{index}", [5, 0] + [9] * 298))))
            await wait_until(lambda count=index + 2: sum(backend._balancer.list_requests) == count)
        list_tokens = backend._balancer.list_tokens
        list_requests = backend._balancer.list_requests
        # the streams close before their prefills end: each rank's charge goes with them
        for task in list_tasks:
            task.cancel()
        await asyncio.gather(*list_tasks, return_exceptions=True)
        return list_tokens, list_requests

    list_tokens, list_requests = asyncio.run(scenario())
    if backend._balancer._index is None:
        assert list_requests == [2, 2]
    else:
        assert list_requests == [1, 3] and list_tokens == [1000, 900]
    assert backend._balancer.list_tokens == [0, 0] and backend._balancer.list_requests == [0, 0]


# 4. the local part of a cache hit (1b02675b's v11: a prompt rank keeps the blocks of the prompts it prefilled)


class _KeptBlocks:
    def __init__(self, map_tokens: dict[str, int]) -> None:
        self._map_tokens = map_tokens

    def take_local_hit_tokens(self, request_id: str) -> int:
        return self._map_tokens.pop(request_id, 0)


def test_local_hit_tokens_are_read_once_and_zero_without_kept_blocks() -> None:
    engine = SimpleNamespace(prefix_cache=_KeptBlocks({"turn2": 9 * 128}))
    assert EngineRank._take_local_hit_tokens(engine, "turn2") == 9 * 128
    assert EngineRank._take_local_hit_tokens(engine, "turn2") == 0, "the engine hands the count out once"
    # an engine without the prefix cache, or one that keeps no blocks
    assert EngineRank._take_local_hit_tokens(SimpleNamespace(prefix_cache=None), "turn2") == 0
    assert EngineRank._take_local_hit_tokens(SimpleNamespace(prefix_cache=object()), "turn2") == 0
    assert EngineRank._take_local_hit_tokens(object(), "turn2") == 0
    assert PrefillEvent(request_id="r", cached_tokens=5).local_hit_tokens == 0
