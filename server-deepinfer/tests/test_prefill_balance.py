"""Prompt ranks chosen by the prompt tokens each still has to compute (Raven, 9 Dec 2026: in a burst on the p3d5
deployment rank 0 prefilled 26k tokens a step and rank 1 2.6k, every rank waiting for the slowest)."""

import asyncio
import multiprocessing
import time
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
    assert index.estimate_hit(first) == 0
    index.record(first)
    assert len(index) == 5, "only full blocks are kept"
    assert index.estimate_hit(first) == 5 * BLOCK
    # the next turn: the same start, then new tokens
    assert index.estimate_hit(first + prompt(1000, 4 * BLOCK)) == 5 * BLOCK
    # a change inside block 2 keeps blocks 0 and 1 only, since every block's key covers all before it
    changed = list(first)
    changed[2 * BLOCK + 1] = -1
    assert index.estimate_hit(changed) == 2 * BLOCK
    assert index.estimate_hit(prompt(500, 3 * BLOCK)) == 0


def test_index_forgets_the_least_recently_used_blocks() -> None:
    index = PrefixIndex(block_tokens=BLOCK, max_blocks=4)
    old = prompt(0, 2 * BLOCK)
    index.record(old)
    index.record(prompt(1000, 2 * BLOCK))
    assert index.estimate_hit(old) == 2 * BLOCK, "a hit marks the blocks used"
    index.record(prompt(2000, 2 * BLOCK))
    assert len(index) == 4
    assert index.estimate_hit(old) == 2 * BLOCK
    assert index.estimate_hit(prompt(1000, 2 * BLOCK)) == 0


def test_index_refuses_empty_sizes() -> None:
    with pytest.raises(ValueError):
        PrefixIndex(block_tokens=0)


# 2. the balancer


def test_tokens_balance_follows_the_tokens_left_to_compute() -> None:
    balancer = PrefillBalancer(num_ranks=3, index=PrefixIndex(block_tokens=BLOCK))
    context = prompt(0, 40 * BLOCK)
    balancer.record_answer(context)
    # a continuation of a cached context costs its new tokens only; a cold prompt costs all of it
    warm = balancer.estimate(context + prompt(5000, 2 * BLOCK), prompt_tokens=42 * BLOCK)
    cold = balancer.estimate(prompt(9000, 20 * BLOCK), prompt_tokens=20 * BLOCK)
    assert (warm, cold) == (2 * BLOCK, 20 * BLOCK)
    assert balancer.assign(cold) == 0
    assert balancer.assign(warm) == 1
    # rank 2 is empty, then rank 1 holds the fewest tokens though it holds a request as rank 2 now does
    assert balancer.assign(warm) == 2
    assert balancer.assign(warm) == 1
    assert balancer.list_tokens == [20 * BLOCK, 4 * BLOCK, 2 * BLOCK]
    # the engine's own count replaces the estimate, and the end of the prefill releases it
    charged = balancer.correct(rank=0, charged=cold, prompt_tokens=20 * BLOCK, cached_tokens=18 * BLOCK)
    assert charged == 2 * BLOCK
    assert balancer.list_tokens == [2 * BLOCK, 4 * BLOCK, 2 * BLOCK]
    balancer.release(rank=0, charged=charged)
    assert balancer.list_tokens[0] == 0 and balancer.list_requests == [0, 2, 1]


def test_requests_balance_counts_prefills_only() -> None:
    balancer = PrefillBalancer(num_ranks=2, index=None)
    long_prompt = prompt(0, 64 * BLOCK)
    assert balancer.estimate(long_prompt, prompt_tokens=len(long_prompt)) == len(long_prompt)
    assert balancer.assign(len(long_prompt)) == 0
    assert balancer.assign(1) == 1
    assert balancer.assign(1) == 0, "the fewest prefills, whatever their tokens"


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
