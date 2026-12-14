"""A failed rank ends the requests in flight instead of leaving them waiting (7bcd0fdc saw a non-streamed chat hang
for over two hours on a B200 node after a prompt rank died, with /health already reporting the failure)."""

import asyncio
import json
import multiprocessing
import os
import queue
import signal
import threading
import time
import pytest
from fastapi.responses import StreamingResponse
from deepinfer_server import deepinfer_backend
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.deepinfer_backend import BackendError
from deepinfer_server.deepinfer_backend import DeepInferBackend
from deepinfer_server.engine_rank import AddCommand
from deepinfer_server.engine_rank import EngineRank
from deepinfer_server.engine_rank import PrefillEvent
from deepinfer_server.engine_rank import RankConfig
from deepinfer_server.engine_rank import RankStatus
from deepinfer_server.engine_rank import TokenEvent
from deepinfer_server.service import Service
from test_guards import CONTEXT_LIMIT
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import make_client

TIMEOUT_SECONDS = 20
ENDED_WITHIN_SECONDS = 5


def silent_rank(config: RankConfig, dp_rank: int, inbox: multiprocessing.Queue, outbox: multiprocessing.Queue) -> None:
    """Report ready, then prefill each request and send one token, and never finish it: an engine that stopped."""
    outbox.put(RankStatus(dp_rank=dp_rank, state=EngineRank.STATE_READY, detail="", pd_role=config.pd_role))
    while True:
        command = inbox.get()
        if isinstance(command, AddCommand):
            outbox.put([PrefillEvent(request_id=command.request_id, cached_tokens=0)])
            outbox.put([TokenEvent(request_id=command.request_id, token_id=7, is_finished=False, finish_reason="",
                                   prompt_len=len(command.list_token_ids))])


@pytest.fixture(params=[False, True], ids=["ep", "pd"])
def backend(request, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(EngineRank, "main", staticmethod(silent_rank))
    fork_context = multiprocessing.get_context("fork")
    monkeypatch.setattr(deepinfer_backend.multiprocessing, "get_context", lambda method: fork_context)
    instance = DeepInferBackend(
        RankConfig(deepinfer_root="/nonexistent", model_path="/nonexistent", dp_size=2, max_model_len=CONTEXT_LIMIT,
                   max_num_seqs=4, max_num_batched_tokens=512, gpu_memory_utilization=0.5),
        eos_token_id=1,
        list_thinking_end_ids=[2],
        is_pd=request.param,
    )
    instance.start()
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while not instance.is_ready():
        assert time.monotonic() < deadline, "the stand-in ranks did not report ready"
        time.sleep(0.05)
    yield instance
    for process in instance._list_processes:
        process.kill()


def wait_for_streams(backend: DeepInferBackend, count: int) -> None:
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while len(backend._map_streams) < count:
        assert time.monotonic() < deadline, "the requests never reached the backend"
        time.sleep(0.02)


def chat_in_thread(client, stream: bool) -> tuple[threading.Thread, dict]:
    result: dict = {}
    body = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "stream": stream}

    def run() -> None:
        # the headers wait for the first token: a body the rank failure ends gets a 500, a stream that had its token
        # ends with the protocol's error
        started = time.monotonic()
        response = client.post(MAP_PATHS["chat_completions"], json=body)
        result.update(status=response.status_code, text=response.text)
        result["seconds"] = time.monotonic() - started

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, result


def report_failure(backend: DeepInferBackend) -> None:
    """What EngineRank.main sends when its step loop raises."""
    backend._outbox.put(RankStatus(dp_rank=0, state=EngineRank.STATE_FAILED, detail="Traceback: forbid_cuda_sync",
                                   pd_role="prompt"))


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_reported_failure_ends_requests_in_flight(backend: DeepInferBackend, stream: bool, monkeypatch) -> None:
    client = make_client(backend)
    first_frames = queue.Queue()
    if stream:
        stream_response = StreamingResponse.stream_response

        async def observe_first_frame(response, send):
            sent = False

            async def observe(message):
                nonlocal sent
                await send(message)
                if not sent and message["type"] == "http.response.body" and message.get("body"):
                    sent = True
                    first_frames.put(True)

            await stream_response(response, observe)

        monkeypatch.setattr(StreamingResponse, "stream_response", observe_first_frame)

    list_calls = [chat_in_thread(client, stream) for _ in range(3)]
    wait_for_streams(backend, 3)
    if stream:
        for _ in list_calls:
            first_frames.get(timeout=TIMEOUT_SECONDS)
    report_failure(backend)
    for thread, result in list_calls:
        thread.join(ENDED_WITHIN_SECONDS)
        assert not thread.is_alive(), "a request still waits after the rank failed"
        if stream:
            # the rank sent a token, so the headers have gone: the stream ends with an error chunk and [DONE]
            assert result.get("status") == 200, result
            list_data = [block.removeprefix("data: ") for block in result["text"].split("\n\n") if block.startswith("data: ")]
            assert json.loads(list_data[-2])["error"]["message"] == Service.ENGINE_FAILED_MESSAGE
            assert list_data[-1] == "[DONE]"
        else:
            assert result.get("status") == 500, result
            assert json.loads(result["text"])["error"]["message"] == Service.ENGINE_FAILED_MESSAGE
    assert not backend._map_streams
    assert backend.failure() is not None and "rank 0 failed" in backend.failure()


def test_silently_dead_rank_is_noticed(backend: DeepInferBackend) -> None:
    """A rank killed by a signal sends no RankStatus; the watchdog reports it and the requests end."""
    client = make_client(backend)
    thread, result = chat_in_thread(client, stream=False)
    wait_for_streams(backend, 1)
    os.kill(backend._list_processes[0].pid, signal.SIGKILL)
    thread.join(ENDED_WITHIN_SECONDS)
    assert not thread.is_alive(), "the request still waits after its rank was killed"
    assert result.get("status") == 500, result
    assert "exit code -9" in backend.failure()
    assert client.get("/health").status_code != 200


def test_requests_after_the_failure_are_refused(backend: DeepInferBackend) -> None:
    report_failure(backend)
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while backend.failure() is None:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    response = make_client(backend).post(MAP_PATHS["chat_completions"], json={
        "model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
    assert response.status_code >= 500


def test_a_waiting_flush_is_answered(backend: DeepInferBackend) -> None:
    async def flush_then_fail() -> str:
        task = asyncio.ensure_future(backend.flush_cache())
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while not backend._list_flush_waiters:
            assert time.monotonic() < deadline
            await asyncio.sleep(0.02)
        report_failure(backend)
        with pytest.raises(BackendError) as caught:
            await asyncio.wait_for(task, ENDED_WITHIN_SECONDS)
        return str(caught.value)

    assert "failed" in asyncio.run(flush_then_fail())


def test_registration_after_the_failure_raises(backend: DeepInferBackend) -> None:
    """The race: a request that registers after the sweep is refused under the same lock, not left waiting."""
    backend._fail_in_flight("completion rank 1 failed:\nboom")

    async def one() -> None:
        request = GenerationRequest(
            request_id="late", list_token_ids=[5, 6], inference_options=None, prompt_tokens=2, max_tokens=4,  # type: ignore[arg-type]
            system_fingerprint="t", starts_in_reasoning=False, is_answer_kept=False, list_images=[],
        )
        stream = backend._run(request=request, map_sampling={"max_tokens": 4}, use_prefix_cache=False)
        with pytest.raises(BackendError, match="completion rank 1 failed"):
            await stream.__anext__()

    asyncio.run(one())
    assert "late" not in backend._map_streams
