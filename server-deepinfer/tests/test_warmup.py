"""CPU test of the DeepInfer backend's start-up warm-up, with forked stand-in ranks instead of engines."""

import logging
import multiprocessing
import os
import time
from pathlib import Path
import pytest
from deepseek_recipe import Tokenizer
from fastapi.testclient import TestClient
from deepinfer_server import deepinfer_backend
from deepinfer_server.backend import MockBackend
from deepinfer_server.deepinfer_backend import DeepInferBackend
from deepinfer_server.deepinfer_backend import WarmupConfig
from deepinfer_server.engine_rank import AddCommand
from deepinfer_server.engine_rank import EngineRank
from deepinfer_server.engine_rank import PrefillEvent
from deepinfer_server.engine_rank import RankConfig
from deepinfer_server.engine_rank import RankStatus
from deepinfer_server.engine_rank import TokenEvent
from deepinfer_server.service import Service
from deepinfer_server.service import ServiceConfig

DP_SIZE = 2
DECODE_BATCH = 3
LIST_LENGTHS = [64, 256, 4096]
MAX_MODEL_LEN = 1024
READY_DELAY_SECONDS = 0.5
TIMEOUT_SECONDS = 60
IMAGES_ENV = "STAND_IN_WARMUP_IMAGES"
TOKENIZER_PATH = Path(__file__).resolve().parents[2] / "static" / "tokenizers" / "v41" / "tokenizer.json"


def stand_in_rank(config: RankConfig, dp_rank: int, inbox: multiprocessing.Queue, outbox: multiprocessing.Queue) -> None:
    """Report ready after a delay, then answer each request with max_tokens tokens; a cached warm-up request is refused.

    IMAGES_ENV sets what the ranks do with images: "mixed", completion rank 1 does not take image token ids; "fail",
    every request with an image is refused, as a handoff a completion engine rejects is.
    """
    time.sleep(READY_DELAY_SECONDS)
    mode = os.environ.get(IMAGES_ENV, "")
    is_taking_images = not (mode == "mixed" and config.pd_role == EngineRank.ROLE_COMPLETION and dp_rank == 1)
    outbox.put(
        RankStatus(
            dp_rank=dp_rank,
            state=EngineRank.STATE_READY,
            detail="",
            pd_role=config.pd_role,
            accepts_image_tokens=is_taking_images,
        )
    )
    while True:
        command = inbox.get()
        if not isinstance(command, AddCommand):
            continue
        if command.list_image_bytes and mode == "fail":
            outbox.put([TokenEvent(command.request_id, None, True, EngineRank.FINISH_ADD_REFUSED, 0, detail="rejected")])
            continue
        outbox.put([PrefillEvent(request_id=command.request_id, cached_tokens=0)])
        num_tokens = command.map_sampling["max_tokens"]
        is_refused = command.request_id.startswith("warmup-") and (command.use_prefix_cache or not command.map_sampling.get("ignore_eos"))
        outbox.put(
            [
                TokenEvent(
                    request_id=command.request_id,
                    token_id=7,
                    is_finished=index == num_tokens - 1,
                    finish_reason=("FINISHED_IGNORED" if is_refused else "FINISHED_LENGTH_CAPPED") if index == num_tokens - 1 else "",
                    prompt_len=len(command.list_token_ids),
                )
                for index in range(num_tokens)
            ]
        )


class StandInTokenizer:
    def encode(self, text: str) -> list[int]:
        return [len(text)]


class RecordHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.list_messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.list_messages.append(record.getMessage())


@pytest.fixture(autouse=True)
def without_deployment_prefix_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deployment image exports DEEPINFER_MOONCAKE_PREFIX_CACHE=1, which adds a phase these stand-ins don't answer."""
    monkeypatch.delenv("DEEPINFER_MOONCAKE_PREFIX_CACHE", raising=False)


@pytest.fixture
def pd_images(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> DeepInferBackend:
    """A P/D backend serving images over stand-in ranks, in the IMAGES_ENV mode the test names."""
    monkeypatch.setenv(IMAGES_ENV, request.param)
    monkeypatch.setattr(EngineRank, "main", staticmethod(stand_in_rank))
    fork_context = multiprocessing.get_context("fork")
    monkeypatch.setattr(deepinfer_backend.multiprocessing, "get_context", lambda method: fork_context)
    config = RankConfig(
        deepinfer_root="/nonexistent",
        model_path="/nonexistent",
        dp_size=DP_SIZE,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=DECODE_BATCH,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.5,
    )
    instance = DeepInferBackend(
        config,
        eos_token_id=1,
        list_thinking_end_ids=[2],
        is_pd=True,
        is_serving_images=True,
        warmup=WarmupConfig(list_prefill_lengths=LIST_LENGTHS, decode_batch=DECODE_BATCH, decode_prompt_tokens=32),
    )
    yield instance
    for process in instance._list_processes:
        process.kill()


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> DeepInferBackend:
    monkeypatch.setattr(EngineRank, "main", staticmethod(stand_in_rank))
    fork_context = multiprocessing.get_context("fork")
    monkeypatch.setattr(deepinfer_backend.multiprocessing, "get_context", lambda method: fork_context)
    config = RankConfig(
        deepinfer_root="/nonexistent",
        model_path="/nonexistent",
        dp_size=DP_SIZE,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=DECODE_BATCH,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.5,
    )
    instance = DeepInferBackend(
        config,
        eos_token_id=1,
        list_thinking_end_ids=[2],
        is_pd=request.param,
        warmup=WarmupConfig(list_prefill_lengths=LIST_LENGTHS, decode_batch=DECODE_BATCH, decode_prompt_tokens=32),
    )
    yield instance
    for process in instance._list_processes:
        process.kill()


def wait_until(predicate: object) -> None:
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError("the backend did not get there in time")
        time.sleep(0.05)


@pytest.mark.parametrize("backend", [False, True], indirect=True, ids=["ep", "pd"])
def test_ready_only_after_the_warmup(backend: DeepInferBackend) -> None:
    handler = RecordHandler()
    logging.getLogger(DeepInferBackend.LOGGER_NAME).addHandler(handler)
    logging.getLogger(DeepInferBackend.LOGGER_NAME).setLevel(logging.INFO)
    service = Service(
        config=ServiceConfig(
            served_model_name="m",
            list_model_aliases=[],
            api_key=None,
            context_limit=MAX_MODEL_LEN,
            heartbeat_seconds=15.0,
            deployment="test",
            map_info={},
        ),
        backend=backend,
        tokenizer=Tokenizer.from_file(str(TOKENIZER_PATH)),
    )
    client = TestClient(service.build_app())
    assert backend.warmup_report()["state"] == "pending"
    assert backend.warmup_report()["prefill_lengths"] == [64, 256], "lengths past the context are left out"
    backend.start()
    assert client.get("/health").status_code == 503
    wait_until(backend.is_ready)
    report = client.get("/info").json()["warmup"]
    assert report["state"] == "done", report
    assert report["seconds"] is not None
    assert client.get("/health").json()["status"] == "ok"
    num_warmup = sum('"request_id": "warmup-' in message for message in handler.list_messages)
    assert num_warmup == DP_SIZE * (len(report["prefill_lengths"]) + DECODE_BATCH)


def test_mock_backend_reports_no_warmup() -> None:
    assert MockBackend(tokenizer=StandInTokenizer(), token_interval_seconds=0.0).warmup_report() is None


def ready_with_messages(backend: DeepInferBackend) -> list[str]:
    handler = RecordHandler()
    logging.getLogger(DeepInferBackend.LOGGER_NAME).addHandler(handler)
    logging.getLogger(DeepInferBackend.LOGGER_NAME).setLevel(logging.INFO)
    try:
        backend.start()
        wait_until(backend.is_ready)
    finally:
        logging.getLogger(DeepInferBackend.LOGGER_NAME).removeHandler(handler)
    return handler.list_messages


@pytest.mark.parametrize("pd_images", ["all"], indirect=True)
def test_pd_warms_up_images_when_every_completion_rank_takes_them(pd_images: DeepInferBackend) -> None:
    list_messages = ready_with_messages(pd_images)
    assert pd_images.serves_images()
    assert any('"warmup": "image", "sides"' in message for message in list_messages)
    assert pd_images.warmup_report()["state"] == "done"


@pytest.mark.parametrize("pd_images", ["mixed"], indirect=True)
def test_pd_serves_no_images_when_one_completion_rank_does_not_take_them(pd_images: DeepInferBackend) -> None:
    """Two completion ranks, one without image support: no images, whichever reports first, and no image warm-up."""
    list_messages = ready_with_messages(pd_images)
    assert not pd_images.serves_images()
    assert not any('"warmup": "image"' in message for message in list_messages)


@pytest.mark.parametrize("pd_images", ["fail"], indirect=True)
def test_a_failed_pd_image_warmup_turns_images_off(pd_images: DeepInferBackend) -> None:
    """Under P/D an image warm-up that fails turns images off, says why in the report, and lets the warm-up finish,
    so later phases (the prefix cache's) still run and image requests get a 400 instead of failing one by one."""
    list_messages = ready_with_messages(pd_images)
    report = pd_images.warmup_report()
    assert report["state"] == "done", report
    assert report["detail"].startswith("images turned off")
    assert not pd_images.serves_images()
    assert any('"images": "off"' in message for message in list_messages)


@pytest.mark.parametrize("backend", [False], indirect=True, ids=["ep"])
def test_a_warmup_that_raises_ends_failed_with_its_reason(backend: DeepInferBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Any exception from a warm-up phase, not only a BackendError, ends the warm-up as failed with the reason, so the
    backend reports ready and /health says why instead of answering 503 for good."""

    async def raise_error() -> None:
        raise ModuleNotFoundError("No module named 'PIL'")

    monkeypatch.setattr(backend, "_warm_up_phases", raise_error)
    backend.start()
    wait_until(backend.is_ready)
    report = backend.warmup_report()
    assert (report["state"], report["detail"]) == ("failed", "ModuleNotFoundError: No module named 'PIL'")


@pytest.mark.parametrize("pd_images", ["all"], indirect=True)
def test_a_pd_image_warmup_error_of_its_own_keeps_images_on(pd_images: DeepInferBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under P/D, an image warm-up that fails for a reason of its own (a missing PIL), not the engine's, leaves images
    on, says why in the report, and lets the warm-up finish."""

    async def raise_error(rng, side: int) -> None:
        raise ModuleNotFoundError("No module named 'PIL'")

    monkeypatch.setattr(pd_images, "_drain_image_warmup", raise_error)
    ready_with_messages(pd_images)
    report = pd_images.warmup_report()
    assert report["state"] == "done", report
    assert report["detail"] == "the image warm-up failed under P/D: ModuleNotFoundError: No module named 'PIL'"
    assert pd_images.serves_images()
