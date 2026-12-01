import asyncio
import json
import logging
import time
import multiprocessing
import threading
from collections.abc import AsyncIterator
from deepseek_recipe import InferenceChunk
from deepseek_recipe import InferenceFinishReason
from deepseek_recipe import PromptUsage
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.backend import InferenceBackend
from deepinfer_server.engine_rank import AbortCommand
from deepinfer_server.engine_rank import AddCommand
from deepinfer_server.engine_rank import EngineRank
from deepinfer_server.engine_rank import RankConfig
from deepinfer_server.engine_rank import RankStatus
from deepinfer_server.engine_rank import TokenEvent


class BackendError(Exception):
    """The engine failed or rejected a request."""


class DeepInferBackend(InferenceBackend):
    """DeepInfer served online: one engine process per data-parallel rank of one EP group.

    Each request goes to the rank holding the fewest requests; its tokens come back
    through one shared queue that a reader thread fans out to the waiting requests.
    """

    LOGGER_NAME = "deepinfer_server.engine"
    TEMPERATURE_DEFAULT = 1.0
    TOP_P_DEFAULT = 1.0
    SET_LENGTH_REASONS = {"length", "FINISHED_LENGTH_CAPPED"}
    MAP_SCHEMA_TYPES = {"json": "json", "regex": "regex"}
    SCHEMA_ANY_JSON = "{}"
    SET_FAILED_REASONS = {"FINISHED_IGNORED", "FINISHED_SO_FAILED", "FINISHED_VE_FAILED", "FINISHED_PREEMPTED"}

    def __init__(
        self,
        config: RankConfig,
        eos_token_id: int,
        list_thinking_end_ids: list[int],
    ) -> None:
        self._config = config
        self._eos_token_id = eos_token_id
        self._list_thinking_end_ids = list_thinking_end_ids
        self._context = multiprocessing.get_context("spawn")
        self._outbox = self._context.Queue()
        self._list_inboxes = [self._context.Queue() for _ in range(config.dp_size)]
        self._list_processes = []
        self._list_load = [0] * config.dp_size
        self._map_streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue, int]] = {}
        self._set_ready_ranks: set[int] = set()
        self._failure: str | None = None
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read_outbox, daemon=True)

    def start(self) -> None:
        """Spawn the rank processes and the reader of their events."""
        for dp_rank in range(self._config.dp_size):
            process = self._context.Process(
                target=EngineRank.main,
                args=(self._config, dp_rank, self._list_inboxes[dp_rank], self._outbox),
                daemon=False,
            )
            process.start()
            self._list_processes.append(process)
        self._reader.start()

    def is_ready(self) -> bool:
        """Whether every rank has built its engine and none has failed."""
        return self._failure is None and len(self._set_ready_ranks) == self._config.dp_size

    def failure(self) -> str | None:
        """The first rank failure, or None while every rank is healthy."""
        return self._failure

    def describe(self) -> str:
        """Name the backend and its layout."""
        return f"deepinfer ep{self._config.dp_size}dp{self._config.dp_size}"

    async def generate(self, request: GenerationRequest) -> AsyncIterator[InferenceChunk]:
        """Run one request on the least loaded rank and stream its tokens.

        Args:
            request: the encoded request

        Returns:
            an asynchronous iterator of inference chunks

        Raises:
            BackendError: the engine is not ready, failed, or ended the request abnormally
        """
        if not self.is_ready():
            raise BackendError(self._failure or "the engine is starting")
        if request.list_images:
            raise BackendError("images are not served by this backend yet")
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[TokenEvent] = asyncio.Queue()
        with self._lock:
            dp_rank = min(range(self._config.dp_size), key=lambda rank: self._list_load[rank])
            self._list_load[dp_rank] += 1
            self._map_streams[request.request_id] = (loop, events, dp_rank)
        is_finished = False
        dispatch_time = time.monotonic()
        first_token_seconds = None
        num_tokens = 0
        finish_reason = "aborted"
        try:
            self._list_inboxes[dp_rank].put(
                AddCommand(
                    request_id=request.request_id,
                    list_token_ids=request.list_token_ids,
                    map_sampling=self._sampling_arguments(request),
                )
            )
            yield InferenceChunk.ready(
                prompt_usage=PromptUsage(
                    prompt_tokens=request.prompt_tokens,
                    prompt_cache_hit_tokens=0,
                ),
            )
            while True:
                event = await events.get()
                if first_token_seconds is None:
                    first_token_seconds = time.monotonic() - dispatch_time
                num_tokens += 1
                is_eos = event.is_finished and event.token_id == self._eos_token_id
                if event.token_id is not None and event.token_id >= 0 and not is_eos:
                    yield InferenceChunk.tokens([event.token_id])
                if event.is_finished:
                    is_finished = True
                    break
            finish_reason = event.finish_reason
            if event.finish_reason in self.SET_FAILED_REASONS:
                raise BackendError(f"the engine ended the request: {event.finish_reason}")
            is_length = event.finish_reason in self.SET_LENGTH_REASONS
            yield InferenceChunk.finish(
                finish_reason=InferenceFinishReason.Length if is_length else InferenceFinishReason.Stop,
            )
        finally:
            if not is_finished:
                self._list_inboxes[dp_rank].put(AbortCommand(request_id=request.request_id))
            with self._lock:
                self._map_streams.pop(request.request_id, None)
                self._list_load[dp_rank] -= 1
            logging.getLogger(self.LOGGER_NAME).info(
                json.dumps(
                    {
                        "request_id": request.request_id,
                        "dp_rank": dp_rank,
                        "prompt_tokens": request.prompt_tokens,
                        "first_token_seconds": first_token_seconds,
                        "seconds": round(time.monotonic() - dispatch_time, 4),
                        "events": num_tokens,
                        "finish_reason": finish_reason,
                    }
                )
            )

    def _sampling_arguments(self, request: GenerationRequest) -> dict:
        """Translate the request's inference options into DeepInfer's SamplingParams."""
        options = request.inference_options
        map_sampling = {
            "temperature": self.TEMPERATURE_DEFAULT if options.temperature is None else options.temperature,
            "top_p": self.TOP_P_DEFAULT if options.top_p is None else options.top_p,
            "max_tokens": request.max_tokens,
        }
        if options.seed is not None:
            map_sampling["seq_seed"] = options.seed
        constraint = options.output_constraint
        if constraint is not None and constraint.kind in self.MAP_SCHEMA_TYPES:
            map_so_args = {
                "schema_type": self.MAP_SCHEMA_TYPES[constraint.kind],
                "schema": constraint.schema or self.SCHEMA_ANY_JSON,
            }
            if request.starts_in_reasoning:
                map_so_args["trigger_token_ids"] = self._list_thinking_end_ids
            map_sampling["so_args"] = map_so_args
        return map_sampling

    def _read_outbox(self) -> None:
        """Fan the ranks' events out to the requests waiting for them."""
        while True:
            message = self._outbox.get()
            if isinstance(message, RankStatus):
                if message.state == EngineRank.STATE_READY:
                    self._set_ready_ranks.add(message.dp_rank)
                else:
                    self._failure = f"rank {message.dp_rank} failed:\n{message.detail}"
                continue
            for event in message:
                with self._lock:
                    stream = self._map_streams.get(event.request_id)
                if stream is not None:
                    loop, events, _dp_rank = stream
                    loop.call_soon_threadsafe(events.put_nowait, event)
