import asyncio
import json
import logging
import time
import multiprocessing
import threading
from collections.abc import AsyncIterator
from dataclasses import replace
from deepseek_recipe import InferenceChunk
from deepseek_recipe import InferenceFinishReason
from deepseek_recipe import PromptUsage
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.backend import InferenceBackend
from deepinfer_server.engine_rank import AbortCommand
from deepinfer_server.engine_rank import AddCommand
from deepinfer_server.engine_rank import EngineRank
from deepinfer_server.engine_rank import FlushCommand
from deepinfer_server.engine_rank import FlushEvent
from deepinfer_server.engine_rank import PrefillEvent
from deepinfer_server.engine_rank import RankConfig
from deepinfer_server.engine_rank import RankStatus
from deepinfer_server.engine_rank import TokenEvent


class BackendError(RuntimeError):
    """The engine failed or rejected a request."""


class DeepInferBackend(InferenceBackend):
    """DeepInfer served online: one engine process per data-parallel rank of one EP group.

    Each request goes to the rank holding the fewest requests; its tokens come back
    through one shared queue that a reader thread fans out to the waiting requests.

    With is_pd, two EP groups of config.dp_size ranks share the node: prompt ranks on the
    first GPUs, completion ranks on the next. A request is prefilled on the prompt rank with
    the fewest prefills in flight and decoded on the completion rank holding the fewest
    requests; Mooncake moves its KV between them. An abort goes to both.
    """

    LOGGER_NAME = "deepinfer_server.engine"
    TEMPERATURE_DEFAULT = 1.0
    TOP_P_DEFAULT = 1.0
    SET_LENGTH_REASONS = {"length", "FINISHED_LENGTH_CAPPED"}
    MAP_SCHEMA_TYPES = {"json": "json", "regex": "regex"}
    SCHEMA_ANY_JSON = "{}"
    SET_FAILED_REASONS = {"FINISHED_IGNORED", "FINISHED_SO_FAILED", "FINISHED_VE_FAILED", "FINISHED_PREEMPTED"}
    PD_MASTER_PORT_PROMPT = 29610
    PD_MASTER_PORT_COMPLETION = 29710

    def __init__(
        self,
        config: RankConfig,
        eos_token_id: int,
        list_thinking_end_ids: list[int],
        is_pd: bool = False,
    ) -> None:
        self._config = config
        self._is_pd = is_pd
        if is_pd:
            self._list_rank_configs = [
                replace(config, pd_role=EngineRank.ROLE_PROMPT, device_offset=0, master_port=self.PD_MASTER_PORT_PROMPT),
                replace(config, pd_role=EngineRank.ROLE_COMPLETION, device_offset=config.dp_size, master_port=self.PD_MASTER_PORT_COMPLETION),
            ]
        else:
            self._list_rank_configs = [config]
        self._num_ranks = config.dp_size * len(self._list_rank_configs)
        self._list_prefill_load = [0] * config.dp_size
        self._list_flush_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = []
        self._eos_token_id = eos_token_id
        self._list_thinking_end_ids = list_thinking_end_ids
        self._context = multiprocessing.get_context("spawn")
        self._outbox = self._context.Queue()
        self._list_inboxes = [self._context.Queue() for _ in range(self._num_ranks)]
        self._list_processes = []
        self._list_load = [0] * config.dp_size
        self._map_streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue, int]] = {}
        self._set_ready_ranks: set[tuple[str, int]] = set()
        self._failure: str | None = None
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read_outbox, daemon=True)

    def start(self) -> None:
        """Spawn the rank processes and the reader of their events."""
        for instance, rank_config in enumerate(self._list_rank_configs):
            for dp_rank in range(self._config.dp_size):
                process = self._context.Process(
                    target=EngineRank.main,
                    args=(rank_config, dp_rank, self._list_inboxes[instance * self._config.dp_size + dp_rank], self._outbox),
                    daemon=False,
                )
                process.start()
                self._list_processes.append(process)
        self._reader.start()

    def is_ready(self) -> bool:
        """Whether every rank has built its engine and none has failed."""
        return self._failure is None and len(self._set_ready_ranks) == self._num_ranks

    def failure(self) -> str | None:
        """The first rank failure, or None while every rank is healthy."""
        return self._failure

    def describe(self) -> str:
        """Name the backend and its layout."""
        size = self._config.dp_size
        if self._is_pd:
            return f"deepinfer pd prompt ep{size}dp{size} + completion ep{size}dp{size}"
        return f"deepinfer ep{size}dp{size}"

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
        map_sampling = self._sampling_arguments(request)
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[TokenEvent] = asyncio.Queue()
        prompt_rank = None
        with self._lock:
            dp_rank = min(range(self._config.dp_size), key=lambda rank: self._list_load[rank])
            self._list_load[dp_rank] += 1
            if self._is_pd:
                prompt_rank = min(range(self._config.dp_size), key=lambda rank: self._list_prefill_load[rank])
                self._list_prefill_load[prompt_rank] += 1
            self._map_streams[request.request_id] = (loop, events, dp_rank)
        list_abort_inboxes = (
            [self._list_inboxes[prompt_rank], self._list_inboxes[self._config.dp_size + dp_rank]]
            if prompt_rank is not None
            else [self._list_inboxes[dp_rank]]
        )
        is_prefilling = prompt_rank is not None
        is_finished = False
        dispatch_time = time.monotonic()
        first_token_seconds = None
        num_tokens = 0
        finish_reason = "aborted"
        cached_tokens = 0
        try:
            self._list_inboxes[dp_rank if prompt_rank is None else prompt_rank].put(
                AddCommand(
                    request_id=request.request_id,
                    list_token_ids=request.list_token_ids,
                    map_sampling=map_sampling,
                    decode_rank=None if prompt_rank is None else dp_rank,
                )
            )
            event = await events.get()
            if isinstance(event, PrefillEvent):
                cached_tokens = event.cached_tokens
            yield InferenceChunk.ready(
                prompt_usage=PromptUsage(
                    prompt_tokens=request.prompt_tokens,
                    prompt_cache_hit_tokens=cached_tokens,
                ),
            )
            while True:
                if isinstance(event, PrefillEvent):
                    event = await events.get()
                    continue
                if is_prefilling:
                    is_prefilling = False
                    with self._lock:
                        self._list_prefill_load[prompt_rank] -= 1
                if first_token_seconds is None:
                    first_token_seconds = time.monotonic() - dispatch_time
                num_tokens += 1
                is_eos = event.is_finished and event.token_id == self._eos_token_id
                if event.token_id is not None and event.token_id >= 0 and not is_eos:
                    yield InferenceChunk.tokens([event.token_id])
                if event.is_finished:
                    is_finished = True
                    break
                event = await events.get()
            finish_reason = event.finish_reason
            if event.finish_reason in self.SET_FAILED_REASONS:
                raise BackendError(f"the engine ended the request: {event.finish_reason}")
            is_length = event.finish_reason in self.SET_LENGTH_REASONS
            yield InferenceChunk.finish(
                finish_reason=InferenceFinishReason.Length if is_length else InferenceFinishReason.Stop,
            )
        finally:
            if not is_finished:
                for inbox in list_abort_inboxes:
                    inbox.put(AbortCommand(request_id=request.request_id))
            with self._lock:
                self._map_streams.pop(request.request_id, None)
                self._list_load[dp_rank] -= 1
                if is_prefilling:
                    self._list_prefill_load[prompt_rank] -= 1
            logging.getLogger(self.LOGGER_NAME).info(
                json.dumps(
                    {
                        "request_id": request.request_id,
                        "dp_rank": dp_rank,
                        "prompt_rank": prompt_rank,
                        "prompt_tokens": request.prompt_tokens,
                        "cached_tokens": cached_tokens,
                        "first_token_seconds": first_token_seconds,
                        "seconds": round(time.monotonic() - dispatch_time, 4),
                        "events": num_tokens,
                        "finish_reason": finish_reason,
                    }
                )
            )

    async def flush_cache(self) -> int:
        """Drop every cached prefix; the store is shared by all ranks, so rank 0 does it.

        Returns:
            the cache objects removed

        Raises:
            BackendError: the engine is not ready, or the store refused
        """
        if not self.is_ready():
            raise BackendError(self._failure or "the engine is starting")
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        with self._lock:
            self._list_flush_waiters.append((loop, future))
        self._list_inboxes[0].put(FlushCommand())
        event = await future
        if event.num_removed < 0:
            raise BackendError(f"prefix cache flush failed: {event.detail}")
        return event.num_removed

    def layout(self) -> str:
        """The deployment layout /info reports: 4P+4D, or EP8DP8."""
        size = self._config.dp_size
        return f"{size}P+{size}D" if self._is_pd else f"EP{size}DP{size}"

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
            if isinstance(message, FlushEvent):
                with self._lock:
                    list_waiters = self._list_flush_waiters
                    self._list_flush_waiters = []
                for loop, future in list_waiters:
                    loop.call_soon_threadsafe(future.set_result, message)
                continue
            if isinstance(message, RankStatus):
                if message.state == EngineRank.STATE_READY:
                    self._set_ready_ranks.add((message.pd_role, message.dp_rank))
                else:
                    self._failure = f"{message.pd_role} rank {message.dp_rank} failed:\n{message.detail}"
                continue
            for event in message:
                with self._lock:
                    stream = self._map_streams.get(event.request_id)
                if stream is not None:
                    loop, events, _dp_rank = stream
                    loop.call_soon_threadsafe(events.put_nowait, event)
