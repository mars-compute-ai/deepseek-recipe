import ast
import asyncio
import json
import logging
import random
import time
import multiprocessing
import os
import threading
import uuid
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass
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
from deepinfer_server.engine_rank import LogprobsCommand
from deepinfer_server.engine_rank import PrefillEvent
from deepinfer_server.engine_rank import RankConfig
from deepinfer_server.engine_rank import RankStatus
from deepinfer_server.engine_rank import TokenEvent
from deepinfer_server.prefill_balance import PrefillBalancer
from deepinfer_server.prefill_balance import PrefillPlan
from deepinfer_server.prefill_balance import PrefixIndex


class BackendError(RuntimeError):
    """The engine failed or rejected a request."""


@dataclass(frozen=True)
class WarmupConfig:
    """The internal requests the backend runs before it reports ready, so every kernel shape the benchmarks reach is compiled.

    Attributes:
        list_prefill_lengths: prompt lengths prefilled once on every prompt rank, one per TTFT bucket
        decode_batch: the requests per decode rank the decode wave starts with; they finish one by one,
            so decode steps run at every batch size from it down to 1
        decode_prompt_tokens: the prompt length of each decode-wave request
    """

    list_prefill_lengths: list[int]
    decode_batch: int
    decode_prompt_tokens: int = 1024


@dataclass
class WarmupReport:
    """What the warm-up did, as /health and /info report it.

    Attributes:
        state: off, pending, running, done or failed
        list_prefill_lengths: the prompt lengths prefilled on every prompt rank
        decode_batch: the requests per decode rank of the decode wave
        seconds: how long the warm-up took, None until it ends
        detail: why it failed, or under P/D why images were turned off; empty otherwise
    """

    state: str
    list_prefill_lengths: list[int]
    decode_batch: int
    seconds: float | None = None
    detail: str = ""

    def to_dict(self) -> dict:
        """The report as JSON-ready fields."""
        return {
            "state": self.state,
            "prefill_lengths": self.list_prefill_lengths,
            "decode_batch": self.decode_batch,
            "seconds": self.seconds,
            "detail": self.detail,
        }


class HandoffLogprobsJoin:
    """Under P/D, pairs the tokens a completion rank admits with the log probabilities their prompt rank sampled them with.

    The two ranks report through one queue in no fixed order, so a request's events are held, in order,
    from an admitted token until its prompt rank's is_handed_off event arrives.
    """

    def __init__(self) -> None:
        self._list_handed_off: deque[TokenEvent] = deque()
        self._list_held: deque[TokenEvent] = deque()

    def is_holding(self) -> bool:
        """Whether an admitted token waits for its log probabilities."""
        return bool(self._list_held)

    def push(self, event: TokenEvent) -> list[TokenEvent]:
        """Take one event of the request and return the events now ready, in order.

        Raises:
            BackendError: the prompt rank's token and the completion rank's admitted token differ
        """
        if event.is_handed_off:
            self._list_handed_off.append(event)
        else:
            self._list_held.append(event)
        list_ready = []
        while self._list_held:
            held = self._list_held[0]
            if held.is_admitted:
                if not self._list_handed_off:
                    break
                handed_off = self._list_handed_off.popleft()
                if handed_off.token_id != held.token_id:
                    raise BackendError(
                        f"the prompt rank sampled token {handed_off.token_id} and the completion rank admitted {held.token_id}"
                    )
                held = replace(held, logprob=handed_off.logprob, list_top_logprobs=handed_off.list_top_logprobs)
            self._list_held.popleft()
            list_ready.append(held)
        return list_ready


class DeepInferBackend(InferenceBackend):
    """DeepInfer served online: one engine process per data-parallel rank of one EP group.

    Each request goes to the rank holding the fewest requests; its tokens come back
    through one shared queue that a reader thread fans out to the waiting requests.

    With is_pd, two EP groups share the node: prompt_dp_size prompt ranks on the first GPUs,
    config.dp_size completion ranks on the next. A request is prefilled on the prompt rank with
    the fewest prefills in flight, or with prefill_balance "tokens" the fewest prompt tokens left to
    compute, a continuation going back to the rank that prefilled its start unless that rank has more than
    prefill_affinity_slack_tokens beyond the least loaded one (None: no affinity), and decoded on the completion rank holding the fewest requests; Mooncake moves its KV
    between them. An abort goes to both.
    """

    LIST_PREFILL_BALANCES = ("requests", "tokens")

    LOGGER_NAME = "deepinfer_server.engine"
    TEMPERATURE_DEFAULT = 1.0
    TOP_P_DEFAULT = 1.0
    SET_LENGTH_REASONS = {"length", "FINISHED_LENGTH_CAPPED"}
    MAP_SCHEMA_TYPES = {"json": "json", "regex": "regex"}
    SCHEMA_ANY_JSON = "{}"
    SET_FAILED_REASONS = {
        "FINISHED_IGNORED",
        "FINISHED_SO_FAILED",
        "FINISHED_VE_FAILED",
        "FINISHED_PREEMPTED",
        EngineRank.FINISH_ADD_REFUSED,
        EngineRank.FINISH_ENGINE_ABORTED,
    }
    # the largest top_logprobs the protocols accept, which every rank's sampler must return
    TOP_LOGPROBS_MAX = 20
    # how long an admitted token waits for its prompt rank's log probabilities, which follow within a step
    HANDOFF_LOGPROBS_TIMEOUT_SECONDS = 30.0
    RANK_FAILED_REASON = "FINISHED_RANK_FAILED"
    """The end the backend itself gives every request in flight when a rank fails: no engine event will come for them."""
    WATCHDOG_INTERVAL_SECONDS = 1.0
    PD_MASTER_PORT_PROMPT = 29610
    PD_MASTER_PORT_COMPLETION = 29710
    WARMUP_PREFILL_MAX_TOKENS = 16
    WARMUP_DECODE_MIN_TOKENS = 8
    WARMUP_DECODE_STRIDE_TOKENS = 4
    WARMUP_TOKEN_ID_LOW = 1000
    WARMUP_TOKEN_ID_HIGH = 100000
    WARMUP_SEED = 1201
    WARMUP_PREFIX_TOKENS = 1024
    WARMUP_PREFIX_TRIES = 50
    WARMUP_PREFIX_RETRY_SECONDS = 0.1
    IMAGE_TOKEN_ID = 129264
    WARMUP_IMAGE_SIDES = (448, 1288)
    """Square warm-up images: a small one and one at the 1024-token cap, so the vision kernels compile both ways."""

    def __init__(
        self,
        config: RankConfig,
        eos_token_id: int,
        list_thinking_end_ids: list[int],
        is_pd: bool = False,
        warmup: WarmupConfig | None = None,
        prompt_dp_size: int | None = None,
        is_serving_images: bool = False,
        prefill_balance: str = "requests",
        prefill_affinity_slack_tokens: int | None = PrefillBalancer.AFFINITY_SLACK_TOKENS_DEFAULT,
    ) -> None:
        if prefill_balance not in self.LIST_PREFILL_BALANCES:
            raise ValueError(f"prefill_balance must be one of {self.LIST_PREFILL_BALANCES}, got {prefill_balance!r}")
        self._config = config
        # images reach the prompt ranks' vision encoder only when the launch asks for it; otherwise the service
        # refuses image requests with a 400 before any fetch
        self._is_serving_images = is_serving_images
        # decided on first use, from DEEPINFER_SAMPLING_PENALTIES and the DeepInfer checkout
        self._is_serving_sampling_adjustments: bool | None = None
        self._is_pd = is_pd
        # under P/D: whether every completion rank reported so far takes image token ids; None before the first
        self._is_completion_taking_images: bool | None = None
        # the prompt instance's ranks under P/D, equal to the completion instance's unless set
        self._prompt_dp_size = prompt_dp_size or config.dp_size
        self._warmup = warmup
        self._warmup_report = WarmupReport(
            state="off" if warmup is None else "pending",
            list_prefill_lengths=[] if warmup is None else self._warmup_lengths(warmup, config),
            decode_batch=0 if warmup is None else warmup.decode_batch,
        )
        self._ranks_ready = threading.Event()
        if is_pd:
            self._list_rank_configs = [
                replace(
                    config,
                    dp_size=self._prompt_dp_size,
                    pd_role=EngineRank.ROLE_PROMPT,
                    device_offset=0,
                    master_port=self.PD_MASTER_PORT_PROMPT,
                ),
                replace(
                    config,
                    pd_role=EngineRank.ROLE_COMPLETION,
                    device_offset=self._prompt_dp_size,
                    master_port=self.PD_MASTER_PORT_COMPLETION,
                ),
            ]
        else:
            self._list_rank_configs = [config]
        self._num_ranks = sum(rank_config.dp_size for rank_config in self._list_rank_configs)
        # a completion rank's inbox follows the prompt ranks' under P/D
        self._completion_inbox_offset = self._prompt_dp_size if is_pd else 0
        self._balancer = PrefillBalancer(
            num_ranks=self._prompt_dp_size,
            index=PrefixIndex() if prefill_balance == "tokens" else None,
            affinity_slack_tokens=prefill_affinity_slack_tokens,
        )
        self._list_flush_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = []
        self._eos_token_id = eos_token_id
        self._list_thinking_end_ids = list_thinking_end_ids
        self._context = multiprocessing.get_context("spawn")
        self._outbox = self._context.Queue()
        self._list_inboxes = [self._context.Queue() for _ in range(self._num_ranks)]
        self._list_processes = []
        # (pd role, dp rank) of each process in _list_processes, for the watchdog's failure notice
        self._list_process_ranks: list[tuple[str, int]] = []
        self._list_load = [0] * config.dp_size
        self._map_streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue, int]] = {}
        self._set_ready_ranks: set[tuple[str, int]] = set()
        # the smallest top-logprob capacity a ready rank reported, None until one does
        self._min_top_logprobs: int | None = None
        self._failure: str | None = None
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read_outbox, daemon=True)
        self._warmer = threading.Thread(target=self._warm_up, daemon=True, name="warmup")
        self._watchdog = threading.Thread(target=self._watch_processes, daemon=True, name="rank-watchdog")

    @staticmethod
    def _warmup_lengths(warmup: WarmupConfig, config: RankConfig) -> list[int]:
        """The configured prefill lengths that fit the context with the warm-up's output."""
        return [
            length
            for length in sorted(warmup.list_prefill_lengths)
            if length + DeepInferBackend.WARMUP_PREFILL_MAX_TOKENS <= config.max_model_len
        ]

    def start(self) -> None:
        """Spawn the rank processes and the reader of their events."""
        if self._is_pd:
            # prompt ranks pre-open to every completion rank, which may be a different number than their own
            os.environ["DEEPINFER_PD_NUM_COMPLETION_RANKS"] = str(self._config.dp_size)
        inbox_offset = 0
        for rank_config in self._list_rank_configs:
            for dp_rank in range(rank_config.dp_size):
                process = self._context.Process(
                    target=EngineRank.main,
                    args=(rank_config, dp_rank, self._list_inboxes[inbox_offset + dp_rank], self._outbox),
                    daemon=False,
                )
                process.start()
                self._list_processes.append(process)
                self._list_process_ranks.append((rank_config.pd_role, dp_rank))
            inbox_offset += rank_config.dp_size
        self._reader.start()
        self._watchdog.start()
        if self._warmup is not None:
            self._warmer.start()

    def _engine_is_up(self) -> bool:
        """Whether every rank has built its engine and none has failed."""
        return self._failure is None and len(self._set_ready_ranks) == self._num_ranks

    def is_ready(self) -> bool:
        """Whether the engine is up and its warm-up, when configured, has ended."""
        return self._engine_is_up() and self._warmup_report.state in ("off", "done", "failed")

    def warmup_report(self) -> dict | None:
        """The warm-up's state and what it ran."""
        return self._warmup_report.to_dict()

    def failure(self) -> str | None:
        """The first rank failure, or None while every rank is healthy."""
        return self._failure

    def describe(self) -> str:
        """Name the backend and its layout."""
        size = self._config.dp_size
        if self._is_pd:
            prompt_size = self._prompt_dp_size
            return f"deepinfer pd prompt ep{prompt_size}dp{prompt_size} + completion ep{size}dp{size}"
        return f"deepinfer ep{size}dp{size}"

    def serves_images(self) -> bool:
        """Whether the launch enabled images: their bytes and sizes then go to the prompt ranks' vision encoder.

        Under P/D, also every completion rank's engine must have reported that it takes image token ids. A completion
        engine rebuilds a handed-off request from its prompt token ids, and one without that support dropped a vision
        prompt and failed its rank, stalling its EP group (8xB300 3P+5D, 2 December 2026; fixed in DeepInfer 59c22ea).
        Until the ranks report, P/D serves no images; the service answers an image request 503 then, as every request.
        A failed image warm-up under P/D turns images off.
        """
        if not self._is_serving_images:
            return False
        return not self._is_pd or self._is_completion_taking_images is True

    def serves_logprobs(self) -> bool:
        """Whether every rank's sampler returns the top_logprobs the protocols accept, up to TOP_LOGPROBS_MAX.

        True until the ranks report: a starting engine answers 503, as it does to text.
        """
        return self._min_top_logprobs is None or self._min_top_logprobs >= self.TOP_LOGPROBS_MAX

    def serves_sampling_adjustments(self) -> bool:
        """Whether the penalties reach the engine: DEEPINFER_SAMPLING_PENALTIES on (1 or true, as DeepInfer reads it)
        and a DeepInfer whose SamplingParams takes both fields. An older DeepInfer would fail every such request on the
        unknown keyword, so the switch alone is not enough."""
        if self._is_serving_sampling_adjustments is None:
            self._is_serving_sampling_adjustments = self._detect_sampling_adjustments()
        return self._is_serving_sampling_adjustments

    SET_SAMPLING_ADJUSTMENT_FIELDS = {"presence_penalty", "frequency_penalty"}
    EXTENDED_FIELDS = frozenset({
        "top_k", "min_p", "logit_bias", "repetition_penalty", "prompt_ids", "reasoning_budget", "reasoning_end_id"
    })

    def serves_extended_sampling(self) -> bool:
        return (self.serves_sampling_adjustments() and self.EXTENDED_FIELDS <= self._sampling_fields
                and len(self._list_thinking_end_ids) == 1)

    def _detect_sampling_adjustments(self) -> bool:
        switch = os.environ.get("DEEPINFER_SAMPLING_PENALTIES", "0").lower()
        if switch not in ("1", "true"):
            return False
        path = os.path.join(self._config.deepinfer_root, "deepinfer", "sampling_params.py")
        set_args = set()
        try:
            with open(path) as file:
                tree = ast.parse(file.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and node.name == "SamplingParams":
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                            set_args = {arg.arg for arg in item.args.args + item.args.kwonlyargs}
        except (OSError, SyntaxError):
            pass
        self._sampling_fields = set_args
        is_serving = self.SET_SAMPLING_ADJUSTMENT_FIELDS <= set_args
        if not is_serving:
            logging.getLogger(self.LOGGER_NAME).warning(
                "DEEPINFER_SAMPLING_PENALTIES is on but %s takes no %s; non-zero penalties are refused with a 400",
                path,
                ", ".join(sorted(self.SET_SAMPLING_ADJUSTMENT_FIELDS - set_args)),
            )
        return is_serving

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
        if request.list_images and not self.serves_images():
            # the service refuses image requests before this, as serves_images() says
            raise BackendError("images are not served by this deployment")
        num_placeholders = request.list_token_ids.count(self.IMAGE_TOKEN_ID) if request.list_images else 0
        if num_placeholders != len(request.list_images):
            # the engine gives the n-th placeholder the n-th image; any other count would shift them
            raise BackendError(f"the prompt has {num_placeholders} image placeholders for {len(request.list_images)} images")
        stream = self._run(
            request=request,
            map_sampling=self._sampling_arguments(request),
            use_prefix_cache=True,
        )
        try:
            async for chunk in stream:
                yield chunk
        finally:
            await stream.aclose()

    async def _run(
        self,
        request: GenerationRequest,
        map_sampling: dict,
        use_prefix_cache: bool,
    ) -> AsyncIterator[InferenceChunk]:
        """Dispatch one request to its ranks and stream its chunks; the request is aborted if the stream closes early."""
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[TokenEvent] = asyncio.Queue()
        prompt_rank = None
        prefill_charged = 0
        options = request.inference_options
        is_logprobs = options is not None and bool(options.logprobs)
        prefill_plan = None
        if self._is_pd:
            # a request that bypasses the prefix cache computes its whole prompt and leaves nothing to hit
            prefill_plan = (
                self._balancer.plan(
                    list_token_ids=request.list_token_ids,
                    prompt_tokens=request.prompt_tokens,
                )
                if use_prefix_cache
                else PrefillPlan(
                    tokens=request.prompt_tokens,
                    affinity_rank=None,
                    list_keys=[],
                )
            )
            prefill_charged = prefill_plan.tokens
        with self._lock:
            # checked under the lock the failure sweep takes, so a request is either refused here or ended by it
            if self._failure is not None:
                raise BackendError(self._failure)
            dp_rank = min(range(self._config.dp_size), key=lambda rank: self._list_load[rank])
            self._list_load[dp_rank] += 1
            if self._is_pd:
                prompt_rank = self._balancer.assign(prefill_plan)
            self._map_streams[request.request_id] = (loop, events, dp_rank)
        if prompt_rank is not None and use_prefix_cache:
            self._balancer.remember(
                plan=prefill_plan,
                rank=prompt_rank,
            )
        completion_inbox = None if prompt_rank is None else self._list_inboxes[self._completion_inbox_offset + dp_rank]
        list_abort_inboxes = (
            [self._list_inboxes[prompt_rank], completion_inbox]
            if prompt_rank is not None
            else [self._list_inboxes[dp_rank]]
        )
        # under P/D the first token's log probabilities come from the prompt rank, the token from the completion rank
        join = HandoffLogprobsJoin() if is_logprobs and prompt_rank is not None else None

        async def next_event() -> TokenEvent | PrefillEvent:
            timeout = self.HANDOFF_LOGPROBS_TIMEOUT_SECONDS if join is not None and join.is_holding() else None
            try:
                return await asyncio.wait_for(events.get(), timeout)
            except TimeoutError as error:
                raise BackendError("the prompt rank's log probabilities of the first token did not arrive") from error

        def ready(list_batch: list) -> list:
            """The batch's events in order, admitted tokens with their log probabilities once both arrived."""
            if join is None:
                return list_batch
            return [item for event in list_batch for item in (join.push(event) if isinstance(event, TokenEvent) else [event])]

        is_prefilling = prompt_rank is not None
        is_finished = False
        dispatch_time = time.monotonic()
        first_token_seconds = None
        num_tokens = 0
        finish_reason = "aborted"
        cached_tokens = 0
        local_hit_tokens = 0
        engine_prompt_tokens = None
        list_output_ids = []
        try:
            if completion_inbox is not None and is_logprobs:
                # before the add, so the completion rank knows by the time it admits the request
                completion_inbox.put(LogprobsCommand(request_id=request.request_id, is_wanted=True))
            self._list_inboxes[dp_rank if prompt_rank is None else prompt_rank].put(
                AddCommand(
                    request_id=request.request_id,
                    list_token_ids=request.list_token_ids,
                    map_sampling=map_sampling,
                    decode_rank=None if prompt_rank is None else dp_rank,
                    use_prefix_cache=use_prefix_cache,
                    use_decode_writeback=request.is_answer_kept,
                    list_image_bytes=tuple(image.data for image in request.list_images),
                    list_image_sizes=tuple((image.width, image.height) for image in request.list_images),
                    is_logprobs=is_logprobs,
                )
            )
            event = await next_event()
            if isinstance(event, PrefillEvent):
                cached_tokens = event.cached_tokens
                local_hit_tokens = event.local_hit_tokens
                if prompt_rank is not None:
                    with self._lock:
                        prefill_charged = self._balancer.correct(
                            rank=prompt_rank,
                            charged=prefill_charged,
                            prompt_tokens=request.prompt_tokens,
                            cached_tokens=cached_tokens,
                        )
            is_refused = isinstance(event, TokenEvent) and event.is_finished and (
                event.finish_reason in self.SET_FAILED_REASONS or event.finish_reason == self.RANK_FAILED_REASON
            )
            if not is_refused:
                # the engine took the request: the service sends the headers and the stream's first frames now, as
                # DeepSeek's API does during the prefill; a request it refused gets its status from the loop's error
                yield InferenceChunk.ready(
                    prompt_usage=PromptUsage(
                        prompt_tokens=request.prompt_tokens,
                        prompt_cache_hit_tokens=cached_tokens,
                    ),
                    system_fingerprint=request.system_fingerprint,
                )
            while True:
                # every event already queued goes out in one chunk, so a request costs one hop per engine step,
                # not one per token
                list_batch = [event]
                while not events.empty():
                    list_batch.append(events.get_nowait())
                list_token_ids = []
                list_logprobs = []
                for event in ready(list_batch):
                    if isinstance(event, PrefillEvent):
                        continue
                    if is_prefilling:
                        is_prefilling = False
                        with self._lock:
                            self._balancer.release(
                                rank=prompt_rank,
                                charged=prefill_charged,
                            )
                    if first_token_seconds is None:
                        first_token_seconds = time.monotonic() - dispatch_time
                    if engine_prompt_tokens is None and event.prompt_len > 0:
                        engine_prompt_tokens = event.prompt_len
                    num_tokens += 1
                    if event.is_finished and (
                        event.finish_reason in self.SET_FAILED_REASONS or event.finish_reason == self.RANK_FAILED_REASON
                    ):
                        # the token of a failed end is no output: an ignored request reports its prompt's last token
                        is_finished = True
                        break
                    is_eos = event.is_finished and event.token_id == self._eos_token_id
                    if event.token_id is not None and event.token_id >= 0 and not is_eos:
                        list_token_ids.append(event.token_id)
                        if is_logprobs:
                            list_logprobs.append(self._token_logprob(event))
                    if event.is_finished:
                        is_finished = True
                        break
                if is_logprobs:
                    # one token a chunk: the service splits a stream's chunks per token, and a chunk's log
                    # probabilities cannot be read back from it to split them too
                    for token_id, logprob in zip(list_token_ids, list_logprobs):
                        yield InferenceChunk.tokens([token_id], logprobs=[logprob])
                elif list_token_ids:
                    yield InferenceChunk.tokens(list_token_ids)
                list_output_ids.extend(list_token_ids)
                if is_finished:
                    break
                event = await next_event()
            finish_reason = event.finish_reason
            if event.finish_reason == self.RANK_FAILED_REASON:
                raise BackendError(self._failure or "an engine rank failed")
            if event.finish_reason in self.SET_FAILED_REASONS:
                detail = f": {event.detail}" if event.detail else ""
                raise BackendError(f"the engine ended the request: {event.finish_reason}{detail}")
            is_length = event.finish_reason in self.SET_LENGTH_REASONS
            if (
                prompt_rank is not None
                and use_prefix_cache
                and request.is_answer_kept
            ):
                self._balancer.record_answer(
                    request.list_token_ids,
                    list_output_ids,
                    prefill_plan.list_keys,
                )
            yield InferenceChunk.finish(
                finish_reason=InferenceFinishReason.Length if is_length else InferenceFinishReason.Stop,
            )
        finally:
            if not is_finished:
                for inbox in list_abort_inboxes:
                    inbox.put(AbortCommand(request_id=request.request_id))
            if completion_inbox is not None and is_logprobs:
                completion_inbox.put(LogprobsCommand(request_id=request.request_id, is_wanted=False))
            with self._lock:
                self._map_streams.pop(request.request_id, None)
                self._list_load[dp_rank] -= 1
                if is_prefilling:
                    self._balancer.release(
                        rank=prompt_rank,
                        charged=prefill_charged,
                    )
            logging.getLogger(self.LOGGER_NAME).info(
                json.dumps(
                    {
                        "request_id": request.request_id,
                        "dp_rank": dp_rank,
                        "prompt_rank": prompt_rank,
                        "prompt_tokens": request.prompt_tokens,
                        # the prompt length the engine counted after expanding image placeholders; equal unless they differ
                        "engine_prompt_tokens": engine_prompt_tokens,
                        "images": len(request.list_images),
                        "logprobs": is_logprobs,
                        "cached_tokens": cached_tokens,
                        # the prompt tokens the prompt rank was chosen for, before its cache hit was known
                        "prefill_estimate": None if prefill_plan is None else prefill_plan.tokens,
                        # the prompt rank that prefilled the longest start of the prompt, which it was sent back to
                        # unless that rank was too busy
                        "prefill_affinity_rank": None if prefill_plan is None else prefill_plan.affinity_rank,
                        # the part of cached_tokens the prompt rank copied from the blocks it kept, not loaded
                        "local_hit_tokens": local_hit_tokens,
                        "first_token_seconds": first_token_seconds,
                        "seconds": round(time.monotonic() - dispatch_time, 4),
                        "events": num_tokens,
                        "finish_reason": finish_reason,
                    }
                )
            )

    @staticmethod
    def _token_logprob(event: TokenEvent) -> tuple[float, list[tuple[int, float]]]:
        """A token's (logprob, top alternatives), as InferenceChunk.tokens takes them.

        Raises:
            BackendError: the request asked for log probabilities and the rank sent none for this token
        """
        if event.logprob is None or event.list_top_logprobs is None:
            raise BackendError(f"no log probabilities for token {event.token_id}")
        return event.logprob, [(int(token_id), float(logprob)) for token_id, logprob in event.list_top_logprobs]

    def _warm_up(self) -> None:
        """Run the warm-up once every rank is up; the backend reports ready when it ends, failed or not."""
        self._ranks_ready.wait()
        if self._failure is not None:
            self._warmup_report.state = "failed"
            self._warmup_report.detail = "a rank failed before the warm-up"
            return
        self._warmup_report.state = "running"
        start_time = time.monotonic()
        logger = logging.getLogger(self.LOGGER_NAME)
        logger.info(json.dumps({"warmup": "start", **self._warmup_report.to_dict()}))
        try:
            asyncio.run(self._warm_up_phases())
        except BackendError as error:
            self._add_warmup_detail(str(error))
            self._warmup_report.state = "failed"
        except Exception as error:
            # any other failure still ends the warm-up with its reason: otherwise the report stays "running" and
            # /health answers 503 for good, saying nothing
            logger.exception("the warm-up failed")
            self._add_warmup_detail(f"{type(error).__name__}: {error}")
            self._warmup_report.state = "failed"
        else:
            self._warmup_report.state = "done"
        finally:
            self._warmup_report.seconds = round(time.monotonic() - start_time, 1)
            logger.info(json.dumps({"warmup": "end", **self._warmup_report.to_dict()}))

    def _add_warmup_detail(self, text: str) -> None:
        """Add to the warm-up report's detail, keeping what an earlier phase put there."""
        detail = self._warmup_report.detail
        self._warmup_report.detail = f"{detail}; {text}" if detail else text

    async def _warm_up_phases(self) -> None:
        """Prefill every bucket length on every prompt rank, decode one staggered wave of decode_batch requests per rank, then save and hit one prefix per rank."""
        rng = random.Random(self.WARMUP_SEED)
        num_ranks = self._config.dp_size
        num_prompt_ranks = self._prompt_dp_size if self._is_pd else num_ranks
        for length in self._warmup_report.list_prefill_lengths:
            phase_start = time.monotonic()
            await asyncio.gather(
                *(self._drain_warmup(rng, length, self.WARMUP_PREFILL_MAX_TOKENS) for _ in range(num_prompt_ranks)),
            )
            logging.getLogger(self.LOGGER_NAME).info(
                json.dumps({"warmup": "prefill", "length": length, "seconds": round(time.monotonic() - phase_start, 2)})
            )
        phase_start = time.monotonic()
        await asyncio.gather(
            *(
                self._drain_warmup(
                    rng,
                    self._warmup.decode_prompt_tokens,
                    self.WARMUP_DECODE_MIN_TOKENS + self.WARMUP_DECODE_STRIDE_TOKENS * (index // num_ranks),
                )
                for index in range(num_ranks * self._warmup.decode_batch)
            ),
        )
        logging.getLogger(self.LOGGER_NAME).info(
            json.dumps({"warmup": "decode", "batch": self._warmup.decode_batch, "seconds": round(time.monotonic() - phase_start, 2)})
        )
        if self.serves_images():
            phase_start = time.monotonic()
            error = None
            for side in self.WARMUP_IMAGE_SIDES:
                # every prompt rank's request runs to its end, so none is left running into the next phase
                list_results = await asyncio.gather(
                    *(self._drain_image_warmup(rng, side) for _ in range(num_prompt_ranks)), return_exceptions=True
                )
                error = next((result for result in list_results if isinstance(result, Exception)), None)
                if error is not None:
                    break
            if error is not None and not self._is_pd:
                raise error
            if isinstance(error, BackendError):
                # under P/D the image requests go through a handoff: one the engine fails here would fail every image
                # request, so images are turned off and the warm-up goes on, the prefix cache's phase included
                self._is_completion_taking_images = False
                self._add_warmup_detail(f"images turned off: the image warm-up failed under P/D: {error}")
                logging.getLogger(self.LOGGER_NAME).warning(json.dumps({"warmup": "image", "failed": str(error), "images": "off"}))
            elif error is not None:
                # another failure is the warm-up's own (a missing PIL, say), not the engine's: images stay on, the
                # warm-up goes on, and the report says what happened
                self._add_warmup_detail(f"the image warm-up failed under P/D: {type(error).__name__}: {error}")
                logging.getLogger(self.LOGGER_NAME).warning(json.dumps({"warmup": "image", "failed": f"{type(error).__name__}: {error}"}))
            else:
                logging.getLogger(self.LOGGER_NAME).info(
                    json.dumps(
                        {"warmup": "image", "sides": list(self.WARMUP_IMAGE_SIDES), "seconds": round(time.monotonic() - phase_start, 2)}
                    )
                )
        if os.environ.get("DEEPINFER_MOONCAKE_PREFIX_CACHE") == "1":
            phase_start = time.monotonic()
            list_hit_seconds = await asyncio.gather(*(self._warm_up_prefix_cache(rng) for _ in range(num_ranks)))
            logging.getLogger(self.LOGGER_NAME).info(
                json.dumps(
                    {
                        "warmup": "prefix_cache",
                        "hit_seconds": list_hit_seconds,
                        "seconds": round(time.monotonic() - phase_start, 2),
                    }
                )
            )

    async def _warm_up_prefix_cache(self, rng: random.Random) -> float:
        """Save one random prefix to the store and send it again until it hits.

        The other warm-up requests stay outside the prefix cache, so without this the first requests a client sends
        pay the store's first puts (connections, segment pages) and a prompt repeated at once misses its own prefix.

        Returns:
            the seconds from the first request's end to the first hit

        Raises:
            BackendError: the prefix never hit
        """
        list_token_ids = [rng.randrange(self.WARMUP_TOKEN_ID_LOW, self.WARMUP_TOKEN_ID_HIGH) for _ in range(self.WARMUP_PREFIX_TOKENS)]
        await self._drain_warmup(rng, self.WARMUP_PREFIX_TOKENS, self.WARMUP_PREFILL_MAX_TOKENS, list_token_ids, use_prefix_cache=True)
        saved_time = time.monotonic()
        for _ in range(self.WARMUP_PREFIX_TRIES):
            cached_tokens = await self._drain_warmup(rng, self.WARMUP_PREFIX_TOKENS, 1, list_token_ids, use_prefix_cache=True)
            if cached_tokens > 0:
                return round(time.monotonic() - saved_time, 3)
            await asyncio.sleep(self.WARMUP_PREFIX_RETRY_SECONDS)
        raise BackendError(f"a warm-up prefix missed the cache {self.WARMUP_PREFIX_TRIES} times")

    async def _drain_image_warmup(self, rng: random.Random, side: int) -> None:
        """Run one request with a random image of side x side pixels through the vision encoder, outside the prefix cache."""
        import io

        import numpy as np
        from deepseek_recipe import ImageInfo
        from PIL import Image

        pixels = np.random.default_rng(rng.randrange(1 << 30)).integers(0, 256, size=(side, side, 3), dtype=np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="WEBP", quality=90)
        list_token_ids = [rng.randrange(self.WARMUP_TOKEN_ID_LOW, self.WARMUP_TOKEN_ID_HIGH) for _ in range(32)]
        list_token_ids[16] = self.IMAGE_TOKEN_ID
        await self._drain_warmup(
            rng,
            len(list_token_ids),
            self.WARMUP_PREFILL_MAX_TOKENS,
            list_token_ids,
            list_images=[ImageInfo(buffer.getvalue(), side, side)],
        )

    async def _drain_warmup(
        self,
        rng: random.Random,
        prompt_tokens: int,
        max_tokens: int,
        list_token_ids: list[int] | None = None,
        use_prefix_cache: bool = False,
        list_images: list | None = None,
    ) -> int:
        """Run one warm-up request to its full length, of random tokens unless given, outside the prefix cache unless asked.

        Returns:
            the prompt tokens the prefix cache served
        """
        if list_token_ids is None:
            list_token_ids = [rng.randrange(self.WARMUP_TOKEN_ID_LOW, self.WARMUP_TOKEN_ID_HIGH) for _ in range(prompt_tokens)]
        request = GenerationRequest(
            request_id=f"warmup-{uuid.uuid4().hex}",
            list_token_ids=list_token_ids,
            list_images=list_images or [],
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            starts_in_reasoning=False,
            inference_options=None,
        )
        stream = self._run(
            request=request,
            map_sampling={
                "temperature": self.TEMPERATURE_DEFAULT,
                "top_p": self.TOP_P_DEFAULT,
                "max_tokens": max_tokens,
                "ignore_eos": True,
            },
            use_prefix_cache=use_prefix_cache,
        )
        cached_tokens = 0
        try:
            async for chunk in stream:
                if chunk.prompt_usage is not None:
                    cached_tokens = chunk.prompt_usage.prompt_cache_hit_tokens
        finally:
            await stream.aclose()
        return cached_tokens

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
            if self._failure is not None:
                raise BackendError(self._failure)
            self._list_flush_waiters.append((loop, future))
        self._list_inboxes[0].put(FlushCommand())
        event = await future
        if event.num_removed < 0:
            raise BackendError(f"prefix cache flush failed: {event.detail}")
        return event.num_removed

    def layout(self) -> str:
        """The deployment layout /info reports: 4P+4D, 3P+5D, or EP8DP8."""
        size = self._config.dp_size
        return f"{self._prompt_dp_size}P+{size}D" if self._is_pd else f"EP{size}DP{size}"

    def _sampling_arguments(self, request: GenerationRequest) -> dict:
        """Translate the request's inference options into DeepInfer's SamplingParams.

        `presence_penalty` and `frequency_penalty` are sent when the service set them (`request.sampling_adjustments`,
        only for a DeepInfer that applies them); otherwise the service has already refused a non-zero one with a 400.
        Flash 1214 can also supply bias, sampling filters and a thinking budget.
        """
        options = request.inference_options
        map_sampling = {
            "temperature": self.TEMPERATURE_DEFAULT if options.temperature is None else options.temperature,
            "top_p": self.TOP_P_DEFAULT if options.top_p is None else options.top_p,
            "max_tokens": request.max_tokens,
        }
        if options.seed is not None:
            map_sampling["seq_seed"] = options.seed
        if options.logprobs:
            # SamplingParams ignores `logprobs`: the token's own log probability always comes back; this is the alternatives
            map_sampling["top_logprobs"] = options.top_logprobs or 0
        if request.ignore_eos:
            map_sampling["ignore_eos"] = True
        if request.sampling_adjustments:
            map_sampling.update(request.sampling_adjustments)
            if not request.starts_in_reasoning:
                map_sampling.pop("reasoning_budget", None)
            elif "reasoning_budget" in map_sampling:
                map_sampling["reasoning_end_id"] = self._list_thinking_end_ids[0]
            if map_sampling.get("repetition_penalty", 1.0) != 1.0:
                map_sampling["prompt_ids"] = sorted({int(token) for token in request.list_token_ids if 0 <= token < 129280})
        constraint = request.resolve_output_constraint()
        if request.tool_call_grammar is not None:
            map_so_args = {"schema_type": "ebnf", "schema": request.tool_call_grammar}
            if request.starts_in_reasoning:
                map_so_args["trigger_token_ids"] = self._list_thinking_end_ids
            map_sampling["so_args"] = map_so_args
        elif constraint is not None and constraint.kind in self.MAP_SCHEMA_TYPES:
            map_so_args = {
                "schema_type": self.MAP_SCHEMA_TYPES[constraint.kind],
                "schema": request.enforced_schema or constraint.schema or self.SCHEMA_ANY_JSON,
            }
            if request.starts_in_reasoning:
                map_so_args["trigger_token_ids"] = self._list_thinking_end_ids
            map_sampling["so_args"] = map_so_args
        return map_sampling

    def _read_outbox(self) -> None:
        """Fan the ranks' events out to the requests waiting for them."""
        while True:
            try:
                message = self._outbox.get()
            except (EOFError, OSError):
                # the queue was closed: the interpreter is exiting
                return
            if isinstance(message, FlushEvent):
                with self._lock:
                    list_waiters = self._list_flush_waiters
                    self._list_flush_waiters = []
                for loop, future in list_waiters:
                    loop.call_soon_threadsafe(future.set_result, message)
                continue
            if isinstance(message, RankStatus):
                if message.state == EngineRank.STATE_READY:
                    # what the rank serves first, then the rank: a request that sees the last rank ready, which makes
                    # the engine up, then also sees whether images are served, rather than a moment of 400s
                    if self._min_top_logprobs is None or message.max_top_logprobs < self._min_top_logprobs:
                        self._min_top_logprobs = message.max_top_logprobs
                    if message.pd_role == EngineRank.ROLE_COMPLETION:
                        self._is_completion_taking_images = (
                            self._is_completion_taking_images is not False and message.accepts_image_tokens
                        )
                    self._set_ready_ranks.add((message.pd_role, message.dp_rank))
                else:
                    self._fail_in_flight(f"{message.pd_role} rank {message.dp_rank} failed:\n{message.detail}")
                if len(self._set_ready_ranks) == self._num_ranks:
                    self._ranks_ready.set()
                continue
            # one lock and one wake-up per event loop for the whole message, not one per token: at a few hundred
            # streams the per-token call_soon_threadsafe kept the service's event loop saturated
            map_deliveries: dict[asyncio.AbstractEventLoop, list[tuple[asyncio.Queue, object]]] = {}
            with self._lock:
                for event in message:
                    stream = self._map_streams.get(event.request_id)
                    if stream is not None:
                        loop, events, _dp_rank = stream
                        map_deliveries.setdefault(loop, []).append((events, event))
            for loop, list_deliveries in map_deliveries.items():
                loop.call_soon_threadsafe(self._deliver, list_deliveries)

    def _fail_in_flight(self, failure: str) -> None:
        """Record the first rank failure and end every request and flush still waiting.

        A failed rank sends no more events, and with expert parallelism its instance's other ranks stall in their
        collectives, so a waiting request would otherwise hang until its client gives up (hours for a non-streamed
        chat, seen on a B200 node). Every stream gets RANK_FAILED_REASON, which _run raises as a BackendError; new
        requests are refused from here on, as /health reports.
        """
        with self._lock:
            if self._failure is None:
                self._failure = failure
            list_streams = list(self._map_streams.items())
            list_waiters = self._list_flush_waiters
            self._list_flush_waiters = []
        # whoever waits for the ranks to come up (the warm-up) stops waiting, as before
        self._ranks_ready.set()
        logging.getLogger(self.LOGGER_NAME).error(
            "%s; ending %d requests in flight", failure.splitlines()[0], len(list_streams)
        )
        map_deliveries: dict[asyncio.AbstractEventLoop, list[tuple[asyncio.Queue, object]]] = {}
        for request_id, (loop, events, _dp_rank) in list_streams:
            end = TokenEvent(
                request_id=request_id, token_id=None, is_finished=True, finish_reason=self.RANK_FAILED_REASON, prompt_len=0
            )
            map_deliveries.setdefault(loop, []).append((events, end))
        for loop, list_deliveries in map_deliveries.items():
            loop.call_soon_threadsafe(self._deliver, list_deliveries)
        for loop, future in list_waiters:
            loop.call_soon_threadsafe(future.set_result, FlushEvent(num_removed=-1, detail=failure))

    def _watch_processes(self) -> None:
        """Report a rank process that ended without a RankStatus (killed by a signal, the OOM killer, a crash in
        native code) as a failure. It calls _fail_in_flight itself rather than writing to the outbox: a put from this
        process would register multiprocessing's exit finalizer on the queue, which closes it under the reader."""
        while self._failure is None:
            time.sleep(self.WATCHDOG_INTERVAL_SECONDS)
            for process, (pd_role, dp_rank) in zip(self._list_processes, self._list_process_ranks):
                if process.exitcode is not None:
                    self._fail_in_flight(f"{pd_role} rank {dp_rank} failed:\nthe rank process ended with exit code {process.exitcode}")
                    return

    @staticmethod
    def _deliver(list_deliveries: list[tuple[asyncio.Queue, object]]) -> None:
        """Put each event into its request's queue; runs on the requests' event loop."""
        for events, event in list_deliveries:
            events.put_nowait(event)
