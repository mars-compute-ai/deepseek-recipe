import os
import pickle
import queue
import sys
import threading
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing.queues import Queue


@dataclass(frozen=True)
class RankConfig:
    """How one data-parallel rank of the engine is built.

    Attributes:
        deepinfer_root: the DeepInfer checkout whose examples/_config.py builds the engine
        model_path: the checkpoint directory
        dp_size: the data-parallel ranks, equal to the expert-parallel size
        max_model_len: the longest prompt plus output a request may reach
        max_num_seqs: the running requests one rank holds
        max_num_batched_tokens: the tokens one prefill step computes
        gpu_memory_utilization: the share of device memory the engine may take
        pd_role: off for one instance doing both phases, prompt or completion for one side of P/D
        device_offset: the first GPU of this instance
        master_port: the rendezvous port of this instance's ranks, None for DeepInfer's default
        pd_transport: the Mooncake transport P/D moves KV with: nvlink_intra, rdma or tcp
        is_fronted: whether front processes serve the requests; a rank then sorts its events by front (`Outgoing`)
    """

    deepinfer_root: str
    model_path: str
    dp_size: int
    max_model_len: int
    max_num_seqs: int
    max_num_batched_tokens: int
    gpu_memory_utilization: float
    pd_role: str = "off"
    device_offset: int = 0
    master_port: int | None = None
    pd_transport: str = "nvlink_intra"
    is_fronted: bool = False


@dataclass(frozen=True)
class AddCommand:
    """A request for one rank to start.

    Attributes:
        request_id: the service's request id
        list_token_ids: the encoded prompt; as an array it crosses processes as bytes, not number by number
        map_sampling: keyword arguments of DeepInfer's SamplingParams
        decode_rank: on a prompt rank, the completion rank that decodes the request
        use_prefix_cache: False keeps the request out of the prefix cache, as warm-up requests are
        use_decode_writeback: False when no next prompt repeats the answer, so it is not written back
        list_image_bytes: the encoded images the prompt's image placeholders refer to, in order
        list_image_sizes: (width, height) of each image as encoded, which sets its image tokens
        is_logprobs: whether the rank reports each token's log probability and top alternatives
    """

    request_id: str
    list_token_ids: Sequence[int]
    map_sampling: dict
    decode_rank: int | None = None
    use_prefix_cache: bool = True
    use_decode_writeback: bool = True
    list_image_bytes: tuple[bytes, ...] = ()
    list_image_sizes: tuple[tuple[int, int], ...] = ()
    is_logprobs: bool = False


@dataclass(frozen=True)
class AbortCommand:
    """A request for one rank to drop.

    Attributes:
        request_id: the service's request id
    """

    request_id: str


@dataclass(frozen=True)
class LogprobsCommand:
    """Under P/D, tells a completion rank whether to report a request's log probabilities.

    The request's AddCommand goes to its prompt rank only, and DeepInfer's SamplingParams carries
    top_logprobs but no flag for `logprobs` alone, so the completion rank learns it from the service.

    Attributes:
        request_id: the service's request id
        is_wanted: True before the request is added, False once it has ended
    """

    request_id: str
    is_wanted: bool


@dataclass(frozen=True)
class FlushCommand:
    """A request to drop every cached prefix; the store is shared, so one rank does it for all."""


@dataclass(frozen=True)
class PrefillEvent:
    """A request was queued for prefill; the prompt tokens its prefix-cache hit covers.

    Attributes:
        request_id: the service's request id
        cached_tokens: the prompt tokens loaded from the prefix cache, 0 on a miss
        local_hit_tokens: the part of cached_tokens the prompt rank copied from the blocks it kept from an earlier
            prompt instead of loading it from the shared store; 0 for an engine that keeps none
    """

    request_id: str
    cached_tokens: int
    local_hit_tokens: int = 0


@dataclass(frozen=True)
class FlushEvent:
    """The outcome of a FlushCommand.

    Attributes:
        num_removed: the cache objects removed, or -1 on failure
        detail: the failure, empty on success
    """

    num_removed: int
    detail: str


@dataclass(frozen=True)
class TokenEvent:
    """One generated token, or the end of a request.

    Under P/D a prompt rank samples the first token and a completion rank reports it when it admits
    the request (is_admitted), without its log probabilities; for a request that asked for them, the
    prompt rank reports them in an is_handed_off event of the same token, which is not a token of
    its own, and the backend joins the two.

    Attributes:
        request_id: the service's request id
        token_id: the token, or None for an end without a new token
        is_finished: whether the request ended with this event
        finish_reason: the engine's reason when it ended
        prompt_len: the prompt length the engine counted, image tokens included
        logprob: the token's log probability, for a request that asked for them
        list_top_logprobs: the request's top_logprobs most likely (token_id, logprob) alternatives
        is_admitted: a token the prompt rank sampled, reported by the completion rank that admitted the request
        is_handed_off: the log probabilities of a token a prompt rank sampled and handed off, not a token itself
        detail: why the rank ended the request, for an end the engine did not report
    """

    request_id: str
    token_id: int | None
    is_finished: bool
    finish_reason: str
    prompt_len: int
    logprob: float | None = None
    list_top_logprobs: list[tuple[int, float]] | None = None
    is_admitted: bool = False
    is_handed_off: bool = False
    detail: str = ""


@dataclass(frozen=True)
class RankStatus:
    """A rank's life-cycle notice to the service.

    Attributes:
        dp_rank: the rank
        state: ready, or failed
        detail: the traceback of a failure
        pd_role: the rank's instance: off, prompt or completion
        max_top_logprobs: the most top_logprobs the rank's sampler returns (DEEPINFER_MAX_TOP_LOGPROBS)
        accepts_image_tokens: whether the rank's engine takes a prompt's image token ids, which lie past the text
            vocabulary; a completion engine needs it to take a handed-off vision prompt
    """

    dp_rank: int
    state: str
    detail: str
    pd_role: str = "off"
    max_top_logprobs: int = 0
    accepts_image_tokens: bool = False


@dataclass(frozen=True)
class FrontEvents:
    """One step's events for the requests front processes serve, pickled for each front.

    The service's process passes a front's bytes on unread: reading every token of every answer is what its interpreter
    lock was busy with.

    Attributes:
        map_payloads: a front's serial number to its pickled list of events, in order
    """

    map_payloads: dict[int, bytes]


class FrontRequestId:
    """The engine's name for a request a front process serves: `f<the front's serial number>_<a number>_<the service's
    request id>`, which names no other request, ever: a client may send one id again, and a rank may remember an id it
    was told to abort.

    A rank reads from it whose event it holds. A completion rank gets no command for a request, only its id with the KV,
    so nothing else could tell it. Only letters, digits, `_` and what the service's id has.
    """

    @staticmethod
    def of(serial: int, number: int, request_id: str) -> str:
        """
        Args:
            serial: the front's serial number, which no other front of the service has had
            number: the request's number in its front
            request_id: the service's request id
        """
        return f"f{serial}_{number}_{request_id}"

    @staticmethod
    def serial(engine_request_id: str) -> int | None:
        """The front's serial number, or None for a request the service's own process runs (the warm-up)."""
        head, separator, _ = engine_request_id.partition("_")
        return int(head[1:]) if separator and head[:1] == "f" and head[1:].isdecimal() else None


class Outgoing:
    """A rank's events on their way to the service."""

    def __init__(self, outbox: Queue, is_fronted: bool) -> None:
        self._outbox = outbox
        self._is_fronted = is_fronted

    def put(self, list_events: Sequence[object]) -> None:
        """Send one step's events, each front's apart when front processes serve the requests."""
        if not self._is_fronted:
            self._outbox.put(list(list_events))
            return
        list_own = []
        map_fronts: dict[int, list] = {}
        for event in list_events:
            serial = FrontRequestId.serial(event.request_id)
            (list_own if serial is None else map_fronts.setdefault(serial, [])).append(event)
        if list_own:
            self._outbox.put(list_own)
        if map_fronts:
            self._outbox.put(
                FrontEvents({serial: pickle.dumps(events, pickle.HIGHEST_PROTOCOL) for serial, events in map_fronts.items()})
            )


@dataclass(frozen=True)
class _IntakeFailure:
    """Put on the in-process queue by the intake thread when the inbox fails."""

    detail: str


class PromptFeeder:
    """F2 (12-08): a prompt rank's adds wait here, in order, and reach the engine only while fewer than `cap` requests
    wait in it.

    With the intake thread, a burst reaches the rank at once. Given to the engine whole, its prefix loads took every
    state slot and the strictly ordered prefill scheduler deadlocked (reports/rca_prefill_stall_1208.md); without the
    thread the rank took in about one request per step and every request queued ~24 s in the inbox pipe
    (reports/ttft_diag_393_1m4_1208.md). Here the inbox is read at once but fed to the engine in bounded steps.
    """

    def __init__(self, cap: int, max_add_tokens: int) -> None:
        self.cap = cap
        self.max_add_tokens = max_add_tokens
        self._held: dict[str, AddCommand] = {}  # in arrival order

    def __len__(self) -> int:
        return len(self._held)

    def hold(self, command: AddCommand) -> None:
        self._held[command.request_id] = command

    def drop(self, request_id: str) -> bool:
        """Forget a held request (aborted before it reached the engine); False if it is not held."""
        return self._held.pop(request_id, None) is not None

    def take(self, num_waiting: int) -> list:
        """The held adds to give the engine this step, oldest first: while fewer than cap wait in it, and up to
        max_add_tokens prompt tokens (at least one add, and the one that crosses it is kept)."""
        list_take = []
        num_tokens = 0
        while self._held and num_waiting + len(list_take) < self.cap and num_tokens < self.max_add_tokens:
            command = self._held.pop(next(iter(self._held)))
            list_take.append(command)
            num_tokens += len(command.list_token_ids)
        return list_take


class EngineRank:
    """The loop of one data-parallel rank: take commands, step the engine, report tokens.

    Every rank steps on every iteration, a placeholder step when it holds no request,
    so the expert-parallel collectives of the other ranks always find a partner.

    Under P/D a prompt rank reports only requests that end at their first token; the others
    move to a completion rank, which reports the first token when it admits the request and
    every token after it.
    """

    ROLE_OFF = "off"
    ROLE_PROMPT = "prompt"
    ROLE_COMPLETION = "completion"

    STATE_READY = "ready"
    STATE_FAILED = "failed"
    COMMAND_BATCH_MAX = 256
    # a prompt rank's adds each load the request's cached prefix from Mooncake (about 0.1 s for 100k tokens) before
    # the next step, and its peer prompt ranks wait for that step: a step takes adds up to this many prompt tokens
    # (about 1 s of loads), at least one, so a burst of long prompts does not hold the step for tens of seconds
    PROMPT_ADD_TOKENS_PER_STEP = 1 << 20
    # F2: with the intake thread, at most this many requests wait inside a prompt engine; the rest wait in the rank's
    # PromptFeeder. DEEPINFER_PROMPT_WAITING_CAP overrides it, 0 turns the feeder off.
    PROMPT_WAITING_CAP = 64
    # ends a rank reports itself, for requests the engine refused, dropped or aborted without an output of its own
    FINISH_ADD_REFUSED = "ADD_REFUSED"
    FINISH_ENGINE_ABORTED = "ENGINE_ABORTED"

    def __init__(
        self,
        config: RankConfig,
        dp_rank: int,
        inbox: Queue,
        outbox: Queue,
    ) -> None:
        self._config = config
        self._dp_rank = dp_rank
        self._inbox = inbox
        self._outbox = outbox
        # commands the intake thread has read off the inbox, in order; None until the loop starts it
        self._intake: queue.SimpleQueue | None = None

    @staticmethod
    def main(
        config: RankConfig,
        dp_rank: int,
        inbox: Queue,
        outbox: Queue,
    ) -> None:
        """The entry point of a rank's process.

        Args:
            config: how the rank is built
            dp_rank: this rank
            inbox: commands from the service
            outbox: token events and status notices to the service
        """
        rank = EngineRank(
            config=config,
            dp_rank=dp_rank,
            inbox=inbox,
            outbox=outbox,
        )
        try:
            rank._run()
        except BaseException:
            outbox.put(
                RankStatus(
                    dp_rank=dp_rank,
                    state=EngineRank.STATE_FAILED,
                    detail=traceback.format_exc(),
                    pd_role=config.pd_role,
                )
            )
            raise

    def _run(self) -> None:
        """Build the engine, report ready, then step forever."""
        sys.path.insert(0, os.path.join(self._config.deepinfer_root, "examples"))
        role = self._config.pd_role
        os.environ["DEVICE_OFFSET"] = str(self._config.device_offset)
        if self._config.master_port is not None:
            os.environ["MASTER_PORT"] = str(self._config.master_port)
        if role != self.ROLE_OFF:
            os.environ["DEEPINFER_PD_ROLE"] = role
            os.environ["DEEPINFER_PD_TRANSPORT"] = self._config.pd_transport
        if role == self.ROLE_PROMPT:
            os.environ["DEEPINFER_ZERO_OVERHEAD_SCHEDULING"] = "0"
        # the prompt and completion instances may pad different numbers of redundant experts: prefill gains more from
        # balance, decode from fewer expert bytes per GPU
        name_extra_experts = f"DEEPINFER_SERVER_{role.upper()}_EXTRA_EXPERTS"
        extra_experts = os.environ.get(name_extra_experts)
        if role != self.ROLE_OFF and extra_experts:
            if not extra_experts.isdigit():
                raise ValueError(f"{name_extra_experts}={extra_experts!r} is not a non-negative integer")
            os.environ["DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS"] = extra_experts
        # the prefill step's token budget, per role (12-08, TTFT): a PROMPT rank may compute more tokens per step than
        # the shared --max-num-batched-tokens; it also sizes that rank's activation memory in the profile run.
        # COMPLETION ranks keep the flag, so decode (TPOT) is unchanged.
        max_num_batched_tokens = self._config.max_num_batched_tokens
        name_batched = f"DEEPINFER_SERVER_{role.upper()}_MAX_NUM_BATCHED_TOKENS"
        batched = os.environ.get(name_batched)
        if role != self.ROLE_OFF and batched:
            if not batched.isdigit() or int(batched) <= 0:
                raise ValueError(f"{name_batched}={batched!r} is not a positive integer")
            max_num_batched_tokens = int(batched)
        from _config import create_llm
        from _config import setup_common_env

        setup_common_env(
            model_name=self._config.model_path,
            sampler_force_topk=1024,
            set_override_experts=True,
            enable_eplb=False,
        )
        llm = create_llm(
            self._config.model_path,
            self._dp_rank,
            ep_size=self._config.dp_size,
            data_parallel_size=self._config.dp_size,
            max_model_len=self._config.max_model_len,
            max_num_seqs=self._config.max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            gpu_memory_utilization=self._config.gpu_memory_utilization,
        )
        import numpy as np
        from deepinfer import envs
        from deepinfer._C.engine import RequestOutput
        from deepinfer.sampling_params import SamplingParams

        engine = llm.llm_engine
        has_multimodal = engine.multi_modal_processor is not None
        self._outbox.put(
            RankStatus(
                dp_rank=self._dp_rank,
                state=self.STATE_READY,
                detail="",
                pd_role=role,
                max_top_logprobs=envs.DEEPINFER_MAX_TOP_LOGPROBS,
                accepts_image_tokens=bool(getattr(engine, "accepts_image_tokens", False)),
            )
        )
        is_prompt = role == self.ROLE_PROMPT
        is_completion = role == self.ROLE_COMPLETION
        set_live = set()
        # the live requests whose tokens go out with their log probabilities
        set_logprobs = set()
        # live requests the engine aborted on its own, as it does when it cannot decode an image: it reports
        # no output for them, so the rank ends them itself rather than leave them waiting
        list_engine_aborted = []
        engine_abort_request = engine.abort_request

        def abort_request(request_id):
            list_ids = [request_id] if isinstance(request_id, str) else list(request_id)
            list_engine_aborted.extend(one_id for one_id in list_ids if one_id in set_live)
            return engine_abort_request(request_id)

        # the engine calls self.abort_request, so the instance attribute sees its own aborts as well as the rank's
        engine.abort_request = abort_request
        self._start_intake()
        outgoing = Outgoing(self._outbox, self._config.is_fronted)
        cap = int(os.environ.get("DEEPINFER_PROMPT_WAITING_CAP", str(self.PROMPT_WAITING_CAP)))
        feeder = PromptFeeder(cap, self.PROMPT_ADD_TOKENS_PER_STEP) if is_prompt and self._intake is not None and cap > 0 else None
        # the step's event lists, cleared in place each step so add_one appends to the current ones
        list_prefill_events = []
        list_events = []

        def add_one(command: AddCommand) -> None:
            """Give one AddCommand to the engine; a request it refuses or fails on ends alone."""
            map_extra = {}
            if is_prompt and command.decode_rank is not None:
                map_extra["pd_decode_rank"] = command.decode_rank
            if not command.use_prefix_cache:
                map_extra["prefix_cache"] = False
            if not command.use_decode_writeback:
                map_extra["decode_writeback"] = False
            try:
                seq = engine.add_request(
                    user_id="0",
                    request_id=command.request_id,
                    sampling_params=SamplingParams(**command.map_sampling),
                    prompt_token_ids=np.asarray(command.list_token_ids, dtype=np.int32),
                    multi_modal_data=self._multi_modal_data(command, has_multimodal),
                    extra=map_extra or None,
                )
            except ValueError as error:
                list_events.append(self._end_event(command.request_id, self.FINISH_ADD_REFUSED, str(error)))
                return
            except Exception:  # noqa: BLE001
                # anything else the engine raises while adding one request fails that request alone; letting
                # it out would end the rank and every request on it (12-08: a prefix-cache load error did)
                detail = traceback.format_exc()
                self._warn(f"adding {command.request_id} failed, ending that request alone", detail)
                try:
                    engine.abort_request(command.request_id)  # drop anything the engine kept of it
                except Exception:  # noqa: BLE001
                    pass
                list_events.append(self._end_event(command.request_id, self.FINISH_ENGINE_ABORTED, detail[-2000:]))
                return
            if seq is None:
                detail = "the engine dropped the request: a prompt token id is out of range"
                list_events.append(self._end_event(command.request_id, self.FINISH_ADD_REFUSED, detail))
                return
            set_live.add(command.request_id)
            if command.is_logprobs:
                set_logprobs.add(command.request_id)
            list_prefill_events.append(
                PrefillEvent(
                    request_id=command.request_id,
                    cached_tokens=seq.cached_hit_tokens,
                    local_hit_tokens=self._take_local_hit_tokens(engine, command.request_id),
                )
            )

        while True:
            list_prefill_events.clear()
            list_events.clear()
            if feeder is not None:
                # read everything waiting; the feeder bounds what reaches the engine
                list_commands = self._drain_inbox(None)
            else:
                list_commands = self._drain_inbox(self.PROMPT_ADD_TOKENS_PER_STEP if is_prompt and self._intake is not None else None)
            for command in list_commands:
                if isinstance(command, FlushCommand):
                    try:
                        self._outbox.put(FlushEvent(num_removed=engine.clear_prefix_cache(), detail=""))
                    except Exception as error:  # noqa: BLE001
                        self._outbox.put(FlushEvent(num_removed=-1, detail=str(error)))
                elif isinstance(command, LogprobsCommand):
                    if command.is_wanted:
                        set_logprobs.add(command.request_id)
                    else:
                        set_logprobs.discard(command.request_id)
                elif isinstance(command, AddCommand):
                    if feeder is not None:
                        feeder.hold(command)
                    else:
                        add_one(command)
                elif feeder is not None and feeder.drop(command.request_id):
                    pass  # aborted while held by the feeder: it never reached the engine, nothing to free
                elif is_completion or command.request_id in set_live:
                    # a completion rank aborts requests it has not admitted yet too: their KV may be on its way
                    set_live.discard(command.request_id)
                    set_logprobs.discard(command.request_id)
                    try:
                        engine.abort_request(command.request_id)
                    except Exception:  # noqa: BLE001
                        # a failed abort must not end the rank and every other request on it (12-08 02:45Z)
                        self._warn(f"aborting {command.request_id} failed, the rank goes on", traceback.format_exc())
            if feeder is not None:
                scheduler = getattr(engine, "scheduler", None)  # every prompt engine has one; a stand-in may not
                # catch7 (12-08 night): a prompt engine that holds loading requests out of its waiting queue counts
                # them too (num_waiting_prompts), so the cap still bounds what the engine has taken in
                counter = getattr(engine, "num_waiting_prompts", None)
                if callable(counter):
                    num_waiting = counter()
                else:
                    num_waiting = len(scheduler.waiting) if scheduler is not None else 0
                for command in feeder.take(num_waiting):
                    add_one(command)
            if list_prefill_events:
                outgoing.put(list_prefill_events)
            list_pointers = engine.step()
            for request_id in list_engine_aborted:
                if request_id in set_live:
                    set_live.discard(request_id)
                    set_logprobs.discard(request_id)
                    detail = "the engine aborted the request, as it does on an image it cannot decode"
                    list_events.append(self._end_event(request_id, self.FINISH_ENGINE_ABORTED, detail))
            list_engine_aborted.clear()
            if is_completion:
                # a handoff the engine rejects (an older engine raised instead, failing this rank) ends alone
                for rejected in engine.take_rejected() if hasattr(engine, "take_rejected") else []:
                    list_events.append(self._end_event(rejected.request_id, self.FINISH_ADD_REFUSED, rejected.detail))
                for admitted in engine.take_admitted():
                    set_live.add(admitted.request_id)
                    list_events.extend(
                        TokenEvent(
                            request_id=admitted.request_id,
                            token_id=token_id,
                            is_finished=False,
                            finish_reason="",
                            prompt_len=admitted.prompt_len,
                            is_admitted=True,
                        )
                        for token_id in admitted.output_token_ids
                    )
            set_handed_off = set()
            for pointer in list_pointers:
                request_id = RequestOutput.get_request_id(pointer)
                if request_id not in set_live:
                    continue
                try:
                    is_finished = RequestOutput.get_finished(pointer)
                    is_logprobs = request_id in set_logprobs
                    if is_prompt and not is_finished:
                        # handed off: its completion rank reports the token on admission, without its log probabilities
                        set_handed_off.add(request_id)
                        if is_logprobs:
                            list_events.append(self._token_event(RequestOutput, pointer, request_id, False, True, is_handed_off=True))
                        continue
                    list_events.append(self._token_event(RequestOutput, pointer, request_id, is_finished, is_logprobs))
                except Exception:  # noqa: BLE001
                    # one request's output the rank cannot turn into an event ends that request alone
                    detail = traceback.format_exc()
                    self._warn(f"reporting {request_id} failed, ending that request alone", detail)
                    set_handed_off.discard(request_id)
                    try:
                        engine.abort_request(request_id)
                    except Exception:  # noqa: BLE001
                        self._warn(f"aborting {request_id} failed, the rank goes on", traceback.format_exc())
                    list_events.append(self._end_event(request_id, self.FINISH_ENGINE_ABORTED, detail[-2000:]))
                    is_finished = True
                if is_finished:
                    set_live.discard(request_id)
                    set_logprobs.discard(request_id)
            set_live.difference_update(set_handed_off)
            set_logprobs.difference_update(set_handed_off)
            if list_events:
                outgoing.put(list_events)

    @staticmethod
    def _take_local_hit_tokens(engine: object, request_id: str) -> int:
        """The prompt tokens of a request's cache hit its rank kept on the GPU; read once, as the engine drops it then."""
        prefix_cache = getattr(engine, "prefix_cache", None)
        take = getattr(prefix_cache, "take_local_hit_tokens", None)
        return 0 if take is None else int(take(request_id))

    def _warn(self, what: str, detail: str) -> None:
        """A WARNING for one request's failure, on stderr (the container log), with the request id in `what`."""
        print(f"WARNING rank {self._dp_rank}: {what}:\n{detail}", file=sys.stderr, flush=True)

    @staticmethod
    def _multi_modal_data(
        command: AddCommand,
        has_multimodal: bool,
    ) -> dict | None:
        """The engine's multi_modal_data: the encoded images and their (width, height), in prompt order.

        The engine expands the prompt's n-th image placeholder by the n-th size and decodes the n-th bytes;
        a text request gets empty lists, as every request on an engine with a multimodal processor does.

        Raises:
            ValueError: the request carries images and the engine has no multimodal processor
        """
        if not has_multimodal:
            if command.list_image_bytes:
                raise ValueError("this rank's engine has no multimodal processor")
            return None
        return dict(
            image_bytes=list(command.list_image_bytes),
            image_sizes=[(int(width), int(height)) for width, height in command.list_image_sizes],
        )

    @staticmethod
    def _token_event(
        request_output,
        pointer: int,
        request_id: str,
        is_finished: bool,
        is_logprobs: bool,
        is_handed_off: bool = False,
    ) -> TokenEvent:
        """One engine output as a token event, with its log probabilities when the request asked for them.

        Args:
            request_output: DeepInfer's RequestOutput, whose static getters read a pointer
            pointer: the output
            request_id: the output's request
            is_finished: whether the request ended with it
            is_logprobs: whether to read the token's log probability and top alternatives
            is_handed_off: whether it is a prompt rank's handed-off token, reported for its log probabilities only
        """
        logprob = None
        list_top_logprobs = None
        if is_logprobs:
            logprob = request_output.get_token_logprobs(pointer)
            # the engine returns exactly the request's top_logprobs alternatives, most likely first
            list_top_logprobs = list(zip(request_output.get_top_token_ids(pointer), request_output.get_top_logprobs(pointer)))
        return TokenEvent(
            request_id=request_id,
            token_id=request_output.get_token_id(pointer),
            is_finished=is_finished,
            finish_reason=request_output.get_finish_reason(pointer) if is_finished else "",
            prompt_len=request_output.get_prompt_len(pointer),
            logprob=logprob,
            list_top_logprobs=list_top_logprobs,
            is_handed_off=is_handed_off,
        )

    @staticmethod
    def _end_event(
        request_id: str,
        finish_reason: str,
        detail: str,
    ) -> TokenEvent:
        """The end of a request the engine gives no output for."""
        return TokenEvent(
            request_id=request_id,
            token_id=None,
            is_finished=True,
            finish_reason=finish_reason,
            prompt_len=0,
            detail=detail,
        )

    def _start_intake(self) -> None:
        """Read the inbox in a thread of its own, so commands do not wait for the step loop.

        The loop used to read the inbox itself with get_nowait between steps. A multiprocessing queue hands over one
        pickled message at a time through a pipe, and a long prompt's command is about half a megabyte: while the
        service's feeder thread was still writing the next one, get_nowait found the queue empty, so the loop took in
        about one command per step and a burst of long prompts queued for minutes before the engine saw them. The
        thread blocks on the inbox and moves every command, in order, to an in-process queue the loop drains.
        """
        if os.environ.get("DEEPINFER_RANK_INTAKE", "0") != "1":
            # off by default (12-08): with the whole AgentX cache-pressure burst inside the prompt engine at once, prefix
            # loads took every state slot and the strictly ordered prefill scheduler deadlocked (reports/rca_prefill_stall_1208.md);
            # without the thread the loop reads the inbox itself, about one long prompt per step, as 2a0b1ca does
            return
        self._intake = queue.SimpleQueue()
        threading.Thread(target=self._read_inbox, name=f"rank-{self._dp_rank}-intake", daemon=True).start()

    def _read_inbox(self) -> None:
        """The intake thread: move commands from the inbox to the in-process queue until the inbox fails."""
        try:
            while True:
                self._intake.put(self._inbox.get())
        except BaseException as error:  # noqa: BLE001
            # the loop raises it: a rank that can no longer read its commands must fail, not hang
            self._intake.put(_IntakeFailure(f"the rank's inbox failed: {error!r}"))

    def _drain_inbox(self, max_add_tokens: int | None = None) -> list:
        """Take the commands waiting for this rank, in order, without blocking the step loop.

        At most COMMAND_BATCH_MAX; with max_add_tokens, the take also stops once its AddCommands hold that many prompt
        tokens (the one that crosses it is kept).
        """
        list_commands = []
        num_add_tokens = 0
        while len(list_commands) < self.COMMAND_BATCH_MAX:
            if max_add_tokens is not None and num_add_tokens >= max_add_tokens:
                break
            try:
                command = self._intake.get_nowait() if self._intake is not None else self._inbox.get_nowait()
            except queue.Empty:
                break
            if isinstance(command, _IntakeFailure):
                raise RuntimeError(command.detail)
            list_commands.append(command)
            if isinstance(command, AddCommand):
                num_add_tokens += len(command.list_token_ids)
        return list_commands
