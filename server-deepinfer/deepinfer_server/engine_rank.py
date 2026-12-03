import os
import queue
import sys
import traceback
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


@dataclass(frozen=True)
class AddCommand:
    """A request for one rank to start.

    Attributes:
        request_id: the service's request id
        list_token_ids: the encoded prompt
        map_sampling: keyword arguments of DeepInfer's SamplingParams
        decode_rank: on a prompt rank, the completion rank that decodes the request
        use_prefix_cache: False keeps the request out of the prefix cache, as warm-up requests are
        use_decode_writeback: False when no next prompt repeats the answer, so it is not written back
        list_image_bytes: the encoded images the prompt's image placeholders refer to, in order
        list_image_sizes: (width, height) of each image as encoded, which sets its image tokens
    """

    request_id: str
    list_token_ids: list[int]
    map_sampling: dict
    decode_rank: int | None = None
    use_prefix_cache: bool = True
    use_decode_writeback: bool = True
    list_image_bytes: tuple[bytes, ...] = ()
    list_image_sizes: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class AbortCommand:
    """A request for one rank to drop.

    Attributes:
        request_id: the service's request id
    """

    request_id: str


@dataclass(frozen=True)
class FlushCommand:
    """A request to drop every cached prefix; the store is shared, so one rank does it for all."""


@dataclass(frozen=True)
class PrefillEvent:
    """A request was queued for prefill; the prompt tokens its prefix-cache hit covers.

    Attributes:
        request_id: the service's request id
        cached_tokens: the prompt tokens loaded from the prefix cache, 0 on a miss
    """

    request_id: str
    cached_tokens: int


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

    Attributes:
        request_id: the service's request id
        token_id: the token, or None for an end without a new token
        is_finished: whether the request ended with this event
        finish_reason: the engine's reason when it ended
        prompt_len: the prompt length the engine counted
    """

    request_id: str
    token_id: int | None
    is_finished: bool
    finish_reason: str
    prompt_len: int


@dataclass(frozen=True)
class RankStatus:
    """A rank's life-cycle notice to the service.

    Attributes:
        dp_rank: the rank
        state: ready, or failed
        detail: the traceback of a failure
        pd_role: the rank's instance: off, prompt or completion
    """

    dp_rank: int
    state: str
    detail: str
    pd_role: str = "off"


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
    FINISH_DROPPED = "FINISHED_IGNORED"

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
            max_num_batched_tokens=self._config.max_num_batched_tokens,
            gpu_memory_utilization=self._config.gpu_memory_utilization,
        )
        import numpy as np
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
            )
        )
        is_prompt = role == self.ROLE_PROMPT
        is_completion = role == self.ROLE_COMPLETION
        set_live = set()
        while True:
            list_prefill_events = []
            for command in self._drain_inbox():
                if isinstance(command, FlushCommand):
                    try:
                        self._outbox.put(FlushEvent(num_removed=engine.clear_prefix_cache(), detail=""))
                    except RuntimeError as error:
                        self._outbox.put(FlushEvent(num_removed=-1, detail=str(error)))
                elif isinstance(command, AddCommand):
                    map_extra = {}
                    if is_prompt and command.decode_rank is not None:
                        map_extra["pd_decode_rank"] = command.decode_rank
                    if not command.use_prefix_cache:
                        map_extra["prefix_cache"] = False
                    if not command.use_decode_writeback:
                        map_extra["decode_writeback"] = False
                    seq = engine.add_request(
                        user_id="0",
                        request_id=command.request_id,
                        sampling_params=SamplingParams(**command.map_sampling),
                        prompt_token_ids=np.asarray(command.list_token_ids, dtype=np.int32),
                        multi_modal_data=dict(
                            image_bytes=list(command.list_image_bytes),
                            image_sizes=[tuple(size) for size in command.list_image_sizes],
                        )
                        if has_multimodal
                        else None,
                        extra=map_extra or None,
                    )
                    list_prefill_events.append(
                        PrefillEvent(
                            request_id=command.request_id,
                            cached_tokens=0 if seq is None else seq.cached_hit_tokens,
                        )
                    )
                    if seq is None:
                        # the engine dropped the request (e.g. a token outside the vocabulary) and will never step
                        # it: end it now instead of leaving the caller waiting
                        list_prefill_events.append(
                            TokenEvent(
                                request_id=command.request_id,
                                token_id=None,
                                is_finished=True,
                                finish_reason=self.FINISH_DROPPED,
                                prompt_len=len(command.list_token_ids),
                            )
                        )
                    else:
                        set_live.add(command.request_id)
                elif is_completion:
                    engine.abort_request(command.request_id)
                    set_live.discard(command.request_id)
                elif command.request_id in set_live:
                    engine.abort_request(command.request_id)
                    set_live.discard(command.request_id)
            if list_prefill_events:
                self._outbox.put(list_prefill_events)
            list_events = []
            list_pointers = engine.step()
            if is_completion:
                for admitted in engine.take_admitted():
                    set_live.add(admitted.request_id)
                    list_events.extend(
                        TokenEvent(
                            request_id=admitted.request_id,
                            token_id=token_id,
                            is_finished=False,
                            finish_reason="",
                            prompt_len=admitted.prompt_len,
                        )
                        for token_id in admitted.output_token_ids
                    )
            for pointer in list_pointers:
                request_id = RequestOutput.get_request_id(pointer)
                if request_id not in set_live:
                    continue
                is_finished = RequestOutput.get_finished(pointer)
                if is_prompt and not is_finished:
                    set_live.discard(request_id)
                    continue
                list_events.append(
                    TokenEvent(
                        request_id=request_id,
                        token_id=RequestOutput.get_token_id(pointer),
                        is_finished=is_finished,
                        finish_reason=RequestOutput.get_finish_reason(pointer) if is_finished else "",
                        prompt_len=RequestOutput.get_prompt_len(pointer),
                    )
                )
                if is_finished:
                    set_live.discard(request_id)
            if list_events:
                self._outbox.put(list_events)

    def _drain_inbox(self) -> list:
        """Take the commands waiting for this rank without blocking the step loop."""
        list_commands = []
        while len(list_commands) < self.COMMAND_BATCH_MAX:
            try:
                list_commands.append(self._inbox.get_nowait())
            except queue.Empty:
                break
        return list_commands
