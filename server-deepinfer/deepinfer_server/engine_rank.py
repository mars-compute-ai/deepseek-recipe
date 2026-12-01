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
    """

    deepinfer_root: str
    model_path: str
    dp_size: int
    max_model_len: int
    max_num_seqs: int
    max_num_batched_tokens: int
    gpu_memory_utilization: float


@dataclass(frozen=True)
class AddCommand:
    """A request for one rank to start.

    Attributes:
        request_id: the service's request id
        list_token_ids: the encoded prompt
        map_sampling: keyword arguments of DeepInfer's SamplingParams
    """

    request_id: str
    list_token_ids: list[int]
    map_sampling: dict


@dataclass(frozen=True)
class AbortCommand:
    """A request for one rank to drop.

    Attributes:
        request_id: the service's request id
    """

    request_id: str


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
    """

    dp_rank: int
    state: str
    detail: str


class EngineRank:
    """The loop of one data-parallel rank: take commands, step the engine, report tokens.

    Every rank steps on every iteration, a placeholder step when it holds no request,
    so the expert-parallel collectives of the other ranks always find a partner.
    """

    STATE_READY = "ready"
    STATE_FAILED = "failed"
    COMMAND_BATCH_MAX = 256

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
            outbox.put(RankStatus(dp_rank=dp_rank, state=EngineRank.STATE_FAILED, detail=traceback.format_exc()))
            raise

    def _run(self) -> None:
        """Build the engine, report ready, then step forever."""
        sys.path.insert(0, os.path.join(self._config.deepinfer_root, "examples"))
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
        self._outbox.put(RankStatus(dp_rank=self._dp_rank, state=self.STATE_READY, detail=""))
        set_live = set()
        while True:
            for command in self._drain_inbox():
                if isinstance(command, AddCommand):
                    engine.add_request(
                        user_id="0",
                        request_id=command.request_id,
                        sampling_params=SamplingParams(**command.map_sampling),
                        prompt_token_ids=np.asarray(command.list_token_ids, dtype=np.int32),
                        multi_modal_data=dict(image_bytes=[], image_sizes=[]) if has_multimodal else None,
                    )
                    set_live.add(command.request_id)
                elif command.request_id in set_live:
                    engine.abort_request(command.request_id)
                    set_live.discard(command.request_id)
            list_events = []
            for pointer in engine.step():
                request_id = RequestOutput.get_request_id(pointer)
                if request_id not in set_live:
                    continue
                is_finished = RequestOutput.get_finished(pointer)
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
