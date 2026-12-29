"""The backend a front process's service has: the engine, reached through the engine's process (`front_host`)."""

import asyncio
import itertools
import threading
from collections.abc import Awaitable
from collections.abc import Callable
from multiprocessing.connection import Connection
from deepinfer_server.deepinfer_backend import BackendError
from deepinfer_server.deepinfer_backend import RequestStreams
from deepinfer_server.deepinfer_backend import Submission
from deepinfer_server.deepinfer_backend import on_loop
from deepinfer_server.engine_rank import FrontRequestId
from deepinfer_server.front_link import AnswerKept
from deepinfer_server.front_link import Ask
from deepinfer_server.front_link import Close
from deepinfer_server.front_link import EngineFacts
from deepinfer_server.front_link import ForRequest
from deepinfer_server.front_link import Link
from deepinfer_server.front_link import NoLongerAsked
from deepinfer_server.front_link import Open
from deepinfer_server.front_link import PrefillEnded
from deepinfer_server.front_link import PrefillKnown
from deepinfer_server.front_link import Told
from deepinfer_server.front_link import Up
from deepinfer_server.service import HoldConflict
from deepinfer_server.service import HoldsFull


class FrontBackend(RequestStreams):
    """The requests' half of the DeepInfer backend, in a front process."""

    MAP_ERRORS = {error.__name__: error for error in (BackendError, HoldConflict, HoldsFull)}

    def __init__(
        self,
        connection: Connection,
        serial: int,
        eos_token_id: int,
        list_thinking_end_ids: list[int],
        is_pd: bool,
        lost: Callable[[], None],
    ) -> None:
        """
        Args:
            connection: the pipe to the engine's process
            serial: this front's number, which no other front of the service has had
            eos_token_id, list_thinking_end_ids, is_pd: as `DeepInferBackend` has them
            lost: called on a thread when the engine's process is gone
        """
        super().__init__(eos_token_id=eos_token_id, list_thinking_end_ids=list_thinking_end_ids, is_pd=is_pd)
        self._serial = serial
        self._facts: EngineFacts | None = None
        self._is_told = threading.Event()
        self._map_streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._map_asked: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Future]] = {}
        self._numbers = itertools.count()
        self._request_numbers = itertools.count()
        self._link = Link(connection, receive=self._receive, lost=lost, name="engine")

    def start(self, seconds: float) -> None:
        """Begin to talk to the engine's process and wait for what it says of the engine."""
        self._link.start()
        if not self._is_told.wait(seconds):
            raise BackendError(f"the engine's process said nothing in {seconds:g} s")

    def say_up(self) -> None:
        """Tell the engine's process that this front answers requests."""
        self._link.post(Up())

    def is_ready(self) -> bool:
        return self._facts.is_ready

    def failure(self) -> str | None:
        return self._facts.failure

    def warmup_report(self) -> dict | None:
        return self._facts.warmup_report

    def describe(self) -> str:
        return self._facts.describe

    def serves_images(self) -> bool:
        return self._facts.serves_images

    def serves_logprobs(self) -> bool:
        return self._facts.serves_logprobs

    def serves_sampling_adjustments(self) -> bool:
        return self._facts.serves_sampling_adjustments

    def serves_extended_sampling(self) -> bool:
        return self._facts.serves_extended_sampling

    def prefix_block_tokens(self) -> int | None:
        return self._facts.prefix_block_tokens

    async def flush_cache(self) -> int:
        return await self.ask("flush_cache")

    async def ask(self, what: str, *arguments: object) -> object:
        """Have the engine's process do something all fronts share (`FrontHost._answer`).

        Raises:
            BackendError, HoldConflict, HoldsFull: as the engine's process raised it
        """
        loop = asyncio.get_running_loop()
        number = next(self._numbers)
        future = loop.create_future()
        self._map_asked[number] = (loop, future)
        self._link.post(Ask(number, what, arguments))
        is_told = False
        try:
            told = await future
            is_told = True
        finally:
            del self._map_asked[number]
            if not is_told:
                self._link.post(NoLongerAsked(number))
        if told.error is not None:
            name, text = told.error
            raise self.MAP_ERRORS.get(name, BackendError)(text)
        return told.value

    def _engine_request_id(self, request_id: str) -> str:
        return FrontRequestId.of(self._serial, next(self._request_numbers), request_id)

    def _open(self, submission: Submission, loop: asyncio.AbstractEventLoop, events: asyncio.Queue) -> None:
        self._map_streams[submission.command.request_id] = (loop, events)
        self._link.post(Open(submission))

    def _prefill_known(self, engine_request_id: str, cached_tokens: int) -> None:
        self._link.post(PrefillKnown(engine_request_id, cached_tokens))

    def _prefill_ended(self, engine_request_id: str) -> None:
        self._link.post(PrefillEnded(engine_request_id))

    def _answer_kept(self, list_keys: list[bytes]) -> None:
        self._link.post(AnswerKept(list_keys))

    def _close(self, engine_request_id: str, is_finished: bool) -> None:
        self._map_streams.pop(engine_request_id, None)
        self._link.post(Close(engine_request_id, is_finished))

    def _receive(self, message: object) -> None:
        """Take a message of the engine's process, on the link's reading thread."""
        if isinstance(message, list):
            # a step's events; one wake-up of the loop for all of them, as `DeepInferBackend._read_outbox`
            map_deliveries: dict[asyncio.AbstractEventLoop, list[tuple[asyncio.Queue, object]]] = {}
            for event in message:
                stream = self._map_streams.get(event.request_id)
                if stream is not None:
                    loop, events = stream
                    map_deliveries.setdefault(loop, []).append((events, event))
            for loop, list_deliveries in map_deliveries.items():
                on_loop(loop, self._deliver, list_deliveries)
        elif isinstance(message, ForRequest):
            stream = self._map_streams.get(message.engine_request_id)
            if stream is not None:
                loop, events = stream
                on_loop(loop, events.put_nowait, message.event)
        elif isinstance(message, EngineFacts):
            self._facts = message
            self._is_told.set()
        elif isinstance(message, Told):
            asked = self._map_asked.get(message.number)
            if asked is not None:
                loop, future = asked
                on_loop(loop, self._answer, future, message)

    @staticmethod
    def _answer(future: asyncio.Future, told: Told) -> None:
        if not future.done():
            future.set_result(told)


class FrontHolds:
    """Held requests and their decisions for a service of several fronts (`service.Holds`): a decision may come to
    another front than the request it is for, so the engine's process keeps them."""

    def __init__(self, backend: FrontBackend) -> None:
        self._backend = backend

    async def decided(self, hold_id: str, decision: str, now: float, lapse_seconds: float) -> str:
        """`service.Holds.decided`."""
        return await self._backend.ask("decide", hold_id, decision, now, lapse_seconds)

    async def wait(self, hold_id: str, now: float, seconds: float, gone: Callable[[], Awaitable[None]]) -> str:
        """`service.Holds.wait`."""
        decision = asyncio.ensure_future(self._backend.ask("wait", hold_id, now, seconds))
        watch = asyncio.ensure_future(gone())
        try:
            done, _ = await asyncio.wait({decision, watch}, return_when=asyncio.FIRST_COMPLETED)
            return decision.result() if decision in done else "gone"
        finally:
            for task in (decision, watch):
                task.cancel()
            await asyncio.gather(decision, watch, return_exceptions=True)
