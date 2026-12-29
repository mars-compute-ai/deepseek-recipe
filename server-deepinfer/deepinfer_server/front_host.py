"""The engine's process when front processes serve the requests (`--front-processes`).

It keeps the engine, the choice of ranks and what all fronts share; the fronts (`front_process`) read, prepare and answer
the requests. One process did both, and its one interpreter lock was the limit: on the 8xB300 deployment (28 December
2026, about 100 requests in flight) an event loop that sends every token of every answer, a thread that reads them from
the ranks and the threads that hand requests to the preparation processes shared one core.
"""

import asyncio
import contextlib
import logging
import multiprocessing
import os
import signal
import socket
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from deepinfer_server.deepinfer_backend import BackendError
from deepinfer_server.deepinfer_backend import DeepInferBackend
from deepinfer_server.deepinfer_backend import NotPlaced
from deepinfer_server.deepinfer_backend import RequestSink
from deepinfer_server.front_link import LOGGER_NAME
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
from deepinfer_server.front_server import ABSENT
from deepinfer_server.service import Holds


class _FrontSink(RequestSink):
    """A request that a front serves. The ranks' own events do not come through here: they are pickled for the front."""

    def __init__(self, front: "_Front", engine_request_id: str) -> None:
        self.front = front
        self._engine_request_id = engine_request_id

    def put(self, event: object) -> None:
        self.front.link.post(ForRequest(self._engine_request_id, event))


class _Front:
    """One front process and what it has under way here."""

    def __init__(self, serial: int, index: int, process: multiprocessing.Process) -> None:
        self.serial = serial
        self.index = index
        self.process = process
        self.link: Link | None = None
        self.is_up = False
        # its requests have been aborted: one more would stay for ever
        self.is_gone = False
        self.start_time = time.monotonic()
        # the tasks its `Ask`s run in, on the host's event loop
        self.map_tasks: dict[int, asyncio.Task] = {}


class FrontHost:
    """Keeps `num_fronts` front processes, each replaced when it ends, and carries their requests to the engine.

    The fronts take connections from one listening socket. A front that ends takes only its own requests with it: they
    are aborted on the ranks, the other fronts go on, and the engine never stops for it.
    """

    FACTS_SECONDS = 0.25
    # how long the last messages of a front that ended may take to be read; they are in this machine's memory
    READ_SECONDS = 30.0
    # a front that ends this soon after its start is replaced after a pause, doubled each time up to the longest, which is
    # short: all fronts may be in theirs at once, and nobody answers then
    SHORT_LIFE_SECONDS = 30.0
    FIRST_PAUSE_SECONDS = 0.5
    LONGEST_PAUSE_SECONDS = 4.0

    def __init__(
        self,
        backend: DeepInferBackend,
        listener: socket.socket,
        num_fronts: int,
        target: Callable,
        settings: object,
        max_holds: int,
    ) -> None:
        """
        Args:
            backend: the engine; its ranks sort their events by front (`RankConfig.is_fronted`)
            listener: the listening socket every front accepts connections from
            num_fronts: how many fronts to keep
            target: a front's main function, called in its process with (settings, serial, index, connection, listener,
                counts); `front_process.serve_front`
            settings: what the function needs; picklable
            max_holds: as `Holds` takes it
        """
        self._backend = backend
        self._listener = listener
        self._num_fronts = num_fronts
        self._target = target
        self._settings = settings
        self._context = multiprocessing.get_context("spawn")
        self._lock = threading.Lock()
        # the connections each front holds (`SharedServer`)
        self._counts = self._context.RawArray("i", [ABSENT] * num_fronts)
        self._map_fronts: dict[int, _Front] = {}
        self._next_serial = 0
        self._holds = Holds(max_holds)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stopping: asyncio.Event | None = None
        self._stop_signal = signal.SIGTERM
        self._logger = logging.getLogger(LOGGER_NAME)
        # a front's keeper waits in a thread for as long as the front lives; asyncio's own threads are fewer
        self._executor = ThreadPoolExecutor(num_fronts, thread_name_prefix="front-keeper")
        backend.on_front_events = self._pass_on

    def run(self) -> None:
        """Serve until SIGTERM or SIGINT, then until the fronts have answered what they had, and end by that signal, as
        uvicorn does: the ranks never end by themselves, and a normal exit would wait for them."""
        asyncio.run(self._serve())
        signal.signal(self._stop_signal, signal.SIG_DFL)
        signal.raise_signal(self._stop_signal)

    def num_up(self) -> int:
        """The fronts that answer requests."""
        with self._lock:
            return sum(front.is_up for front in self._map_fronts.values())

    async def _serve(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stopping = asyncio.Event()
        for number in (signal.SIGTERM, signal.SIGINT):
            self._loop.add_signal_handler(number, self._stop, number)
        facts = asyncio.create_task(self._tell_facts())
        try:
            await asyncio.gather(*(self._keep_one(index) for index in range(self._num_fronts)))
        finally:
            facts.cancel()
            await asyncio.gather(facts, return_exceptions=True)

    def _stop(self, number: signal.Signals) -> None:
        """Have every front stop as uvicorn does: no new connection, then the answers under way to their end. A second
        SIGINT ends those answers too."""
        is_again = self._stopping.is_set()
        self._stop_signal = number
        self._stopping.set()
        # the fronts close theirs; while one is open, connections are made and nobody accepts them
        self._listener.close()
        with self._lock:
            list_fronts = list(self._map_fronts.values())
        for front in list_fronts:
            with contextlib.suppress(ProcessLookupError):
                if front.process.is_alive():
                    os.kill(front.process.pid, signal.SIGINT if is_again and number == signal.SIGINT else signal.SIGTERM)

    async def _keep_one(self, index: int) -> None:
        """Keep one front running until the service stops."""
        pause = self.FIRST_PAUSE_SECONDS
        while not self._stopping.is_set():
            try:
                front = await self._loop.run_in_executor(self._executor, self._start_front, index)
            except Exception:
                if self._stopping.is_set():
                    return
                # the system may have no process or descriptor to give just now; the other fronts go on
                self._logger.exception("a front could not be started; trying again in %g s", pause)
                pause = await self._pause(pause)
                continue
            if self._stopping.is_set():
                # stopped while it was being started, so `_stop` may have missed it
                front.process.terminate()
            await self._loop.run_in_executor(self._executor, front.process.join)
            num_aborted = await self._loop.run_in_executor(self._executor, self._drop, front)
            if self._stopping.is_set():
                return
            seconds = time.monotonic() - front.start_time
            self._logger.error(
                "front %d (process %d) ended with exit code %s after %.1f s; %d requests aborted",
                front.serial, front.process.pid, front.process.exitcode, seconds, num_aborted,
            )
            if seconds >= self.SHORT_LIFE_SECONDS:
                pause = self.FIRST_PAUSE_SECONDS
                continue
            pause = await self._pause(pause)

    async def _pause(self, seconds: float) -> float:
        """Wait, or until the service stops; returns the next pause."""
        try:
            await asyncio.wait_for(self._stopping.wait(), seconds)
        except TimeoutError:
            pass
        return min(seconds * 2, self.LONGEST_PAUSE_SECONDS)

    def _start_front(self, index: int) -> _Front:
        with self._lock:
            serial = self._next_serial
            self._next_serial += 1
        connection, front_connection = self._context.Pipe()
        # not a daemon: it has preparation processes of its own. It ends itself when this process is gone.
        process = self._context.Process(
            target=self._target,
            args=(self._settings, serial, index, front_connection, self._listener, self._counts),
            name=f"front-{index}",
            daemon=False,
        )
        front = _Front(serial, index, process)
        front.link = Link(
            connection,
            receive=lambda message: self._receive(front, message),
            # ended already, or no longer served: `_keep_one` replaces it either way
            lost=process.kill,
            name=f"front-{serial}",
        )
        try:
            process.start()
        except BaseException:
            connection.close()
            raise
        finally:
            # only the front holds its end now, so its end of life reads as the end of the pipe
            front_connection.close()
        front.link.post(self._facts())
        with self._lock:
            self._map_fronts[serial] = front
        front.link.start()
        return front

    def _drop(self, front: _Front) -> int:
        """Forget a front that has ended and abort what it left on the ranks; returns how many requests."""
        # what it sent before it ended is still in the pipe: a request placed after the clean-up would stay for ever
        if not front.link.wait_read(self.READ_SECONDS):
            self._logger.error("front %d: its last messages are still being read", front.serial)
        front.is_gone = True
        with self._lock:
            self._map_fronts.pop(front.serial, None)
        self._counts[front.index] = ABSENT
        front.link.close()
        self._loop.call_soon_threadsafe(self._end_all, front)
        return self._backend.close_sinks(lambda sink: isinstance(sink, _FrontSink) and sink.front is front)

    def _pass_on(self, serial: int, payload: bytes) -> None:
        """Send a front the events a rank pickled for it; on the backend's reading thread."""
        with self._lock:
            front = self._map_fronts.get(serial)
        if front is not None:
            front.link.post_bytes(payload)

    def _receive(self, front: _Front, message: object) -> None:
        """Take a front's message, on its link's reading thread."""
        if isinstance(message, Open):
            if front.is_gone:
                return
            engine_request_id = message.submission.command.request_id
            sink = _FrontSink(front, engine_request_id)
            try:
                self._backend.place(message.submission, sink, sink.put)
            except BackendError as error:
                sink.put(NotPlaced(str(error)))
        elif isinstance(message, PrefillKnown):
            self._backend._prefill_known(message.engine_request_id, message.cached_tokens)
        elif isinstance(message, PrefillEnded):
            self._backend._prefill_ended(message.engine_request_id)
        elif isinstance(message, AnswerKept):
            self._backend._answer_kept(message.list_keys)
        elif isinstance(message, Close):
            self._backend._close(message.engine_request_id, message.is_finished)
        elif isinstance(message, Up):
            front.is_up = True
            self._logger.info("front %d (process %d) is up after %.1f s", front.serial, front.process.pid, time.monotonic() - front.start_time)
        elif isinstance(message, Ask):
            self._loop.call_soon_threadsafe(self._begin, front, message)
        elif isinstance(message, NoLongerAsked):
            self._loop.call_soon_threadsafe(self._end, front, message.number)

    def _begin(self, front: _Front, ask: Ask) -> None:
        """Start on what a front asked, on the host's event loop."""
        task = asyncio.ensure_future(self._answer(front, ask))
        front.map_tasks[ask.number] = task
        task.add_done_callback(lambda _: front.map_tasks.pop(ask.number, None))

    @staticmethod
    def _end_all(front: _Front) -> None:
        for task in list(front.map_tasks.values()):
            task.cancel()

    @staticmethod
    def _end(front: _Front, number: int) -> None:
        task = front.map_tasks.get(number)
        if task is not None:
            task.cancel()

    async def _answer(self, front: _Front, ask: Ask) -> None:
        try:
            if ask.what == "flush_cache":
                value = await self._backend.flush_cache()
            elif ask.what == "decide":
                value = await self._holds.decided(*ask.arguments)
            elif ask.what == "wait":
                # the front watches the client itself and stops asking when it goes
                value = await self._holds.wait(*ask.arguments, gone=self._loop.create_future)
            else:
                raise BackendError(f"the engine's process does not know {ask.what!r}")
        except Exception as error:
            front.link.post(Told(ask.number, error=(type(error).__name__, str(error))))
        else:
            front.link.post(Told(ask.number, value))

    def _facts(self) -> EngineFacts:
        backend = self._backend
        return EngineFacts(
            is_ready=backend.is_ready(),
            failure=backend.failure(),
            warmup_report=backend.warmup_report(),
            describe=backend.describe(),
            serves_images=backend.serves_images(),
            serves_logprobs=backend.serves_logprobs(),
            serves_sampling_adjustments=backend.serves_sampling_adjustments(),
            serves_extended_sampling=backend.serves_extended_sampling(),
            prefix_block_tokens=backend.prefix_block_tokens(),
        )

    async def _tell_facts(self) -> None:
        """Tell every front when what the engine says of itself changes."""
        told = None
        set_told: set[int] = set()
        while True:
            try:
                facts = self._facts()
            except Exception:
                # the fronts' `/health` depends on this task
                self._logger.exception("the engine's state could not be read")
                await asyncio.sleep(self.FACTS_SECONDS)
                continue
            if facts != told:
                told = facts
                set_told = set()
            with self._lock:
                list_fronts = [front for front in self._map_fronts.values() if front.serial not in set_told]
            for front in list_fronts:
                front.link.post(facts)
                set_told.add(front.serial)
            await asyncio.sleep(self.FACTS_SECONDS)
