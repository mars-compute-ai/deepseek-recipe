"""What a front process and the engine's process say to each other, and the pipe they say it over."""

import logging
import pickle
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from deepinfer_server.deepinfer_backend import NotPlaced
from deepinfer_server.deepinfer_backend import Placement
from deepinfer_server.deepinfer_backend import Submission

LOGGER_NAME = "deepinfer_server.fronts"


@dataclass(frozen=True)
class EngineFacts:
    """What the engine's process knows of the engine and a front answers from: sent when a front starts and whenever it
    changes, so a front's `/health` is at most `FrontHost.FACTS_SECONDS` behind."""

    is_ready: bool
    failure: str | None
    warmup_report: dict | None
    describe: str
    serves_images: bool
    serves_logprobs: bool
    serves_sampling_adjustments: bool
    serves_extended_sampling: bool
    prefix_block_tokens: int | None


@dataclass(frozen=True)
class Up:
    """Front to host: it answers requests now."""


@dataclass(frozen=True)
class Open:
    """Front to host: give a request to the engine. The answer is a `ForRequest` with a `Placement` or a `NotPlaced`."""

    submission: Submission


@dataclass(frozen=True)
class PrefillKnown:
    """Front to host: `RequestStreams._prefill_known`."""

    engine_request_id: str
    cached_tokens: int


@dataclass(frozen=True)
class PrefillEnded:
    """Front to host: `RequestStreams._prefill_ended`."""

    engine_request_id: str


@dataclass(frozen=True)
class AnswerKept:
    """Front to host: `RequestStreams._answer_kept`."""

    list_keys: list[bytes]


@dataclass(frozen=True)
class Close:
    """Front to host: `RequestStreams._close`."""

    engine_request_id: str
    is_finished: bool


@dataclass(frozen=True)
class ForRequest:
    """Host to front: an event for one request that no rank sent, such as its placement or a rank's failure."""

    engine_request_id: str
    event: Placement | NotPlaced | object


@dataclass(frozen=True)
class Ask:
    """Front to host: do something all fronts share and answer with a `Told` of the same number."""

    number: int
    what: str
    arguments: tuple


@dataclass(frozen=True)
class NoLongerAsked:
    """Front to host: nobody waits for the answer to this `Ask` any more."""

    number: int


@dataclass(frozen=True)
class Told:
    """Host to front: the answer to an `Ask`, or the name and the text of the error it raised."""

    number: int
    value: object = None
    error: tuple[str, str] | None = None


class Link:
    """One end of the pipe between a front and the engine's process. Sending never waits for the other end.

    Two threads carry it: one sends what `post` was given, in order, the other reads and calls `receive`. A list of the
    engine's events crosses as the bytes a rank pickled (`post_bytes`), read only by the front it is for.
    """

    def __init__(self, connection: Connection, receive: Callable[[object], None], lost: Callable[[], None], name: str) -> None:
        """
        Args:
            connection: this end of a two-way pipe
            receive: called on the reading thread with each message of the other end, in order
            lost: called on one of the link's threads when the other end is gone, or when a message could not be taken
                or sent: whoever waits for it, or for those after it, would wait for ever
            name: names the threads
        """
        self._connection = connection
        self._receive = receive
        self._lost = lost
        self._outgoing: queue.SimpleQueue = queue.SimpleQueue()
        self._sender = threading.Thread(target=self._send, name=f"{name}-send", daemon=True)
        self._reader = threading.Thread(target=self._read, name=f"{name}-read", daemon=True)

    def start(self) -> None:
        self._sender.start()
        self._reader.start()

    def post(self, message: object) -> None:
        """Send a message after those posted before it."""
        self._outgoing.put(message)

    def post_bytes(self, payload: bytes) -> None:
        """Send a message that is pickled already."""
        self._outgoing.put(payload)

    def close(self) -> None:
        """Send what was posted, then no more."""
        self._outgoing.put(None)

    def wait_read(self, seconds: float) -> bool:
        """Wait until everything the other end sent before it ended has been taken. False if that took too long."""
        self._reader.join(seconds)
        return not self._reader.is_alive()

    def _send(self) -> None:
        while True:
            message = self._outgoing.get()
            if message is None:
                return
            try:
                payload = message if isinstance(message, bytes) else pickle.dumps(message, pickle.HIGHEST_PROTOCOL)
            except Exception:
                # whoever waits for an answer to it would wait for ever
                logging.getLogger(LOGGER_NAME).exception("%s: a message could not be sent", self._sender.name)
                self._lost()
                return
            # not kept while waiting for the next one: a request's prompt and pictures can be large
            del message
            try:
                self._connection.send_bytes(payload)
            except OSError:
                # the other end is gone; the reading thread says so
                return
            del payload

    def _read(self) -> None:
        while True:
            try:
                payload = self._connection.recv_bytes()
            except (EOFError, OSError):
                break
            try:
                message = pickle.loads(payload)
                del payload
                self._receive(message)
                del message
            except Exception:
                logging.getLogger(LOGGER_NAME).exception("%s: a message could not be taken", self._reader.name)
                break
        self._lost()
