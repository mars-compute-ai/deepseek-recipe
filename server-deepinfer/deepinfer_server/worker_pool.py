"""Processes that each answer one call at a time, for work that must not share the service's interpreter lock.

A call is a small picklable header and a body of bytes; its answer is a small picklable reply and parts of bytes. Header
and reply cross a pipe. The body and the parts cross a file in memory that the two processes share, so the calling thread
moves them in one system call each, without the interpreter lock: written to a pipe, 50 MB of pictures would wait for the
lock once per few hundred kilobytes, which is what a busy service has least of.
"""

import atexit
import hashlib
import logging
import multiprocessing
import os
import signal
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import Connection

LOGGER_NAME = "deepinfer_server.workers"

Handler = Callable[[object, bytes], tuple[object, list]]
"""Answers one call in a worker: (header, body) to (reply, parts). It must not raise."""


class WorkerLost(Exception):
    """No process could finish the call: it ended or ran out of time."""


class _NotTaken(Exception):
    """The worker ended before the call reached it."""


class _NoRoom(Exception):
    """The body or the answer did not fit into the shared file's file system."""


@dataclass(frozen=True)
class WorkerAnswer:
    """What a worker answered.

    Attributes:
        reply: the handler's reply
        list_parts: the handler's parts
        wait_seconds: how long the call waited for a free process
    """

    reply: object
    list_parts: list[bytes]
    wait_seconds: float


class SharedFile:
    """Reading and writing the file a worker shares with the service. Nothing stays in it once it is read."""

    @staticmethod
    def write(file: int, list_parts: list) -> list[int]:
        """Write the parts one after another and return their sizes in bytes."""
        offset = 0
        list_sizes = []
        for part in list_parts:
            view = memoryview(part).cast("B")
            list_sizes.append(len(view))
            while len(view):
                num_written = os.pwrite(file, view, offset)
                offset += num_written
                view = view[num_written:]
        return list_sizes

    @staticmethod
    def take(file: int, list_sizes: list[int]) -> list[bytes]:
        """Read the parts of these sizes and empty the file."""
        offset = 0
        list_parts = []
        for size in list_sizes:
            list_chunks = []
            while size:
                chunk = os.pread(file, size, offset)
                if not chunk:
                    raise EOFError("the shared file is shorter than announced")
                list_chunks.append(chunk)
                offset += len(chunk)
                size -= len(chunk)
            list_parts.append(list_chunks[0] if len(list_chunks) == 1 else b"".join(list_chunks))
        os.ftruncate(file, 0)
        return list_parts


def _work(connection: Connection, path: str, factory: Callable[[], Handler], map_env: dict[str, str]) -> None:
    """A worker process: build the handler, say so, then answer calls until the service closes the pipe or is gone."""
    # an interrupt at the terminal goes to every process of the group; the service decides when its workers end
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # before the factory loads the libraries that read them
    os.environ.update(map_env)
    file = os.open(path, os.O_RDWR)
    handler = factory()
    try:
        connection.send("ready")
        while True:
            header, size = connection.recv()
            (body,) = SharedFile.take(file, [size])
            reply, list_parts = handler(header, body)
            try:
                list_sizes = SharedFile.write(file, list_parts)
            except OSError:
                os.ftruncate(file, 0)
                connection.send(None)
            else:
                connection.send((reply, list_sizes))
            # a request's text and pictures are not kept while the worker waits for the next call
            del header, body, reply, list_parts
    except (EOFError, ConnectionError):
        return


class _Worker:
    """One process with its pipe and its shared file. The pool's lock guards `is_busy` and `is_ended`."""

    def __init__(
        self,
        context: multiprocessing.context.BaseContext,
        factory: Callable[[], Handler],
        map_env: dict[str, str],
    ) -> None:
        """Start the process, without waiting for its handler."""
        self.is_busy = False
        self.is_ended = False
        self._connection, connection = context.Pipe()
        self._file, self._path = tempfile.mkstemp(
            prefix="deepinfer-worker-",
            dir="/dev/shm" if os.path.isdir("/dev/shm") else None,
        )
        self.process = context.Process(
            target=_work,
            args=(connection, self._path, factory, map_env),
            name="deepinfer-worker",
            daemon=True,
        )
        try:
            self.process.start()
        except BaseException:
            os.unlink(self._path)
            self.close()
            raise
        finally:
            # only the worker holds its end now, so its end of life reads as the end of the pipe
            connection.close()

    def wait_until_built(self, seconds: float) -> None:
        """Wait for the process to have built its handler; raises as `call`."""
        try:
            self._receive(seconds)
        finally:
            # both processes have it open, or the worker is not going to
            os.unlink(self._path)

    def call(self, header: object, body: bytes, seconds: float) -> tuple[object, list[bytes]]:
        """Have the worker answer one call.

        Raises:
            _NotTaken: the worker had already ended, or ended without reading the body
            _NoRoom: the shared file cannot hold the call or its answer; the worker is well
            TimeoutError: no answer in `seconds`
            EOFError, OSError: the worker ended
        """
        try:
            (size,) = SharedFile.write(self._file, [body])
        except OSError as error:
            os.ftruncate(self._file, 0)
            raise _NoRoom(str(error)) from error
        try:
            self._connection.send((header, size))
        except ConnectionError as error:
            raise _NotTaken from error
        try:
            answer = self._receive(seconds)
        except (EOFError, ConnectionError) as error:
            # the worker empties the file as it reads it
            if size and os.fstat(self._file).st_size == size:
                raise _NotTaken from error
            raise
        if answer is None:
            raise _NoRoom("the answer does not fit")
        reply, list_sizes = answer
        return reply, SharedFile.take(self._file, list_sizes)

    def close(self) -> None:
        """Release the pipe and the file. Nobody may be using them."""
        self._connection.close()
        os.close(self._file)

    def _receive(self, seconds: float) -> object:
        if not self._connection.poll(seconds):
            raise TimeoutError(f"no answer in {seconds:g} s")
        return self._connection.recv()


class WorkerPool:
    """`num_workers` processes, each replaced when it ends.

    A thread per process starts it, waits for its end and starts the next one. A call takes a free process, waiting a
    moment for one while all are busy; past that the caller does the work itself, so calls that take long (pictures to
    fetch from a slow host) do not hold up the others. A process that ends under a call takes only that call with it,
    which gets one more try on another process. It may have caused the end itself, so from then on it is refused, not
    handed back to run in the service, and so is the same body when the client sends it again.
    """

    NUM_TRIES = 2
    WAIT_SECONDS = 1.0
    # a call that lost its process cannot fall back on the service, so it waits longer for its second one
    RETRY_WAIT_SECONDS = 10.0
    # how long, and how many, bodies that ended their processes are remembered
    REFUSE_SECONDS = 600.0
    MAX_REFUSED = 1024
    START_SECONDS = 300.0
    # a process that ends this soon after its start is replaced after a pause, doubled each time up to the longest
    SHORT_LIFE_SECONDS = 30.0
    FIRST_PAUSE_SECONDS = 1.0
    LONGEST_PAUSE_SECONDS = 60.0
    # after SIGTERM, which the whole process group gets when the service is being stopped
    TERMINATED_PAUSE_SECONDS = 10.0
    CLOSE_SECONDS = 5.0

    def __init__(
        self,
        factory: Callable[[], Handler],
        num_workers: int,
        call_seconds: float,
        map_env: dict[str, str] | None = None,
    ) -> None:
        """Begin starting the processes, without waiting for them.

        Args:
            factory: builds a worker's handler, in the worker; picklable
            num_workers: how many processes to keep
            call_seconds: how long one call may take before its process is ended
            map_env: environment variables a worker sets before it calls the factory
        """
        self._context = multiprocessing.get_context("spawn")
        self._factory = factory
        self._call_seconds = call_seconds
        self._map_env = dict(map_env or {})
        self.num_workers = num_workers
        self._condition = threading.Condition()
        self._list_started: list[_Worker] = []
        # those of them that have built their handler
        self._list_running: list[_Worker] = []
        # the last one freed is the next one used: its caches are warm
        self._list_free: list[_Worker] = []
        self._closed = threading.Event()
        self._num_returned = 0
        # digests of bodies that ended their processes, oldest first, with the time each is forgotten
        self._map_refused: dict[bytes, float] = {}
        self._logger = logging.getLogger(LOGGER_NAME)
        self._list_keepers = [
            threading.Thread(target=self._keep_one, name=f"worker-keeper-{index}", daemon=True) for index in range(num_workers)
        ]
        for keeper in self._list_keepers:
            keeper.start()
        # runs before multiprocessing's own exit handler, which would wait for a process a keeper starts meanwhile
        atexit.register(self.close)

    def num_running(self) -> int:
        """The processes that are up, busy ones included."""
        with self._condition:
            return len(self._list_running)

    def num_returned(self) -> int:
        """The calls returned to their callers so far because no process could take them."""
        with self._condition:
            return self._num_returned

    def call(self, header: object, body: bytes) -> WorkerAnswer | None:
        """Answer one call in a worker, blocking the calling thread.

        Returns:
            the answer, or None when no process can take the call (none is up or free, or the shared memory is full), so
            that the caller does the work itself

        Raises:
            WorkerLost: the processes given the call ended, it ran out of time, or its body has ended processes before
        """
        self._check_refused(body)
        start_time = time.monotonic()
        cause: Exception | None = None
        num_lost = 0
        while num_lost < self.NUM_TRIES:
            worker = self._take(self.WAIT_SECONDS if cause is None else self.RETRY_WAIT_SECONDS)
            if worker is None:
                if cause is None:
                    return self._returned()
                break
            wait_seconds = time.monotonic() - start_time
            is_sound = False
            try:
                reply, list_parts = worker.call(header, body, self._call_seconds)
                is_sound = True
                return WorkerAnswer(reply, list_parts, wait_seconds)
            except _NotTaken:
                # it ended while it was free, which says nothing about this call
                continue
            except _NoRoom as error:
                is_sound = True
                self._logger.warning("the shared memory is full: %s", error)
                if cause is None:
                    return self._returned()
                break
            except TimeoutError as error:
                # another try would take as long
                raise WorkerLost(str(error)) from error
            except (EOFError, OSError) as error:
                cause = error
                num_lost += 1
            finally:
                self._give_back(worker, is_sound)
        self._refuse(body)
        raise WorkerLost(f"the process ended: {type(cause).__name__} {cause}") from cause

    def _returned(self) -> None:
        """Count a call its caller has to do itself."""
        with self._condition:
            self._num_returned += 1

    def _refuse(self, body: bytes) -> None:
        """Remember a body whose call ended its processes."""
        digest = hashlib.sha256(body).digest()
        with self._condition:
            self._map_refused.pop(digest, None)
            self._map_refused[digest] = time.monotonic() + self.REFUSE_SECONDS
            if len(self._map_refused) > self.MAX_REFUSED:
                del self._map_refused[next(iter(self._map_refused))]

    def _check_refused(self, body: bytes) -> None:
        """Raise WorkerLost for a body that ended its processes not long ago."""
        if not self._map_refused:
            return
        digest = hashlib.sha256(body).digest()
        with self._condition:
            if self._map_refused.get(digest, 0.0) > time.monotonic():
                raise WorkerLost("the same body ended its processes before")

    def close(self) -> None:
        """End every process and start no more."""
        atexit.unregister(self.close)
        with self._condition:
            self._closed.set()
            for worker in self._list_started:
                worker.process.kill()
            self._condition.notify_all()
        end_time = time.monotonic() + self.CLOSE_SECONDS
        for keeper in self._list_keepers:
            keeper.join(max(0.0, end_time - time.monotonic()))

    def _take(self, seconds: float) -> _Worker | None:
        """A free process, waiting up to `seconds` while all are busy; None when there is none, or none is up."""
        with self._condition:
            self._condition.wait_for(lambda: self._list_free or not self._list_running or self._closed.is_set(), seconds)
            if not self._list_free or self._closed.is_set():
                return None
            worker = self._list_free.pop()
            worker.is_busy = True
            return worker

    def _give_back(self, worker: _Worker, is_sound: bool) -> None:
        """End the caller's use of a process; one that failed its call is ended and its keeper replaces it."""
        with self._condition:
            worker.is_busy = False
            if worker.is_ended:
                # its keeper left the closing to this caller
                worker.close()
            elif is_sound:
                self._list_free.append(worker)
                self._condition.notify()
            else:
                worker.process.kill()

    def _keep_one(self) -> None:
        """Keep one process up until the pool closes."""
        pause_seconds = self.FIRST_PAUSE_SECONDS
        while not self._closed.is_set():
            start_time = time.monotonic()
            exit_code = None
            try:
                verb, exit_code = self._run_one()
                reason = f"{verb}, exit code {exit_code}"
            except OSError as error:
                reason = f"did not start: {error}"
            if exit_code == -signal.SIGTERM and self._closed.wait(self.TERMINATED_PAUSE_SECONDS):
                return
            if self._closed.is_set():
                return
            self._logger.warning("a worker process %s; starting another", reason)
            if time.monotonic() - start_time < self.SHORT_LIFE_SECONDS:
                self._closed.wait(pause_seconds)
                pause_seconds = min(2 * pause_seconds, self.LONGEST_PAUSE_SECONDS)
            else:
                pause_seconds = self.FIRST_PAUSE_SECONDS

    def _run_one(self) -> tuple[str, int | None]:
        """Start a process, offer it to calls until it ends, and return how it ended and its exit code."""
        worker = _Worker(self._context, self._factory, self._map_env)
        with self._condition:
            self._list_started.append(worker)
            if self._closed.is_set():
                worker.process.kill()
        verb = "ended"
        try:
            worker.wait_until_built(self.START_SECONDS)
        except (EOFError, OSError):
            verb = "ended before it was ready"
            worker.process.kill()
        else:
            with self._condition:
                self._list_running.append(worker)
                self._list_free.append(worker)
                self._condition.notify()
        worker.process.join()
        with self._condition:
            worker.is_ended = True
            for list_workers in (self._list_started, self._list_running, self._list_free):
                if worker in list_workers:
                    list_workers.remove(worker)
            if not worker.is_busy:
                # a caller still using the pipe and the file closes them itself: their numbers could be taken at once
                worker.close()
            # a caller waiting for a free process learns when none is up
            self._condition.notify_all()
        return verb, worker.process.exitcode
