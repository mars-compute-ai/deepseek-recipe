"""uvicorn on a listening socket several front processes share, which leaves a connection to a front that has fewer."""

import asyncio
import errno
import logging
import socket
from collections.abc import MutableSequence
import uvicorn
from deepinfer_server.front_link import LOGGER_NAME

ABSENT = 1 << 30
"""The count of a front that is not there."""


class SharedServer(uvicorn.Server):
    """A uvicorn server that is one of several on a socket.

    Left to the kernel, one front can hold three times the connections of another: whichever wakes first accepts, and a
    gateway that keeps its connections sends its requests over them for as long as it lives. So the fronts tell each other
    how many they hold, in shared memory, and one that is ahead waits a few milliseconds before it accepts. It accepts then
    even if nobody else did: a front that hangs delays a connection, and never holds one up.
    """

    WAIT_SECONDS_EACH = 0.002
    WAIT_SECONDS_MOST = 0.02
    # what an event loop may take to notice a connection that ended
    COUNT_SECONDS = 0.05
    # after the system has refused a socket for want of descriptors or memory, as asyncio waits
    REFUSED_SECONDS = 1.0
    SET_REFUSALS = {errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM}

    def __init__(self, config: uvicorn.Config, counts: MutableSequence[int], index: int) -> None:
        """
        Args:
            config: uvicorn's configuration
            counts: the connections each front holds, `ABSENT` for one that is not there
            index: this front's place in it
        """
        super().__init__(config)
        self._counts = counts
        self._index = index
        self._listener: socket.socket | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._counter: asyncio.TimerHandle | None = None
        self._set_opening: set[asyncio.Task] = set()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await self.lifespan.startup()
        if self.lifespan.should_exit:
            self.should_exit = True
            return
        (self._listener,) = sockets
        self._listener.setblocking(False)
        self._loop = asyncio.get_running_loop()
        self.servers = []
        self._count()
        self._loop.add_reader(self._listener, self._arrived)
        self.started = True

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        if self._listener is not None:
            self._loop.remove_reader(self._listener)
            self._listener = None
        for timer in (self._timer, self._counter):
            if timer is not None:
                timer.cancel()
        self._counts[self._index] = ABSENT
        await super().shutdown(sockets)

    def _num_held(self) -> int:
        return len(self.server_state.connections) + len(self._set_opening)

    def _count(self) -> None:
        """Say how many connections this front holds, and go on saying it."""
        self._counts[self._index] = self._num_held()
        self._counter = self._loop.call_later(self.COUNT_SECONDS, self._count)

    def _arrived(self) -> None:
        """A connection waits: take it, or leave it to a front that has fewer for as long as this one is ahead."""
        num_ahead = self._num_held() - min(self._counts)
        if num_ahead <= 0:
            self._accept()
            return
        self._loop.remove_reader(self._listener)
        self._timer = self._loop.call_later(min(num_ahead * self.WAIT_SECONDS_EACH, self.WAIT_SECONDS_MOST), self._waited)

    def _waited(self) -> None:
        self._timer = None
        if self._accept():
            self._loop.add_reader(self._listener, self._arrived)

    def _accept(self) -> bool:
        """Take one connection if one still waits. False when the system refused it: the listener is left alone then."""
        try:
            connection, _ = self._listener.accept()
        except (BlockingIOError, InterruptedError, ConnectionAbortedError):
            # another front took it, or its client is gone
            return True
        except OSError as error:
            if error.errno not in self.SET_REFUSALS:
                raise
            logging.getLogger(LOGGER_NAME).error("no connection can be accepted: %s", error)
            self._loop.remove_reader(self._listener)
            self._timer = self._loop.call_later(self.REFUSED_SECONDS, self._waited)
            return False
        connection.setblocking(False)
        task = self._loop.create_task(self._loop.connect_accepted_socket(self._protocol, connection))
        self._set_opening.add(task)
        task.add_done_callback(self._opened)
        self._counts[self._index] = self._num_held()
        return True

    def _opened(self, task: asyncio.Task) -> None:
        self._set_opening.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logging.getLogger(LOGGER_NAME).error("a connection could not be opened: %r", task.exception())

    def _protocol(self) -> asyncio.Protocol:
        return self.config.http_protocol_class(
            config=self.config,
            server_state=self.server_state,
            app_state=self.lifespan.state,
        )
