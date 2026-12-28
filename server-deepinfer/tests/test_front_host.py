"""The engine's process keeps its fronts and its books through what can go wrong between them."""

import asyncio
import errno
import logging
import pickle
import socket
import threading
import time
import pytest
import uvicorn
from deepinfer_server.deepinfer_backend import DeepInferBackend
from deepinfer_server.deepinfer_backend import Submission
from deepinfer_server.engine_rank import AddCommand
from deepinfer_server.engine_rank import FrontRequestId
from deepinfer_server.engine_rank import RankConfig
from deepinfer_server.front_host import FrontHost
from deepinfer_server.front_link import Ask
from deepinfer_server.front_link import Link
from deepinfer_server.front_link import Open
from deepinfer_server.front_link import Up
from deepinfer_server.front_server import ABSENT
from deepinfer_server.front_server import SharedServer
from test_prepare_processes import wait_until

# few and small enough to fit into the pipe, so a front can end before any is read
NUM_OPENS = 12


class Inbox:
    def put(self, command: object) -> None:
        pass


def build_backend() -> DeepInferBackend:
    backend = DeepInferBackend(
        RankConfig("/nonexistent", "/nonexistent", dp_size=2, max_model_len=4096, max_num_seqs=8, max_num_batched_tokens=512, gpu_memory_utilization=0.5),
        eos_token_id=1, list_thinking_end_ids=[2], is_pd=True, prefill_balance="tokens",
    )
    backend._list_inboxes = [Inbox() for _ in backend._list_inboxes]
    return backend


def open_and_end(settings: str, serial: int, index: int, connection, listener: socket.socket, counts) -> None:
    """A front that gives the engine requests; with "end" it is gone right after."""
    connection.send_bytes(pickle.dumps(Up()))
    for number in range(NUM_OPENS):
        command = AddCommand(request_id=FrontRequestId.of(serial, f"r{number}"), list_token_ids=[5] * 4, map_sampling={})
        connection.send_bytes(pickle.dumps(Open(Submission(command, 3000, []))))
    if settings == "stay" or serial > 2:
        try:
            while True:
                connection.recv_bytes()
        except EOFError:
            pass


class Host:
    """A `FrontHost` on a thread of its own."""

    def __init__(self, settings: str, num_fronts: int) -> None:
        self.backend = build_backend()
        listener = socket.create_server(("127.0.0.1", 0))
        self.host = FrontHost(self.backend, listener, num_fronts, target=open_and_end, settings=settings, max_holds=4)

    def __enter__(self) -> "Host":
        # signals are the main thread's: `run` without them
        self.host._loop = asyncio.new_event_loop()

        async def serve() -> None:
            self.host._stopping = asyncio.Event()
            facts = asyncio.create_task(self.host._tell_facts())
            await asyncio.gather(*(self.host._keep_one(index) for index in range(self.host._num_fronts)))
            facts.cancel()

        self.thread = threading.Thread(target=self.host._loop.run_until_complete, args=(serve(),), daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_) -> None:
        self.host._loop.call_soon_threadsafe(self.host._stop, 15)
        self.thread.join(20)
        assert not self.thread.is_alive()

    def num_placed(self) -> int:
        return len(self.backend._map_streams)


def test_what_a_front_sent_before_it_ended_is_not_left_on_the_ranks() -> None:
    """Its last requests are still in the pipe when it ends, here because the engine's process reads them slowly."""
    with Host("end", 1) as running:
        receive = running.host._receive

        def receive_slowly(front, message: object) -> None:
            if isinstance(message, Open):
                time.sleep(0.1)
            receive(front, message)

        running.host._receive = receive_slowly
        # the fronts 0, 1 and 2 end at once; 3 stays
        wait_until(lambda: 3 in running.host._map_fronts and running.num_placed() >= NUM_OPENS, 60)
        time.sleep(NUM_OPENS * 0.1 + 0.5)
        assert {FrontRequestId.serial(request_id) for request_id in running.backend._map_streams} == {3}
        assert running.num_placed() == NUM_OPENS
    assert running.backend._list_load == [0, 0] and running.num_placed() == 0
    assert running.backend._balancer.list_tokens == [0, 0] and running.backend._balancer.list_requests == [0, 0]


def test_a_front_that_cannot_be_started_is_tried_again(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    list_failures = [OSError(errno.EAGAIN, "no process to give"), OSError(errno.EMFILE, "too many open files")]
    monkeypatch.setattr(FrontHost, "FIRST_PAUSE_SECONDS", 0.05)
    logging.getLogger("deepinfer_server.fronts").propagate = True
    with Host("stay", 2) as running:
        wait_until(lambda: running.host.num_up() == 2, 60)
        process_type = running.host._context.Process
        start = process_type.start

        def fail_twice(process) -> None:
            if list_failures:
                raise list_failures.pop()
            start(process)

        monkeypatch.setattr(process_type, "start", fail_twice)
        next(iter(running.host._map_fronts.values())).process.kill()
        wait_until(lambda: not list_failures and running.host.num_up() == 2, 60)
        assert caplog.text.count("a front could not be started") == 2


def test_more_fronts_than_asyncio_has_threads_are_all_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("os.cpu_count", lambda: 1)
    with Host("stay", 8) as running:
        wait_until(lambda: running.host.num_up() == 8, 90)
        ended = next(iter(running.host._map_fronts.values()))
        ended.process.kill()
        wait_until(lambda: ended.serial not in running.host._map_fronts and running.host.num_up() == 8, 60)


class Pair:
    """Both ends of a link, in this process."""

    def __init__(self, receive=lambda message: None) -> None:
        import multiprocessing

        self.lost = threading.Event()
        self.here, self.there = multiprocessing.Pipe()
        self.link = Link(self.here, receive=receive, lost=self.lost.set, name="test")
        self.link.start()


def test_a_message_that_cannot_be_sent_ends_the_link() -> None:
    pair = Pair()
    pair.link.post(Up())
    pair.link.post(Ask(1, "no pickle takes this", (lambda: None,)))
    assert pickle.loads(pair.there.recv_bytes()) == Up()
    assert pair.lost.wait(5)


def test_a_message_that_cannot_be_taken_ends_the_link() -> None:
    def refuse(message: object) -> None:
        raise ValueError("no such message")

    pair = Pair(refuse)
    pair.there.send_bytes(pickle.dumps(Up()))
    assert pair.lost.wait(5) and pair.link.wait_read(5)


async def _app(scope, receive, send) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]})
    await send({"type": "http.response.body", "body": b"ok"})


@pytest.mark.parametrize("held_elsewhere", [ABSENT, 0], ids=["least", "ahead"])
def test_an_error_of_accept_does_not_end_the_accepting(held_elsewhere: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Linux reports errors of the network from `accept`; a front that is ahead has left the listener alone at that moment."""
    monkeypatch.setattr(SharedServer, "REFUSED_SECONDS", 0.1)
    listener = socket.create_server(("127.0.0.1", 0))
    list_errors = [OSError(errno.EPROTO, "protocol error"), OSError(errno.EMFILE, "too many open files")]

    class Listener:
        """The listener, whose first accepts fail."""

        def __getattr__(self, name: str):
            return getattr(listener, name)

        def accept(self):
            if list_errors:
                raise list_errors.pop()
            return listener.accept()

    server = SharedServer(uvicorn.Config(_app, log_level="error", lifespan="off"), [0, held_elsewhere], 0)
    server.install_signal_handlers = lambda: None
    thread = threading.Thread(target=server.run, args=([Listener()],), daemon=True)
    thread.start()
    # held open: from the second on, this front is ahead of one that holds none
    list_connections = []
    for _ in range(4):
        connection = socket.create_connection(listener.getsockname(), timeout=5)
        connection.sendall(b"GET / HTTP/1.1\r\nhost: x\r\n\r\n")
        assert connection.recv(200).startswith(b"HTTP/1.1 200")
        list_connections.append(connection)
    assert not list_errors
    for connection in list_connections:
        connection.close()
    server.should_exit = True
    thread.join(10)
    assert not thread.is_alive()
