"""Several front processes (`--front-processes`) serve as the one process does, and one that ends takes nothing with it.

The whole service runs here as `python -m deepinfer_server` starts it, over stand-in ranks (`standin_service`).
"""

import array
import collections
import http.client
import json
import os
import pickle
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import httpx
import pytest
from deepinfer_server.deepinfer_backend import DeepInferBackend
from deepinfer_server.deepinfer_backend import Placement
from deepinfer_server.deepinfer_backend import RequestSink
from deepinfer_server.deepinfer_backend import Submission
from deepinfer_server.engine_rank import AddCommand
from deepinfer_server.engine_rank import FrontEvents
from deepinfer_server.engine_rank import FrontRequestId
from deepinfer_server.engine_rank import Outgoing
from deepinfer_server.engine_rank import RankConfig
from deepinfer_server.engine_rank import TokenEvent
from deepinfer_server.prefill_balance import PrefillBalancer
from deepinfer_server.prefill_balance import PrefixIndex
from deepinfer_server.prefill_balance import PrefixKeys
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import SERVER_ROOT
from test_prepare_processes import MAP_BODIES
from test_prepare_processes import body_of
from test_prepare_processes import wait_until
from test_prepare_processes import without_ids

NUM_FRONTS = 3
START_SECONDS = 90
HOLD_KEY = "decide-key"


class Running:
    """A service with its stand-in ranks."""

    def __init__(self, num_fronts: int, *arguments: str) -> None:
        # a short path: a Unix socket's name has at most 104 characters
        self.directory = Path(tempfile.mkdtemp(prefix="fronts-", dir="/tmp"))
        (self.directory / "config.json").write_text('{"eos_token_id": 1}')
        (self.directory / "hold-key").write_text(HOLD_KEY)
        self.num_fronts = num_fronts
        with socket.create_server(("127.0.0.1", 0)) as probe:
            self.port = probe.getsockname()[1]
        self.log = open(self.directory / "service.log", "w")
        self.process = subprocess.Popen(
            [
                sys.executable, str(SERVER_ROOT / "tests" / "standin_service.py"),
                "--port", str(self.port), "--access-log", str(self.directory / "access.jsonl"), "--served-model-name", MODEL,
                "--backend", "deepinfer", "--deepinfer-root", "/nonexistent", "--model-path", str(self.directory),
                "--pd", "--dp-size", "2", "--prompt-dp-size", "2", "--prefill-balance", "tokens", "--skip-warmup",
                "--hold-decision-key-file", str(self.directory / "hold-key"), "--hold-seconds", "3",
                "--front-processes", str(num_fronts), *arguments,
            ],
            env={**os.environ, "STANDIN_DIR": str(self.directory), "PYTHONPATH": os.pathsep.join([str(SERVER_ROOT), *sys.path])},
            stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        self.url = f"http://127.0.0.1:{self.port}"
        wait_until(lambda: self.health() == 200 and self.text().count("is up after") >= num_fronts, START_SECONDS)

    def health(self) -> int | None:
        assert self.process.poll() is None, self.text()[-3000:]
        try:
            return httpx.get(f"{self.url}/health", timeout=10).status_code
        except httpx.TransportError:
            return None

    def text(self) -> str:
        return (self.directory / "service.log").read_text()

    def post(self, protocol: str, body: bytes, **map_headers: str) -> httpx.Response:
        headers = {name.replace("_", "-"): value for name, value in map_headers.items()}
        return httpx.post(f"{self.url}{MAP_PATHS[protocol]}", content=body, headers=headers, timeout=60)

    def ranks(self, role: str) -> list[dict]:
        return [json.loads(line) for path in sorted(self.directory.glob(f"{role}?.jsonl")) for line in path.read_text().splitlines()]

    def fronts(self) -> list[int]:
        """The fronts' process ids."""
        listed = subprocess.run(["ps", "-eo", "pid,ppid,command"], capture_output=True, text=True, check=True).stdout
        list_children = [line.split(None, 2) for line in listed.splitlines()[1:]]
        set_ended = {int(line.split("process ")[1].split(")")[0]) for line in self.text().splitlines() if "ended with exit code" in line}
        set_up = {int(line.split("process ")[1].split(")")[0]) for line in self.text().splitlines() if "is up after" in line}
        return [int(pid) for pid, parent, _ in list_children if int(parent) == self.process.pid and int(pid) in set_up - set_ended]

    def close(self) -> None:
        try:
            # its ranks and fronts are in its session, and nothing else is
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.process.wait()
        self.log.close()
        shutil.rmtree(self.directory)


@pytest.fixture(scope="module")
def one():
    running = Running(0)
    yield running
    running.close()


@pytest.fixture(scope="module")
def several():
    running = Running(NUM_FRONTS, "--prepare-processes", "3", "--prepare-threads", "2")
    yield running
    running.close()


@pytest.fixture
def fresh():
    """A service a test may break."""
    running = Running(NUM_FRONTS)
    yield running
    running.close()


def chat(text: str, max_tokens: int = 24, stream: bool = True, **map_fields) -> bytes:
    return json.dumps(
        {"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "stream": stream, **map_fields}
    ).encode()


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "body"])
@pytest.mark.parametrize("name", list(MAP_BODIES))
def test_answers_are_those_of_the_one_process(one: Running, several: Running, name: str, stream: bool) -> None:
    protocol, body = body_of(name, stream)
    expected, answer = (running.post(protocol, body, x_request_id="req-1") for running in (one, several))
    assert answer.status_code == expected.status_code == 200, expected.text
    assert without_ids(answer.text) == without_ids(expected.text)
    assert answer.headers["x-request-id"] == "req-1"


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "body"])
def test_log_probabilities_are_those_of_the_one_process(one: Running, several: Running, stream: bool) -> None:
    body = chat("log probabilities", max_tokens=9, stream=stream, logprobs=True, top_logprobs=1)
    expected, answer = (running.post("chat_completions", body) for running in (one, several))
    assert expected.status_code == 200 and '"logprob"' in expected.text, expected.text
    assert without_ids(answer.text) == without_ids(expected.text)


@pytest.mark.parametrize("path", ["/v1/models", "/v1/chat/completions", "/nowhere"])
def test_other_routes_are_those_of_the_one_process(one: Running, several: Running, path: str) -> None:
    expected, answer = (httpx.get(running.url + path) for running in (one, several))
    assert (answer.status_code, answer.text) == (expected.status_code, expected.text)


def test_info_names_the_fronts(one: Running, several: Running) -> None:
    assert httpx.get(f"{one.url}/info").json()["front_processes"] == 0
    assert httpx.get(f"{several.url}/info").json()["front_processes"] == NUM_FRONTS


def test_many_requests_at_once_each_get_their_own_answer(one: Running, several: Running) -> None:
    list_bodies = [chat(f"question {index} " + "word " * (index * 40 % 3000), max_tokens=24) for index in range(120)]
    with ThreadPoolExecutor(8) as executor:
        list_expected = list(executor.map(lambda body: without_ids(one.post("chat_completions", body).text), list_bodies))
    assert len(set(list_expected)) == len(list_bodies)
    with ThreadPoolExecutor(40) as executor:
        list_answers = list(executor.map(lambda body: without_ids(several.post("chat_completions", body).text), list_bodies))
    assert list_answers == list_expected
    count = collections.Counter(line["add"].split("_")[0] for line in several.ranks("prompt") if "add" in line)
    assert len(count) == NUM_FRONTS, count


def test_every_request_has_one_line_in_each_log(several: Running) -> None:
    list_ids = [f"req-log-{index}" for index in range(60)]
    with ThreadPoolExecutor(20) as executor:
        list(executor.map(lambda one_id: several.post("chat_completions", chat(one_id), x_request_id=one_id), list_ids))
    for name in ("access.jsonl", "access.engine.jsonl"):
        list_lines = [json.loads(line) for line in (several.directory / name).read_text().splitlines()]
        count = collections.Counter(line.get("request_id") for line in list_lines)
        assert all(count[one_id] == 1 for one_id in list_ids)
    list_engine = [line for line in list_lines if line.get("request_id") in set(list_ids)]
    assert all(line["prompt_rank"] in (0, 1) and line["dp_rank"] in (0, 1) and line["events"] == 24 for line in list_engine)
    assert all(line["prefill_estimate"] == line["prompt_tokens"] and line["cached_tokens"] == line["prompt_tokens"] // 2 for line in list_engine)


def test_a_large_body_is_read_whole(one: Running, several: Running) -> None:
    text = "".join(random.Random(5).choices("abcdefgh ", k=3_000_000))
    body = chat("count", stream=False, user=text)
    expected, answer = (running.post("chat_completions", body) for running in (one, several))
    assert answer.status_code == expected.status_code == 200, answer.text[:300]
    assert without_ids(answer.text) == without_ids(expected.text)
    line = [json.loads(line) for line in (several.directory / "access.jsonl").read_text().splitlines()][-1]
    assert line["request_bytes"] == len(body)


def wait_for(running: Running, role: str, key: str, ending: str) -> dict:
    """The line a rank wrote for the request whose id ends so."""
    found: list[dict] = []

    def is_there() -> bool:
        found[:] = [line for line in running.ranks(role) if line.get(key, "").endswith(ending)]
        return bool(found)

    wait_until(is_there, 20)
    return found[0]


@pytest.mark.parametrize("word", ["slow-answer", "never-answer"])
def test_a_client_that_leaves_ends_its_request_on_the_ranks(several: Running, word: str) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", several.port, timeout=30)
    connection.request("POST", MAP_PATHS["chat_completions"], chat(word, max_tokens=5000), {"x-request-id": f"req-leaves-{word}"})
    connection.getresponse().read1(100)
    if word == "slow-answer":
        # the headers leave during the prefill; the client is to leave during the answer
        wait_for(several, "completion", "admit", f"req-leaves-{word}")
    connection.sock.close()
    connection.close()
    wait_for(several, "prompt", "abort", f"req-leaves-{word}")
    assert wait_for(several, "completion", "abort", f"req-leaves-{word}")["was_live"] is (word == "slow-answer")


@pytest.mark.parametrize("name", ["one", "several"])
def test_one_id_sent_twice_is_two_requests(name: str, request: pytest.FixtureRequest) -> None:
    """A client may try again before its first try has ended: each gets its own answer, and both end on the ranks."""
    running = request.getfixturevalue(name)
    list_texts = [f"slow-answer number {index}" for index in range(8)]
    list_expected = [without_ids(running.post("chat_completions", chat(text, max_tokens=12)).text) for text in list_texts]
    with ThreadPoolExecutor(8) as executor:
        list_answers = list(
            executor.map(lambda text: running.post("chat_completions", chat(text, max_tokens=12), x_request_id="req-twice"), list_texts)
        )
    assert [without_ids(answer.text) for answer in list_answers] == list_expected
    assert {answer.headers["x-request-id"] for answer in list_answers} == {"req-twice"}
    before = {line["abort"] for line in running.ranks("completion") if "abort" in line}
    list_connections = []
    for text in list_texts:
        connection = http.client.HTTPConnection("127.0.0.1", running.port, timeout=30)
        connection.request("POST", MAP_PATHS["chat_completions"], chat(text, max_tokens=5000), {"x-request-id": "req-twice"})
        connection.getresponse().read1(100)
        list_connections.append(connection)
    for connection in list_connections:
        connection.sock.close()
        connection.close()
    wait_until(lambda: len({line["abort"] for line in running.ranks("completion") if "abort" in line} - before) == 8, 20)


def test_an_id_that_was_aborted_can_be_sent_again(several: Running) -> None:
    """The stand-in rank drops whatever comes under an id it was told to abort, as an engine may."""
    for _ in range(2 * NUM_FRONTS):
        connection = http.client.HTTPConnection("127.0.0.1", several.port, timeout=30)
        connection.request("POST", MAP_PATHS["chat_completions"], chat("never-answer", max_tokens=5000), {"x-request-id": "req-again"})
        connection.getresponse().read1(100)
        connection.sock.close()
        connection.close()
        wait_for(several, "completion", "abort", "req-again")
        assert several.post("chat_completions", chat("again"), x_request_id="req-again").text.endswith("data: [DONE]\n\n")


def decide(running: Running, hold_id: str, decision: str) -> httpx.Response:
    return httpx.post(f"{running.url}/v1/holds/{hold_id}", json={"decision": decision}, headers={"authorization": f"Bearer {HOLD_KEY}"}, timeout=30)


def test_a_decision_reaches_a_held_request_on_any_front(several: Running) -> None:
    list_ids = [f"hold-{index:016d}" for index in range(24)]
    with ThreadPoolExecutor(24) as executor:
        list_answers = [
            executor.submit(several.post, "chat_completions", chat(hold_id, stream=False), x_hold_id=hold_id, x_request_id=hold_id) for hold_id in list_ids
        ]
        time.sleep(1.0)
        assert not [line for line in several.ranks("prompt") if line.get("add", "").endswith(tuple(list_ids))]
        for index, hold_id in enumerate(list_ids):
            decision = "cancel" if index % 3 == 0 else "go"
            answer = decide(several, hold_id, decision)
            assert (answer.status_code, answer.json()) == (200, {"status": "applied"})
        list_status = [answer.result().status_code for answer in list_answers]
    assert list_status == [409 if index % 3 == 0 else 200 for index in range(24)]


def test_holds_that_are_early_late_doubled_or_left(several: Running) -> None:
    early = "hold-early-0000001"
    assert decide(several, early, "go").json() == {"status": "recorded"}
    assert decide(several, early, "go").status_code == 200
    assert decide(several, early, "cancel").status_code == 409
    assert several.post("chat_completions", chat("early", stream=False), x_hold_id=early).status_code == 200
    assert several.post("chat_completions", chat("late", stream=False), x_hold_id="hold-late-00000001").status_code == 504
    left = "hold-left-00000001"
    with pytest.raises(httpx.ReadTimeout):
        httpx.post(f"{several.url}{MAP_PATHS['chat_completions']}", content=chat("left"), headers={"x-hold-id": left}, timeout=0.5)
    time.sleep(0.5)
    # nobody waits on it any more
    assert decide(several, left, "go").json() == {"status": "recorded"}


def test_flush_cache_is_answered_by_every_front(several: Running) -> None:
    with ThreadPoolExecutor(12) as executor:
        list_answers = list(executor.map(lambda _: httpx.post(f"{several.url}/flush_cache", timeout=30).json(), range(24)))
    assert list_answers == [{"status": "ok", "removed": 7}] * 24


def front_of(running: Running, connection: http.client.HTTPConnection, request_id: str) -> str:
    """The front that answers on a connection, which stays open."""
    connection.request("POST", MAP_PATHS["chat_completions"], chat("who", max_tokens=1), {"x-request-id": request_id})
    assert connection.getresponse().read().endswith(b"data: [DONE]\n\n")
    return wait_for(running, "prompt", "add", f"_{request_id}")["add"].split("_")[0]


def test_connections_that_stay_open_are_shared_evenly(fresh: Running) -> None:
    list_connections = [http.client.HTTPConnection("127.0.0.1", fresh.port, timeout=30) for _ in range(30)]
    count = collections.Counter(front_of(fresh, connection, f"req-even-{index}") for index, connection in enumerate(list_connections))
    assert len(count) == NUM_FRONTS and max(count.values()) - min(count.values()) <= 4, count
    for connection in list_connections:
        connection.close()


def test_a_front_that_hangs_holds_no_connection_up(fresh: Running) -> None:
    hung = fresh.fronts()[0]
    os.kill(hung, signal.SIGSTOP)
    try:
        start_time = time.monotonic()
        for index in range(20):
            assert httpx.get(f"{fresh.url}/health", timeout=5).status_code == 200
        assert time.monotonic() - start_time < 5
    finally:
        os.kill(hung, signal.SIGCONT)


def test_a_front_that_ends_takes_only_its_own_requests(fresh: Running) -> None:
    list_results: list[tuple[str, str]] = []

    def ask(index: int) -> None:
        text = ""
        try:
            with httpx.stream(
                "POST", fresh.url + MAP_PATHS["chat_completions"], content=chat(f"slow-answer {index}", max_tokens=100),
                headers={"x-request-id": f"req-{index}"}, timeout=60,
            ) as response:
                for piece in response.iter_text():
                    text += piece
        except httpx.TransportError:
            pass
        list_results.append((f"req-{index}", text))

    list_threads = [threading.Thread(target=ask, args=(index,)) for index in range(24)]
    for thread in list_threads:
        thread.start()
    wait_until(lambda: sum("admit" in line for line in fresh.ranks("completion")) == 24)
    # the front whose requests are to end, by the ids the ranks know them by
    list_fronts = fresh.fronts()
    assert len(list_fronts) == NUM_FRONTS
    ended = list_fronts[0]
    serial = next(int(line.split("front ")[1].split(" ")[0]) for line in fresh.text().splitlines() if f"(process {ended}) is up after" in line)
    set_lost = {line["add"].split("_", 2)[2] for line in fresh.ranks("prompt") if line.get("add", "").startswith(f"f{serial}_")}
    os.kill(ended, signal.SIGKILL)
    for thread in list_threads:
        thread.join()
    assert set_lost and {request_id for request_id, text in list_results if "[DONE]" not in text} == set_lost
    set_aborted = {line["abort"].split("_", 2)[2] for line in fresh.ranks("completion") if "abort" in line}
    assert set_aborted == set_lost
    wait_until(lambda: len(fresh.fronts()) == NUM_FRONTS, START_SECONDS)
    assert fresh.post("chat_completions", chat("after")).text.endswith("data: [DONE]\n\n")
    assert f"front {serial} (process {ended}) ended with exit code -9" in fresh.text()


def test_a_failed_rank_ends_the_requests_of_every_front(fresh: Running) -> None:
    with ThreadPoolExecutor(12) as executor:
        list_answers = [executor.submit(fresh.post, "chat_completions", chat(f"slow-answer {index}", max_tokens=5000, stream=index % 2 == 0)) for index in range(12)]
        wait_until(lambda: sum("admit" in line for line in fresh.ranks("completion")) == 12)
        breaking = fresh.post("chat_completions", chat("end-the-rank", stream=False))
        list_answers = [answer.result() for answer in list_answers]
    assert breaking.status_code == 500
    for answer in list_answers:
        assert '"error"' in answer.text and ("[DONE]" in answer.text or not answer.text.startswith("data"))
    wait_until(lambda: httpx.get(f"{fresh.url}/health").status_code == 500, 5)
    assert "told to end" in httpx.get(f"{fresh.url}/health").json()["detail"]
    # as the one process answers once its engine is not ready any more
    assert fresh.post("chat_completions", chat("later", stream=False)).status_code == 503


def test_a_stop_lets_the_answers_end(fresh: Running) -> None:
    with ThreadPoolExecutor(9) as executor:
        list_answers = [executor.submit(fresh.post, "chat_completions", chat(f"slow-answer {index}", max_tokens=40)) for index in range(9)]
        wait_until(lambda: sum("admit" in line for line in fresh.ranks("completion")) == 9)
        fresh.process.send_signal(signal.SIGTERM)
        assert all(answer.result().text.endswith("data: [DONE]\n\n") for answer in list_answers)
    assert fresh.process.wait(20) == -signal.SIGTERM
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", fresh.port), timeout=2)
    assert "ended with exit code" not in fresh.text()


def test_the_fronts_end_with_the_engines_process(fresh: Running) -> None:
    list_fronts = fresh.fronts()
    fresh.process.kill()

    def is_gone(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    wait_until(lambda: all(is_gone(pid) for pid in list_fronts), 10)
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", fresh.port), timeout=2)


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
def test_a_stopping_service_refuses_connections_and_a_second_interrupt_ends_the_answers(fresh: Running, number: int) -> None:
    with ThreadPoolExecutor(3) as executor:
        list_answers = [executor.submit(fresh.post, "chat_completions", chat(f"slow-answer {index}", max_tokens=5000)) for index in range(3)]
        wait_until(lambda: sum("admit" in line for line in fresh.ranks("completion")) == 3)
        fresh.process.send_signal(number)

        def is_refused() -> bool:
            try:
                socket.create_connection(("127.0.0.1", fresh.port), timeout=2).close()
            except ConnectionRefusedError:
                return True
            return False

        wait_until(is_refused, 5)
        assert fresh.process.poll() is None and not any(answer.done() for answer in list_answers)
        fresh.process.send_signal(signal.SIGINT)
        assert fresh.process.wait(15) == -signal.SIGINT
        for answer in list_answers:
            with pytest.raises(httpx.TransportError):
                answer.result()


def test_a_taken_port_is_refused_before_the_engine_starts(several: Running, tmp_path: Path) -> None:
    directory = tmp_path
    (directory / "config.json").write_text('{"eos_token_id": 1}')
    done = subprocess.run(
        [
            sys.executable, str(SERVER_ROOT / "tests" / "standin_service.py"), "--port", str(several.port), "--access-log", str(directory / "a.jsonl"),
            "--backend", "deepinfer", "--deepinfer-root", "/nonexistent", "--model-path", str(directory), "--front-processes", "2",
        ],
        env={**os.environ, "STANDIN_DIR": str(directory), "PYTHONPATH": os.pathsep.join([str(SERVER_ROOT), *sys.path])},
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert done.returncode != 0 and "ddress already in use" in done.stderr
    assert not list(directory.glob("prompt*"))


class ListSink(RequestSink):
    def __init__(self) -> None:
        self.list_events: list[object] = []

    def put(self, event: object) -> None:
        self.list_events.append(event)


def test_the_balance_is_even_after_any_order_of_calls() -> None:
    """Places, corrections, releases and closes from several threads leave no rank charged."""
    backend = DeepInferBackend(
        RankConfig("/nonexistent", "/nonexistent", dp_size=3, max_model_len=4096, max_num_seqs=8, max_num_batched_tokens=512, gpu_memory_utilization=0.5),
        eos_token_id=1, list_thinking_end_ids=[2], is_pd=True, prompt_dp_size=2, prefill_balance="tokens",
    )

    class Inbox:
        def put(self, command: object) -> None:
            pass

    backend._list_inboxes = [Inbox() for _ in backend._list_inboxes]

    def run(seed: int) -> None:
        rng = random.Random(seed)
        list_live: list[str] = []
        for index in range(400):
            request_id = f"f{seed}_r{index}"
            num_tokens = rng.randrange(1, 9000)
            ids = array.array("i", [rng.randrange(5)] * num_tokens)
            sink = ListSink()
            command = AddCommand(request_id=request_id, list_token_ids=ids, map_sampling={}, use_prefix_cache=rng.random() < 0.9)
            backend.place(Submission(command, num_tokens, PrefixKeys.after([], ids, backend.prefix_block_tokens())), sink, sink.put)
            assert isinstance(sink.list_events[0], Placement)
            list_live.append(request_id)
            for _ in range(rng.randrange(4)):
                chosen = rng.choice(list_live)
                rng.choice(
                    [
                        lambda: backend._prefill_known(chosen, rng.randrange(1000)),
                        lambda: backend._prefill_ended(chosen),
                        lambda: backend._close(chosen, rng.random() < 0.5),
                    ]
                )()
        for request_id in list_live:
            backend._close(request_id, True)

    list_threads = [threading.Thread(target=run, args=(seed,)) for seed in range(6)]
    for thread in list_threads:
        thread.start()
    for thread in list_threads:
        thread.join()
    assert backend._list_load == [0, 0, 0] and not backend._map_streams
    assert backend._balancer.list_tokens == [0, 0] and backend._balancer.list_requests == [0, 0]


def test_a_rank_sorts_its_events_by_front() -> None:
    list_sent: list[object] = []

    class Outbox:
        put = staticmethod(list_sent.append)

    def event(request_id: str, token_id: int) -> TokenEvent:
        return TokenEvent(request_id=request_id, token_id=token_id, is_finished=False, finish_reason="", prompt_len=1)

    list_events = [event("f1_req-a", 1), event("warmup-9", 2), event("f12_f1_x", 3), event("f1_req-b", 4), event("f1_req-a", 5)]
    Outgoing(Outbox, is_fronted=True).put(list_events)
    own, fronted = list_sent
    assert own == [list_events[1]]
    assert isinstance(fronted, FrontEvents) and set(fronted.map_payloads) == {1, 12}
    assert pickle.loads(fronted.map_payloads[1]) == [list_events[0], list_events[3], list_events[4]]
    list_sent.clear()
    Outgoing(Outbox, is_fronted=False).put(list_events)
    assert list_sent == [list_events] and list_sent[0] is not list_events


@pytest.mark.parametrize("request_id", ["req-1", "f2_x", "", "f", "_", "ƒ1_x", "a b"])
def test_a_front_is_read_from_its_requests_ids(request_id: str) -> None:
    assert FrontRequestId.serial(FrontRequestId.of(17, 3, request_id)) == 17


@pytest.mark.parametrize("engine_request_id", ["warmup-0a", "f_x", "fx_1", "f1", "1_x", "", "g1_x"])
def test_other_ids_name_no_front(engine_request_id: str) -> None:
    assert FrontRequestId.serial(engine_request_id) is None


def test_keys_are_the_same_from_a_list_and_an_array_and_in_two_steps() -> None:
    index = PrefixIndex()
    ids = [random.Random(3).randrange(129_000) for _ in range(5000)]
    list_keys = index.keys(ids)
    assert len(list_keys) == 4 and PrefixKeys.after([], array.array("i", ids), 1024) == list_keys
    assert PrefixKeys.after(list_keys[:2], ids[2048:], 1024) == list_keys


def test_a_plan_from_keys_is_the_plan_from_tokens() -> None:
    ids = [random.Random(4).randrange(129_000) for _ in range(9000)]
    list_balancers = [PrefillBalancer(num_ranks=2, index=PrefixIndex()) for _ in range(2)]
    for length in (3000, 9000, 9000, 500):
        by_tokens = list_balancers[0].plan(ids[:length], prompt_tokens=length)
        by_keys = list_balancers[1].plan_keys(PrefixKeys.after([], ids[:length], 1024), length)
        assert by_keys == by_tokens
        for balancer, plan in zip(list_balancers, (by_tokens, by_keys), strict=True):
            balancer.remember(plan, balancer.assign(plan))
