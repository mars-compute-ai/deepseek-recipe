"""Requests prepared in processes of their own (`--prepare-processes`) are answered as those the service prepares itself.

The serving process holds one interpreter lock for its event loop, which sends every token of every answer, and for the
threads that prepare requests (23 December 2026, 8xB300: a preparation of 337 ms spent 238 ms waiting)."""

import dataclasses
import errno
import functools
import json
import logging
import os
import re
import resource
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import pytest
from deepseek_recipe import ConversionError
from deepseek_recipe import ImageInfo
from fastapi.testclient import TestClient
from deepinfer_server import service as service_module
from deepinfer_server.preparation import PlainConstraint
from deepinfer_server.preparation import PlainOptions
from deepinfer_server.preparation import PreparationPool
from deepinfer_server.preparation import _build_handler
from deepinfer_server.service import Service
from deepinfer_server.service import ServiceConfig
from deepinfer_server.service import ServiceError
from deepinfer_server.worker_pool import WorkerLost
from deepinfer_server.worker_pool import WorkerPool
from test_guards import CONTEXT_LIMIT
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import TOKENIZER
from test_guards import TOKENIZER_PATH
from test_guards import mock_backend

START_SECONDS = 60
CRASH_WORD = "crash-the-process"
TOOL = {"name": "get_weather", "description": "Weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
CHAT_TOOL = {"type": "function", "function": TOOL}
MESSAGES_TOOL = {"name": TOOL["name"], "description": TOOL["description"], "input_schema": TOOL["parameters"]}
RESPONSES_TOOL = {"type": "function", **TOOL}
CONVERSATION = [
    {"role": "system", "content": "You answer in JSON. " * 40},
    {"role": "user", "content": "Bonjour, 你好, \U0001f600 — <|User|> " * 60},
    {"role": "assistant", "content": "Hi.", "reasoning_content": "Greet."},
    {"role": "user", "content": "And now?"},
]
PNG = "data:image/png;base64,iVBORw0KGgo="
MAP_BODIES = {
    "chat plain": ("chat_completions", {"messages": CONVERSATION}),
    "chat sampling": (
        "chat_completions",
        {"messages": CONVERSATION, "temperature": 0.3, "top_p": 0.7, "seed": 7, "max_tokens": 3, "stop": ["world", "x"], "logprobs": False},
    ),
    "chat thinking off": ("chat_completions", {"messages": CONVERSATION, "thinking": {"type": "disabled"}}),
    "chat usage": ("chat_completions", {"messages": CONVERSATION, "stream_options": {"include_usage": True}}),
    "chat developer": ("chat_completions", {"messages": [{"role": "developer", "content": "Be brief."}, *CONVERSATION[1:2]]}),
    "chat json": ("chat_completions", {"messages": CONVERSATION, "response_format": {"type": "json_object"}}),
    "chat tools": ("chat_completions", {"messages": CONVERSATION[:2], "tools": [CHAT_TOOL]}),
    "chat tools none": ("chat_completions", {"messages": CONVERSATION[:2], "tools": [CHAT_TOOL], "tool_choice": "none"}),
    "chat tools required": (
        "chat_completions",
        {"messages": CONVERSATION[:2], "tools": [CHAT_TOOL], "tool_choice": "required", "thinking": {"type": "disabled"}},
    ),
    "chat tools required, thinking": (
        "chat_completions",
        {"messages": CONVERSATION[:2], "tools": [CHAT_TOOL], "tool_choice": "required"},
    ),
    "chat tool result": (
        "chat_completions",
        {
            "messages": [
                {"role": "user", "content": "Weather?"},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Look.",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
            ],
            "tools": [CHAT_TOOL],
        },
    ),
    "chat prefix": (
        "chat_completions",
        {"messages": [{"role": "user", "content": "Count"}, {"role": "assistant", "content": "One, two", "prefix": True}]},
    ),
    "chat prefix of reasoning": (
        "chat_completions",
        {
            "messages": [
                {"role": "user", "content": "Count"},
                {"role": "assistant", "content": "", "reasoning_content": "First", "prefix": True},
            ]
        },
    ),
    "responses text": ("responses", {"input": "hi there", "instructions": "Be brief. " * 30}),
    "responses instructions only": ("responses", {"instructions": "Say hi."}),
    "responses items": (
        "responses",
        {
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
                {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "sunny"},
            ],
            "tools": [
                RESPONSES_TOOL,
                {"type": "namespace", "name": "maps", "description": "Maps", "tools": [{**RESPONSES_TOOL, "name": "route"}]},
                {"type": "custom", "name": "apply_patch"},
            ],
            "reasoning": {"effort": "high"},
            "user": "u1",
        },
    ),
    "responses tool search": (
        "responses",
        {
            "input": [
                {"role": "user", "content": "Weather?"},
                {"type": "tool_search_call", "call_id": "c1", "execution": "client", "arguments": {"query": "weather"}},
                {
                    "type": "tool_search_output",
                    "call_id": "c1",
                    "execution": "client",
                    "tools": [{"type": "namespace", "name": "found", "description": "Found", "tools": [RESPONSES_TOOL]}],
                },
            ],
            "tools": [{"type": "tool_search", "execution": "client", "description": "Search", "parameters": {"type": "object"}}],
        },
    ),
    "messages plain": (
        "messages",
        {"max_tokens": 64, "system": "You are brief. " * 30, "messages": [{"role": "user", "content": "hi"}], "stop_sequences": ["world"]},
    ),
    "messages thinking": (
        "messages",
        {"max_tokens": 2048, "thinking": {"type": "enabled", "budget_tokens": 1024}, "messages": [{"role": "user", "content": "hi"}]},
    ),
    "messages tools any": (
        "messages",
        {
            "max_tokens": 64,
            "thinking": {"type": "disabled"},
            "tools": [MESSAGES_TOOL],
            "tool_choice": {"type": "any"},
            "messages": [{"role": "user", "content": "Weather?"}],
        },
    ),
    "messages reminder": (
        "messages",
        {"max_tokens": 64, "messages": [{"role": "latest_reminder", "content": "2026-12-23,Wednesday,Singapore,Web,English"}, {"role": "user", "content": "hi"}]},
    ),
}
MAP_REFUSED_BODIES = {
    "not json": ("chat_completions", b"{"),
    "wrong type": ("chat_completions", b'{"model": "%s", "messages": 3}' % MODEL.encode()),
    "duplicate key": ("chat_completions", b'{"model": "a", "model": "b", "messages": []}'),
    "unknown model": ("chat_completions", b'{"model": "no-such-model", "messages": [{"role": "user", "content": "hi"}]}'),
    "out of range": ("chat_completions", b'{"model": "%s", "temperature": 9, "messages": [{"role": "user", "content": "hi"}]}' % MODEL.encode()),
    "ignore_eos": ("chat_completions", b'{"model": "%s", "ignore_eos": 1, "messages": [{"role": "user", "content": "hi"}]}' % MODEL.encode()),
    "video": (
        "chat_completions",
        b'{"model": "%s", "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}]}' % MODEL.encode(),
    ),
    "responses": ("responses", b'{"model": "%s"}' % MODEL.encode()),
    "messages": ("messages", b'{"model": "%s", "max_tokens": 8, "temperature": 1.5, "messages": [{"role": "user", "content": "hi"}]}' % MODEL.encode()),
}


def build_service() -> Service:
    return Service(
        config=ServiceConfig(
            served_model_name=MODEL,
            list_model_aliases=[],
            api_key="engine-key",
            context_limit=CONTEXT_LIMIT,
            heartbeat_seconds=15.0,
            deployment="test",
            map_info={},
            hold_decision_key="decision-key",
        ),
        backend=mock_backend(),
        tokenizer=TOKENIZER,
    )


def wait_until(condition, seconds: float = START_SECONDS) -> None:
    end_time = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end_time, "timed out"
        time.sleep(0.02)


def build_pool(service: Service, num_processes: int = 1, **map_options) -> PreparationPool:
    pool = PreparationPool(service.preparation_config(), TOKENIZER_PATH, num_processes=num_processes, num_threads=2, **map_options)
    wait_until(lambda: pool.report()["running"] == num_processes)
    return pool


@pytest.fixture(scope="module")
def pool():
    pool = build_pool(build_service(), num_processes=2)
    yield pool
    pool.close()


def body_of(name: str, stream: bool) -> tuple[str, bytes]:
    protocol, map_fields = MAP_BODIES[name]
    map_body = {"model": MODEL, "stream": stream, **map_fields}
    if not stream:
        map_body.pop("stream_options", None)
    return protocol, json.dumps(map_body).encode()


def post(service: Service, protocol: str, body: bytes):
    return TestClient(service.build_app(), raise_server_exceptions=False).post(
        MAP_PATHS[protocol], content=body, headers={"authorization": "Bearer engine-key", "x-request-id": "req-1"}
    )


def without_ids(text: str) -> str:
    """An answer without what differs between two answers to one request: ids and times."""
    text = re.sub(r"[0-9a-f]{32}", "ID", text)
    text = re.sub(r"(call_\d\d_|_ET_)\w+", r"\1ID", text)
    return re.sub(r'"(created|created_at|completed_at)":\s*\d+', r'"\1":0', text)


def plain_generation(generation) -> dict:
    map_fields = {field.name: getattr(generation, field.name) for field in dataclasses.fields(generation)}
    map_fields["inference_options"] = PlainOptions.of(generation.inference_options)
    map_fields["output_constraint"] = PlainConstraint.of(generation.output_constraint)
    # a process sends the prompt back as an array
    map_fields["list_token_ids"] = list(generation.list_token_ids)
    return map_fields


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "body"])
@pytest.mark.parametrize("name", list(MAP_BODIES))
def test_a_process_prepares_what_the_service_would(pool: PreparationPool, name: str, stream: bool) -> None:
    protocol_name, body = body_of(name, stream)
    here, there = build_service(), build_service()
    there.prepare_in(pool)
    protocol = here.protocol_named(protocol_name)
    prepared_here = here._prepare(protocol, body, "req-1")
    prepared_there = there._prepare(protocol, body, "req-1")
    assert prepared_here.wait_seconds is None and prepared_there.wait_seconds is not None
    assert prepared_there.model == prepared_here.model
    assert plain_generation(prepared_there.generation) == plain_generation(prepared_here.generation)
    assert Service._answer_settings(prepared_there.conversation_request) == Service._answer_settings(prepared_here.conversation_request)
    # the whole answer, with the settings Python cannot see: tool names, echoed request fields
    answer_here, answer_there = post(here, protocol_name, body), post(there, protocol_name, body)
    assert answer_here.status_code == answer_there.status_code == 200, answer_there.text
    assert without_ids(answer_there.text) == without_ids(answer_here.text)


def call_of(name: str, parameter: str, value: str) -> str:
    """An answer that calls one tool, as the model writes it."""
    dsml = "｜DSML｜"
    return (
        f'</think>\n\n<{dsml} calls>\n<{dsml} invoke name="{name}">\n<{dsml} parameter name="{parameter}" string="true">{value}'
        f"</{dsml} parameter>\n</{dsml} invoke>\n</{dsml} calls>"
    )


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "body"])
@pytest.mark.parametrize(
    ("name", "called", "parameter", "expected"),
    [
        ("chat tools", "get_weather", "city", '"name":"get_weather"'),
        ("messages tools any", "get_weather", "city", '"name":"get_weather"'),
        ("responses items", "maps::route", "city", '"namespace":"maps"'),
        ("responses items", "apply_patch", "input", '"custom_tool_call"'),
        ("responses tool search", "found::get_weather", "city", '"namespace":"found"'),
        ("responses tool search", "tool_search", "query", '"tool_search_call"'),
    ],
)
def test_a_tool_call_reads_the_same(pool: PreparationPool, name: str, called: str, parameter: str, expected: str, stream: bool) -> None:
    """How a call is reported depends on settings Python does not see: namespaces, custom tools, tool search."""
    protocol_name, body = body_of(name, stream)
    here, there = build_service(), build_service()
    there.prepare_in(pool)
    for service in (here, there):
        service._backend._list_thinking_end_ids = []
        service._backend._list_answer_ids = TOKENIZER.encode(call_of(called, parameter, "Paris"))
    answer_here, answer_there = post(here, protocol_name, body), post(there, protocol_name, body)
    assert expected in answer_here.text.replace('": ', '":'), answer_here.text
    assert without_ids(answer_there.text) == without_ids(answer_here.text)


@pytest.mark.parametrize("name", list(MAP_REFUSED_BODIES))
def test_a_refusal_is_the_same_from_a_process(pool: PreparationPool, name: str, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=Service.LOGGER_NAME)
    protocol_name, body = MAP_REFUSED_BODIES[name]
    here, there = build_service(), build_service()
    there.prepare_in(pool)
    answer_here, answer_there = post(here, protocol_name, body), post(there, protocol_name, body)
    assert 400 <= answer_here.status_code < 500, answer_here.text
    assert (answer_there.status_code, answer_there.text) == (answer_here.status_code, answer_here.text)
    line_here, line_there = (json.loads(record.getMessage()) for record in caplog.records if record.name == Service.LOGGER_NAME)
    assert line_there["error"] == line_here["error"]


def test_the_settings_body_is_small_unless_the_messages_matter() -> None:
    service = build_service()
    set_whole = {"chat prefix", "chat prefix of reasoning", "responses tool search"}
    for name in MAP_BODIES:
        protocol_name, body = body_of(name, stream=True)
        protocol = service.protocol_named(protocol_name)
        prepared, converted_body = service.prepare_here(protocol, body, "req-1")
        settings_body = service.settings_body(protocol, converted_body, prepared.conversation_request)
        assert (settings_body == converted_body) == (name in set_whole), name
        assert "Bonjour" not in settings_body.decode(), name


def test_no_key_goes_to_a_process() -> None:
    config = build_service().preparation_config()
    assert config.api_key is None and config.hold_decision_key is None
    assert config.system_fingerprint == build_service()._system_fingerprint


def test_count_tokens_is_prepared_in_a_process(pool: PreparationPool) -> None:
    here, there = build_service(), build_service()
    there.prepare_in(pool)
    _, body = body_of("messages plain", stream=False)
    list_counts = [
        TestClient(service.build_app())
        .post("/v1/messages/count_tokens", content=body, headers={"authorization": "Bearer engine-key"})
        .json()
        for service in (here, there)
    ]
    assert list_counts[0] == list_counts[1] and list_counts[0]["input_tokens"] > 0


def test_info_and_the_access_log_tell_of_the_processes(pool: PreparationPool, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=Service.LOGGER_NAME)
    here, there = build_service(), build_service()
    there.prepare_in(pool)
    assert TestClient(here.build_app()).get("/info").json()["prepare_processes"] is None
    assert TestClient(there.build_app()).get("/info").json()["prepare_processes"] == {"wanted": 2, "running": 2, "prepared_by_service": 0}
    for service in (here, there):
        assert post(service, *body_of("chat plain", stream=False)).status_code == 200
    line_here, line_there = (json.loads(record.getMessage()) for record in caplog.records if record.name == Service.LOGGER_NAME)
    assert "prepare_wait_seconds" not in line_here and line_there["prepare_wait_seconds"] >= 0


def test_many_requests_at_once_each_get_their_own_prompt(pool: PreparationPool) -> None:
    service = build_service()
    service.prepare_in(pool)
    protocol = service.protocol_named("chat_completions")

    def prepare(index: int) -> bool:
        text = f"number {index} " * (1 + 400 * (index % 5))
        body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}]}).encode()
        generation = service._prepare(protocol, body, f"req-{index}").generation
        expected, _ = service.prepare_here(protocol, body, f"req-{index}")
        return plain_generation(generation) == plain_generation(expected.generation)

    with ThreadPoolExecutor(16) as executor:
        assert all(executor.map(prepare, range(200)))


class StandInResolver:
    """Resolves a prompt's images to bytes of their own, without OpenCV."""

    def __init__(self, *_) -> None:
        pass

    def resolve(self, list_sources, _quota):
        class Resolved:
            images = [ImageInfo(bytes([index]) * (3_000_000 + index), 10 + index, 20) for index, _ in enumerate(list_sources)]

            def image_token_adjustment(self) -> int:
                return 100 * len(self.images)

        return Resolved()


def build_handler_with_images(config: ServiceConfig, tokenizer_path: str):
    service_module.ImageResolver = StandInResolver
    return _build_handler(config, tokenizer_path)


def test_images_come_back_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_module, "ImageResolver", StandInResolver)
    here, there = build_service(), build_service()
    pool = build_pool(there, build_handler=build_handler_with_images)
    there.prepare_in(pool)
    content = [{"type": "text", "text": "Compare"}, *[{"type": "image_url", "image_url": {"url": PNG}}] * 3]
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": content}]}).encode()
    try:
        generation_here, generation_there = (
            service._prepare(service.protocol_named("chat_completions"), body, "req-1").generation for service in (here, there)
        )
    finally:
        pool.close()
    assert len(generation_there.list_images) == 3
    for image_here, image_there in zip(generation_here.list_images, generation_there.list_images, strict=True):
        assert (image_there.data, image_there.width, image_there.height) == (image_here.data, image_here.width, image_here.height)
    assert generation_there.prompt_tokens == generation_here.prompt_tokens
    assert list(generation_there.list_token_ids) == list(generation_here.list_token_ids)


def panic(_name: str):
    # as PyO3 raises a Rust panic: not an Exception
    raise BaseException("panicked")


def build_fragile_handler(config: ServiceConfig, tokenizer_path: str):
    """The real handler, but a request with CRASH_WORD ends its process and one with "panic" raises."""
    handler = _build_handler(config, tokenizer_path)

    def handle(header, body):
        if CRASH_WORD.encode() in body:
            os.kill(os.getpid(), signal.SIGKILL)
        if b"panic-in-the-process" in body:
            handler._service.protocol_named = panic
        return handler(header, body)

    return handle


def chat_text(text: str) -> tuple[str, bytes]:
    return "chat_completions", json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}]}).encode()


def test_a_request_that_ends_its_process_is_refused_and_the_rest_go_on(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=Service.LOGGER_NAME)
    service = build_service()
    pool = build_pool(service, num_processes=3, build_handler=build_fragile_handler)
    service.prepare_in(pool)
    try:
        with ThreadPoolExecutor(8) as executor:
            list_answers = [executor.submit(post, service, *chat_text(f"question {index}")) for index in range(20)]
            crashed = post(service, *chat_text(CRASH_WORD))
        # one try on each of two processes, and never one in the service itself
        assert crashed.status_code == 500
        assert crashed.json()["error"]["message"] == PreparationPool.LOST_MESSAGE
        assert [answer.result().status_code for answer in list_answers] == [200] * 20
        list_lines = [json.loads(record.getMessage()) for record in caplog.records if record.name == Service.LOGGER_NAME]
        assert any("the process ended" in (line.get("error") or "") for line in list_lines)
        wait_until(lambda: pool.report()["running"] == 3)
        assert post(service, *chat_text("again")).status_code == 200
    finally:
        pool.close()


def test_a_request_that_ends_processes_never_reaches_the_service(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not when the last process went with it, and not when the client sends it again while none is up."""
    service = build_service()
    pool = build_pool(service, num_processes=2, build_handler=build_fragile_handler)
    service.prepare_in(pool)
    list_here = []
    prepare_here = service.prepare_here
    monkeypatch.setattr(service, "prepare_here", lambda *args: list_here.append(args[1]) or prepare_here(*args))
    try:
        for _ in range(4):
            assert post(service, *chat_text(CRASH_WORD)).status_code == 500
        assert not list_here
        # until a process is back the service prepares the others itself
        assert post(service, *chat_text("hi")).status_code == 200
        wait_until(lambda: pool.report()["running"] == 2)
        # remembered: the new processes do not get it
        assert post(service, *chat_text(CRASH_WORD)).status_code == 500
        assert pool.report()["running"] == 2
    finally:
        pool.close()


def test_an_unexpected_error_is_a_500_and_the_process_stays(pool: PreparationPool) -> None:
    service = build_service()
    fragile = build_pool(service, build_handler=build_fragile_handler)
    service.prepare_in(fragile)
    try:
        assert post(service, *chat_text("panic-in-the-process")).status_code == 500
        assert fragile.report() == {"wanted": 1, "running": 1, "prepared_by_service": 0}
    finally:
        fragile.close()


def build_no_handler(_config: ServiceConfig, _tokenizer_path: str):
    raise RuntimeError("cannot start")


def test_processes_that_do_not_start_leave_the_service_preparing() -> None:
    service = build_service()
    pool = PreparationPool(service.preparation_config(), TOKENIZER_PATH, num_processes=1, num_threads=2, build_handler=build_no_handler)
    service.prepare_in(pool)
    try:
        assert post(service, *chat_text("hi")).status_code == 200
        time.sleep(1)
        assert pool.report() == {"wanted": 1, "running": 0, "prepared_by_service": 1}
        assert post(service, *chat_text("hi")).status_code == 200
    finally:
        pool.close()


def test_errors_cross_with_their_fields(pool: PreparationPool) -> None:
    service = build_service()
    with pytest.raises(ConversionError) as conversion:
        pool.prepare("chat_completions", MAP_REFUSED_BODIES["unknown model"][1], "req-1", service._backend)
    assert conversion.value.status_code == 400 and json.loads(conversion.value.body)["error"]["message"] == str(conversion.value)
    with pytest.raises(ServiceError) as refusal:
        pool.prepare("chat_completions", MAP_REFUSED_BODIES["ignore_eos"][1], "req-1", service._backend)
    assert (refusal.value.status_code, refusal.value.param) == (400, "ignore_eos")


def build_echo(delay_seconds: float = 0.0, max_file_bytes: int | None = None):
    if max_file_bytes is not None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes))

    def handle(header, body):
        if header == "sleep":
            time.sleep(60)
        time.sleep(delay_seconds)
        return (header, os.getpid()), [body, b"", body[::-1]]

    return handle


@pytest.fixture
def echo_pool():
    list_pools = []

    def build(num_workers: int, call_seconds: float = 30.0, **map_echo) -> WorkerPool:
        pool = WorkerPool(functools.partial(build_echo, **map_echo), num_workers=num_workers, call_seconds=call_seconds)
        list_pools.append(pool)
        wait_until(lambda: pool.num_running() == num_workers)
        return pool

    yield build
    for pool in list_pools:
        pool.close()


@pytest.mark.parametrize("size", [0, 1, 100_000, 60_000_000])
def test_bytes_cross_whole(echo_pool, size: int) -> None:
    body = os.urandom(size)
    answer = echo_pool(1).call("a", body)
    assert answer.reply[0] == "a"
    assert answer.list_parts == [body, b"", body[::-1]]


def test_a_stuck_call_is_ended_once_and_its_process_replaced(echo_pool) -> None:
    pool = echo_pool(1, call_seconds=0.5)
    first_pid = pool.call("a", b"").reply[1]
    start_time = time.monotonic()
    with pytest.raises(WorkerLost, match="no answer in 0.5 s"):
        pool.call("sleep", b"")
    assert time.monotonic() - start_time < 5
    wait_until(lambda: (answer := pool.call("a", b"")) is not None and answer.reply[1] != first_pid)


def test_a_call_waits_for_a_free_process(echo_pool) -> None:
    pool = echo_pool(1, delay_seconds=0.2)
    with ThreadPoolExecutor(3) as executor:
        list_answers = list(executor.map(lambda index: pool.call(index, b"x"), range(3)))
    assert [answer.reply[0] for answer in list_answers] == [0, 1, 2]
    assert max(answer.wait_seconds for answer in list_answers) > 0.3


def test_calls_that_take_long_do_not_hold_up_the_others(echo_pool) -> None:
    pool = echo_pool(2, call_seconds=5)
    with ThreadPoolExecutor(2) as executor:
        list_slow = [executor.submit(pool.call, "sleep", b"") for _ in range(2)]
        wait_until(lambda: not pool._list_free)
        start_time = time.monotonic()
        # returned to the caller, who does it
        assert pool.call("a", b"") is None
        assert time.monotonic() - start_time < WorkerPool.WAIT_SECONDS + 0.5
        assert pool.num_returned() == 1
        assert all(isinstance(slow.exception(), WorkerLost) for slow in list_slow)


def test_idle_processes_that_end_cost_no_call(echo_pool) -> None:
    pool = echo_pool(4)
    for round_index in range(3):
        wait_until(lambda: pool.num_running() == 4)
        with pool._condition:
            list_pids = [worker.process.pid for worker in pool._list_free[-3:]]
        for pid in list_pids:
            os.kill(pid, signal.SIGKILL)
        # at once: more dead processes are picked than a call has tries
        assert pool.call(round_index, b"x").reply[0] == round_index


def test_full_shared_memory_leaves_the_call_to_the_caller(echo_pool, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = echo_pool(1, max_file_bytes=1_000_000)
    pid = pool.call("a", b"x").reply[1]
    # the answer is twice the body
    assert pool.call("a", b"x" * 700_000) is None
    pwrite = os.pwrite
    monkeypatch.setattr(os, "pwrite", lambda *_: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left on device")))
    assert pool.call("a", b"x") is None
    monkeypatch.setattr(os, "pwrite", pwrite)
    # and the process is not blamed
    assert pool.call("a", b"x").reply[1] == pid


def test_a_terminated_process_is_not_replaced_at_once(echo_pool) -> None:
    """The service's process group is being stopped."""
    pool = echo_pool(1)
    os.kill(pool.call("a", b"").reply[1], signal.SIGTERM)
    wait_until(lambda: pool.num_running() == 0)
    time.sleep(1.5)
    assert not pool._list_started
    start_time = time.monotonic()
    pool.close()
    assert time.monotonic() - start_time < 1


def test_processes_ending_under_load_lose_no_file_descriptor(echo_pool) -> None:
    pool = echo_pool(4)
    list_wrong = []

    def call_many(index: int) -> None:
        body = bytes([index]) * 50_000
        for _ in range(60):
            try:
                answer = pool.call(index, body)
            except WorkerLost:
                continue
            if answer is not None and (answer.reply[0] != index or answer.list_parts[0] != body):
                list_wrong.append(index)

    list_threads = [threading.Thread(target=call_many, args=(index,)) for index in range(8)]
    for thread in list_threads:
        thread.start()
    for _ in range(12):
        time.sleep(0.05)
        with pool._condition:
            list_pids = [worker.process.pid for worker in pool._list_running]
        for pid in list_pids[:2]:
            os.kill(pid, signal.SIGKILL)
    for thread in list_threads:
        thread.join()
    assert not list_wrong


def build_slowly():
    time.sleep(60)


def test_closing_does_not_wait_for_a_process_that_is_starting() -> None:
    pool = WorkerPool(build_slowly, num_workers=2, call_seconds=30.0)
    time.sleep(0.5)
    start_time = time.monotonic()
    pool.close()
    assert time.monotonic() - start_time < 3
    assert not any(keeper.is_alive() for keeper in pool._list_keepers)
    assert pool.call("a", b"") is None


def test_the_processes_end_with_the_service() -> None:
    """Killed or finished, the service leaves no process behind, and a normal exit does not wait on one."""
    script = (
        "import functools, os, signal, sys, time\n"
        "from test_prepare_processes import build_echo\n"
        "from deepinfer_server.worker_pool import WorkerPool\n"
        "if __name__ == '__main__':\n"
        "    pool = WorkerPool(functools.partial(build_echo, 0.0), num_workers=2, call_seconds=30.0)\n"
        "    while pool.num_running() < 2: time.sleep(0.02)\n"
        "    print(*[worker.process.pid for worker in pool._list_running], flush=True)\n"
        "    if sys.argv[1] == 'killed': os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    for way in ("killed", "finished"):
        done = subprocess.run(
            [sys.executable, "-c", script, way],
            capture_output=True,
            text=True,
            timeout=START_SECONDS,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(path for path in [os.path.dirname(__file__), *sys.path] if path)},
        )
        list_pids = [int(pid) for pid in done.stdout.split()]
        assert len(list_pids) == 2, done.stderr
        assert way == "killed" or (done.returncode, done.stderr) == (0, "")

        def is_gone(pid: int) -> bool:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            return False

        wait_until(lambda: all(is_gone(pid) for pid in list_pids), 10)
