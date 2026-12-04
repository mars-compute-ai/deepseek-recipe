"""CPU tests of the service's request guards: image destinations and errors, refusals of what the backend cannot serve,
keep-alive frames, the reasoning-content option and the start-up context facts.

Run from server-deepinfer/ with `PYTHONPATH=. python -m pytest tests`.
"""

import asyncio
import base64
import http.server
import json
import multiprocessing
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path
import httpx
import pytest
from deepseek_recipe import ImageError
from deepseek_recipe import InferenceChunk
from deepseek_recipe import Tokenizer
from fastapi.testclient import TestClient
from deepinfer_server import deepinfer_backend
from deepinfer_server import service as service_module
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.backend import MockBackend
from deepinfer_server.deepinfer_backend import DeepInferBackend
from deepinfer_server.engine_rank import AddCommand
from deepinfer_server.engine_rank import EngineRank
from deepinfer_server.engine_rank import PrefillEvent
from deepinfer_server.engine_rank import RankConfig
from deepinfer_server.engine_rank import RankStatus
from deepinfer_server.engine_rank import TokenEvent
from deepinfer_server.service import Service
from deepinfer_server.service import ServiceConfig

SERVER_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = SERVER_ROOT.parent / "static" / "tokenizers" / "v41" / "tokenizer.json"
TOKENIZER = Tokenizer.from_file(str(TOKENIZER_PATH))
MODEL = "deepseek-v4.1-flash-1017-di"
CONTEXT_LIMIT = 1048576
TIMEOUT_SECONDS = 60
MAP_PATHS = {
    "chat_completions": "/v1/chat/completions",
    "responses": "/v1/responses",
    "messages": "/v1/messages",
}


def png_bytes(size: int = 32) -> bytes:
    """A solid grey PNG of size x size pixels."""
    raw = b"".join(b"\x00" + b"\x80\x80\x80" * size for _ in range(size))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


DATA_URL = "data:image/png;base64," + base64.b64encode(png_bytes()).decode()


def image_body(protocol: str, url: str, stream: bool = False) -> dict:
    """A request of one protocol carrying one image and a question."""
    if protocol == "chat_completions":
        content = [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": url}}]
        return {"model": MODEL, "stream": stream, "messages": [{"role": "user", "content": content}]}
    if protocol == "responses":
        content = [{"type": "input_text", "text": "What is this?"}, {"type": "input_image", "image_url": url}]
        return {"model": MODEL, "stream": stream, "input": [{"role": "user", "content": content}]}
    if url.startswith("data:"):
        media_type, data = url.removeprefix("data:").split(";base64,")
        source = {"type": "base64", "media_type": media_type, "data": data}
    else:
        source = {"type": "url", "url": url}
    content = [{"type": "text", "text": "What is this?"}, {"type": "image", "source": source}]
    return {"model": MODEL, "stream": stream, "max_tokens": 64, "messages": [{"role": "user", "content": content}]}


def text_body(protocol: str, stream: bool = False) -> dict:
    """A plain text request of one protocol."""
    if protocol == "responses":
        return {"model": MODEL, "stream": stream, "input": "hi"}
    body = {"model": MODEL, "stream": stream, "messages": [{"role": "user", "content": "hi"}]}
    if protocol == "messages":
        body["max_tokens"] = 64
    return body


def make_client(backend, heartbeat_seconds: float = 15.0, **map_config) -> TestClient:
    service = Service(
        config=ServiceConfig(
            served_model_name=MODEL,
            list_model_aliases=[],
            api_key=None,
            context_limit=CONTEXT_LIMIT,
            heartbeat_seconds=heartbeat_seconds,
            deployment="test",
            map_info={},
            **map_config,
        ),
        backend=backend,
        tokenizer=TOKENIZER,
    )
    return TestClient(service.build_app())


def mock_backend(token_interval_seconds: float = 0.0) -> MockBackend:
    return MockBackend(tokenizer=TOKENIZER, token_interval_seconds=token_interval_seconds)


def error_of(protocol: str, response: httpx.Response) -> dict:
    """The error object of a protocol's error envelope."""
    document = response.json()
    if protocol == "messages":
        assert document["type"] == "error", document
    return document["error"]


class ImageServer:
    """A loopback HTTP server that answers every GET with a PNG and counts them."""

    def __init__(self) -> None:
        self.num_hits = 0
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                owner.num_hits += 1
                data = png_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args) -> None:
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/cat.png"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def image_server():
    server = ImageServer()
    yield server
    server.close()


class SpyResolver:
    """Wraps the recipe's ImageResolver and counts resolve calls."""

    num_resolves = 0

    def __init__(self, fetcher, preprocessor) -> None:
        self._inner = SPY_REAL_RESOLVER(fetcher, preprocessor)

    def resolve(self, sources, quota):
        SpyResolver.num_resolves += 1
        return self._inner.resolve(sources, quota)


SPY_REAL_RESOLVER = service_module.ImageResolver


def stand_in_rank(config: RankConfig, dp_rank: int, inbox: multiprocessing.Queue, outbox: multiprocessing.Queue) -> None:
    """Report ready, then answer each request with max_tokens copies of token 7."""
    outbox.put(RankStatus(dp_rank=dp_rank, state=EngineRank.STATE_READY, detail="", pd_role=config.pd_role))
    while True:
        command = inbox.get()
        if not isinstance(command, AddCommand):
            continue
        outbox.put([PrefillEvent(request_id=command.request_id, cached_tokens=0)])
        num_tokens = min(command.map_sampling["max_tokens"], 4)
        outbox.put(
            [
                TokenEvent(
                    request_id=command.request_id,
                    token_id=7,
                    is_finished=index == num_tokens - 1,
                    finish_reason="FINISHED_LENGTH_CAPPED" if index == num_tokens - 1 else "",
                    prompt_len=len(command.list_token_ids),
                )
                for index in range(num_tokens)
            ]
        )


@pytest.fixture
def stand_in_deepinfer(monkeypatch: pytest.MonkeyPatch):
    """A DeepInferBackend whose ranks are forked stand-ins, started and ready."""
    monkeypatch.setattr(EngineRank, "main", staticmethod(stand_in_rank))
    fork_context = multiprocessing.get_context("fork")
    monkeypatch.setattr(deepinfer_backend.multiprocessing, "get_context", lambda method: fork_context)
    backend = DeepInferBackend(
        RankConfig(
            deepinfer_root="/nonexistent",
            model_path="/nonexistent",
            dp_size=1,
            max_model_len=CONTEXT_LIMIT,
            max_num_seqs=4,
            max_num_batched_tokens=512,
            gpu_memory_utilization=0.5,
        ),
        eos_token_id=1,
        list_thinking_end_ids=[2],
    )
    backend.start()
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while not backend.is_ready():
        assert time.monotonic() < deadline, "the stand-in ranks did not report ready"
        time.sleep(0.05)
    yield backend
    for process in backend._list_processes:
        process.kill()


# 1. SSRF: the image fetcher connects only to global unicast addresses, and its error text stays in the log


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "127.255.0.9",
        "10.1.2.3",
        "172.16.0.1",
        "172.31.255.254",
        "192.168.1.1",
        "169.254.169.254",
        "169.254.10.1",
        "100.64.0.1",
        "100.100.100.200",
        "100.127.255.254",
        "0.0.0.0",
        "0.1.2.3",
        "224.0.0.1",
        "239.255.255.250",
        "240.0.0.1",
        "255.255.255.255",
        "192.0.0.8",
        "192.0.2.10",
        "198.18.0.1",
        "198.51.100.7",
        "203.0.113.9",
        "::",
        "::1",
        "fe80::1",
        "fe80::1%en0",
        "fc00::1",
        "fd00:ec2::254",
        "ff02::1",
        "ff0e::1",
        "2001:db8::1",
        "3fff::1",
        "2001::1",
        "2002:a00:1::1",
        "64:ff9b::a00:1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:100.64.0.1",
        "::ffff:0.0.0.0",
        "::127.0.0.1",
        "not-an-address",
        "",
    ],
)
def test_destination_filter_rejects_non_global_addresses(address: str) -> None:
    assert service_module.DestinationFilter.allows("images.example", address) is False


@pytest.mark.parametrize("address", ["1.1.1.1", "8.8.8.8", "93.184.216.34", "2606:4700:4700::1111", "2a00:1450:4001:80b::200e", "::ffff:8.8.8.8"])
def test_destination_filter_allows_global_unicast(address: str) -> None:
    assert service_module.DestinationFilter.allows("images.example", address) is True


@pytest.mark.parametrize("protocol", list(MAP_PATHS))
def test_image_url_to_loopback_is_refused_without_connecting(protocol: str, image_server: ImageServer) -> None:
    client = make_client(mock_backend())
    response = client.post(MAP_PATHS[protocol], json=image_body(protocol, image_server.url))
    assert response.status_code == 400, response.text
    error = error_of(protocol, response)
    assert error["type"] == "invalid_request_error"
    assert "127.0.0.1" not in error["message"], "the refusal must not echo the address"
    assert image_server.num_hits == 0, "the fetcher connected to a loopback address"


def test_the_filter_decides_the_fetch(monkeypatch: pytest.MonkeyPatch, image_server: ImageServer) -> None:
    monkeypatch.setattr(service_module.DestinationFilter, "allows", staticmethod(lambda host, address: True))
    client = make_client(mock_backend())
    response = client.post(MAP_PATHS["chat_completions"], json=image_body("chat_completions", image_server.url))
    assert response.status_code == 200, response.text
    assert image_server.num_hits == 1


SECRET_TEXT = "messages[0].content[1].image[0]: Failed to download image from http://10.0.0.7:8080/admin?token=s3cret"


@pytest.mark.parametrize(
    "kind",
    ["Fetch", "FetchStatus", "DestinationRejected", "ImageTooLarge", "Decode", "UnsupportedMediaType", "TooManyImages", "Client", "TokenBudget", "SomeFutureKind"],
)
def test_image_error_text_is_replaced_by_a_fixed_message(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    class FailingResolver:
        def __init__(self, fetcher, preprocessor) -> None:
            pass

        def resolve(self, sources, quota):
            error = ImageError(SECRET_TEXT)
            error.kind = kind
            error.is_retryable = False
            raise error

    monkeypatch.setattr(service_module, "ImageResolver", FailingResolver)
    client = make_client(mock_backend())
    list_messages = []
    for _ in range(2):
        response = client.post(MAP_PATHS["chat_completions"], json=image_body("chat_completions", DATA_URL))
        assert response.status_code in (400, 500), response.text
        message = error_of("chat_completions", response)["message"]
        assert "10.0.0.7" not in message and "s3cret" not in message and "Failed to download image from" not in message, message
        list_messages.append(message)
    assert list_messages[0] == list_messages[1]


def test_data_url_images_are_still_served_by_the_mock() -> None:
    client = make_client(mock_backend())
    for protocol in MAP_PATHS:
        response = client.post(MAP_PATHS[protocol], json=image_body(protocol, DATA_URL))
        assert response.status_code == 200, (protocol, response.text)


# 2. A backend that cannot serve images refuses them with a 400 before any fetch


@pytest.mark.parametrize("protocol", list(MAP_PATHS))
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_images_refused_before_fetch_when_the_backend_cannot_serve_them(
    protocol: str,
    stream: bool,
    stand_in_deepinfer: DeepInferBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    SpyResolver.num_resolves = 0
    monkeypatch.setattr(service_module, "ImageResolver", SpyResolver)
    client = make_client(stand_in_deepinfer)
    response = client.post(MAP_PATHS[protocol], json=image_body(protocol, DATA_URL, stream=stream))
    assert response.status_code == 400, response.text
    error = error_of(protocol, response)
    assert error["type"] == "invalid_request_error"
    assert "image" in error["message"]
    assert SpyResolver.num_resolves == 0, "images were resolved before the refusal"
    assert client.post(MAP_PATHS[protocol], json=text_body(protocol, stream=stream)).status_code == 200


def test_backend_capabilities() -> None:
    config = RankConfig(
        deepinfer_root="/nonexistent",
        model_path="/nonexistent",
        dp_size=1,
        max_model_len=1024,
        max_num_seqs=1,
        max_num_batched_tokens=64,
        gpu_memory_utilization=0.5,
    )
    backend = DeepInferBackend(config, eos_token_id=1, list_thinking_end_ids=[2])
    assert backend.serves_images() is False
    # until the ranks report their top-logprob capacity, a starting engine answers 503 as it does to text
    assert backend.serves_logprobs() is True
    assert mock_backend().serves_images() is True
    assert mock_backend().serves_logprobs() is False
    serving = DeepInferBackend(config, eos_token_id=1, list_thinking_end_ids=[2], is_serving_images=True)
    assert serving.serves_images() is True, "--serve-images sends images to the prompt ranks"
    # under P/D a completion engine drops a handed-off prompt with image token ids and its rank fails
    serving_pd = DeepInferBackend(config, eos_token_id=1, list_thinking_end_ids=[2], is_serving_images=True, is_pd=True)
    assert serving_pd.serves_images() is False


# 3. logprobs and top_logprobs are refused, naming the parameter, while the backend returns none


@pytest.mark.parametrize(
    "protocol,map_extra,param",
    [
        ("chat_completions", {"logprobs": True}, "logprobs"),
        ("chat_completions", {"logprobs": True, "top_logprobs": 5}, "top_logprobs"),
        ("chat_completions", {"logprobs": True, "top_logprobs": 0}, "top_logprobs"),
        ("responses", {"top_logprobs": 3}, "top_logprobs"),
    ],
)
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_logprobs_refused_naming_the_parameter(protocol: str, map_extra: dict, param: str, stream: bool) -> None:
    client = make_client(mock_backend())
    response = client.post(MAP_PATHS[protocol], json={**text_body(protocol, stream=stream), **map_extra})
    assert response.status_code == 400, response.text
    error = error_of(protocol, response)
    assert error["type"] == "invalid_request_error"
    assert error["param"] == param
    assert param in error["message"]


def test_logprobs_false_is_served() -> None:
    client = make_client(mock_backend())
    response = client.post(MAP_PATHS["chat_completions"], json={**text_body("chat_completions"), "logprobs": False})
    assert response.status_code == 200, response.text


# 5. Keep-alive frames: DeepSeek's `: keep-alive` comment on the OpenAI protocols, Anthropic's ping event on Messages


@pytest.mark.parametrize(
    "protocol,keepalive,list_absent",
    [
        ("chat_completions", ": keep-alive\n\n", [": ping"]),
        ("responses", ": keep-alive\n\n", [": ping"]),
        ("messages", 'event: ping\ndata: {"type": "ping"}\n\n', [": keep-alive"]),
    ],
)
def test_keepalive_frames(protocol: str, keepalive: str, list_absent: list[str]) -> None:
    client = make_client(mock_backend(token_interval_seconds=0.25), heartbeat_seconds=0.05)
    response = client.post(MAP_PATHS[protocol], json=text_body(protocol, stream=True))
    assert response.status_code == 200, response.text
    assert keepalive in response.text, response.text[:400]
    for absent in list_absent:
        assert absent not in response.text


# reasoning_content_behavior: DeepSeek's 400 for missing reasoning_content with tools, as a start-up option

TOOLS = [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}]
MESSAGES_MISSING_REASONING = [
    {"role": "user", "content": "What time is it?"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "12:00"},
]


def test_reasoning_content_reject_option() -> None:
    # The default is DeepSeek's API's: 400 (the buyer's self-test case 7.26, 2 December 2026)
    body = {"model": MODEL, "messages": MESSAGES_MISSING_REASONING, "tools": TOOLS}
    response = make_client(mock_backend()).post(MAP_PATHS["chat_completions"], json=body)
    assert response.status_code == 400, response.text
    assert "reasoning_content" in error_of("chat_completions", response)["message"]
    response = make_client(mock_backend(), reasoning_content_behavior="fill_empty").post(MAP_PATHS["chat_completions"], json=body)
    assert response.status_code == 200, "fill_empty fills the missing reasoning_content: " + response.text


def test_reasoning_content_is_filled_on_responses_and_messages() -> None:
    # DeepSeek has no Responses API, and its clients may pass reasoning back only as encrypted_content
    client = make_client(mock_backend())
    responses_body = {
        "model": MODEL,
        "tools": [{"type": "function", "name": "get_time", "parameters": {"type": "object", "properties": {}}}],
        "input": [
            {"role": "user", "content": "What time is it?"},
            {"type": "reasoning", "summary": [], "encrypted_content": "resp_abc-0"},
            {"type": "function_call", "call_id": "call_00_abcdefgh", "name": "get_time", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_00_abcdefgh", "output": "12:00"},
        ],
    }
    response = client.post(MAP_PATHS["responses"], json=responses_body)
    assert response.status_code == 200, response.text
    messages_body = {
        "model": MODEL,
        "max_tokens": 64,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "tools": [{"name": "get_time", "input_schema": {"type": "object", "properties": {}}}],
        "messages": [
            {"role": "user", "content": "What time is it?"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_time", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "12:00"}]},
        ],
    }
    response = client.post(MAP_PATHS["messages"], json=messages_body)
    assert response.status_code == 200, response.text


def test_reasoning_content_unknown_option_is_refused_at_start() -> None:
    with pytest.raises(ValueError):
        make_client(mock_backend(), reasoning_content_behavior="ignore")


# 6. The context limit: --help states the default and the model's window; the service logs and reports it at start


def run_module(*args: str, timeout: float = TIMEOUT_SECONDS) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "deepinfer_server", *args],
        cwd=SERVER_ROOT,
        env={**os.environ, "PYTHONPATH": str(SERVER_ROOT)},
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_help_states_the_context_window_and_options() -> None:
    result = run_module("--help")
    assert result.returncode == 0, result.stderr
    text = " ".join(result.stdout.split())
    assert "524,288" in text and "1,048,576" in text, text
    assert "--reasoning-content-behavior" in text


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_start_logs_and_reports_the_context_limit(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "config.json").write_text(json.dumps({"eos_token_id": 1}))
    port = free_port()
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "deepinfer_server",
            "--backend",
            "deepinfer",
            "--deepinfer-root",
            str(tmp_path / "no-deepinfer"),
            "--model-path",
            str(model_path),
            "--dp-size",
            "1",
            "--skip-warmup",
            "--port",
            str(port),
            "--access-log",
            str(tmp_path / "access.jsonl"),
        ],
        cwd=SERVER_ROOT,
        env={**os.environ, "PYTHONPATH": str(SERVER_ROOT)},
        stderr=subprocess.PIPE,
        text=True,
    )
    list_lines = []
    try:
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            line = process.stderr.readline()
            if not line:
                break
            list_lines.append(line)
            if "Uvicorn running" in line:
                break
        info = httpx.get(f"http://127.0.0.1:{port}/info", timeout=10).json()
    finally:
        process.terminate()
        process.wait(timeout=30)
    notice = [line for line in list_lines if "context limit" in line]
    assert notice, "".join(list_lines)
    assert "524288" in notice[0] and "1048576" in notice[0], notice[0]
    assert info["context_limit"] == 524288
    assert info["model_context_window"] == 1048576
    assert info["reasoning_content_behavior"] == "reject"
    engine_log = (tmp_path / "access.engine.jsonl").read_text().splitlines()
    map_start = next(json.loads(line) for line in engine_log if '"start"' in line)
    assert map_start["start"]["context_limit"] == 524288


# 7. What DeepSeek's chat answers carry and its Messages API answers (the buyer's self-test, 2 December 2026)


def test_chat_answers_name_the_serving_setup_in_system_fingerprint() -> None:
    client = make_client(mock_backend())
    whole = client.post(MAP_PATHS["chat_completions"], json=text_body("chat_completions")).json()
    fingerprint = whole["system_fingerprint"]
    assert isinstance(fingerprint, str) and fingerprint.startswith("fp_") and len(fingerprint) == 19, fingerprint
    assert client.post(MAP_PATHS["chat_completions"], json=text_body("chat_completions")).json()["system_fingerprint"] == fingerprint
    streamed = client.post(MAP_PATHS["chat_completions"], json=text_body("chat_completions", stream=True)).text
    list_chunks = [json.loads(line[6:]) for line in streamed.splitlines() if line.startswith("data: {")]
    assert list_chunks and all(chunk["system_fingerprint"] == fingerprint for chunk in list_chunks)
    # another deployment is another setup; a configured fingerprint is said as it is
    service = Service(
        config=ServiceConfig(
            served_model_name=MODEL,
            list_model_aliases=[],
            api_key=None,
            context_limit=CONTEXT_LIMIT,
            heartbeat_seconds=15.0,
            deployment="another",
            map_info={},
        ),
        backend=mock_backend(),
        tokenizer=TOKENIZER,
    )
    elsewhere = TestClient(service.build_app()).post(MAP_PATHS["chat_completions"], json=text_body("chat_completions")).json()
    assert elsewhere["system_fingerprint"] != fingerprint
    named = make_client(mock_backend(), system_fingerprint="fp_given").post(MAP_PATHS["chat_completions"], json=text_body("chat_completions"))
    assert named.json()["system_fingerprint"] == "fp_given"


def test_messages_count_tokens_counts_as_the_answer_reports() -> None:
    client = make_client(mock_backend())
    body = text_body("messages")
    answered = client.post(MAP_PATHS["messages"], json=body).json()
    counted = client.post("/v1/messages/count_tokens", json={"model": MODEL, "messages": body["messages"]})
    assert counted.status_code == 200, counted.text
    assert counted.json() == {"input_tokens": answered["usage"]["input_tokens"]}
    assert counted.headers["x-request-id"]


def test_messages_count_tokens_refuses_what_messages_refuses(
    stand_in_deepinfer: DeepInferBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = make_client(mock_backend()).post("/v1/messages/count_tokens", json={"model": MODEL, "messages": []})
    assert response.status_code == 400, response.text
    assert error_of("messages", response)["message"]
    # a picture, where the engine serves none, before anything is fetched
    SpyResolver.num_resolves = 0
    monkeypatch.setattr(service_module, "ImageResolver", SpyResolver)
    body = image_body("messages", DATA_URL)
    del body["max_tokens"]
    response = make_client(stand_in_deepinfer).post("/v1/messages/count_tokens", json=body)
    assert response.status_code == 400, response.text
    assert "image" in error_of("messages", response)["message"]
    assert SpyResolver.num_resolves == 0


def test_messages_count_tokens_needs_the_key() -> None:
    service = Service(
        config=ServiceConfig(
            served_model_name=MODEL,
            list_model_aliases=[],
            api_key="secret",
            context_limit=CONTEXT_LIMIT,
            heartbeat_seconds=15.0,
            deployment="test",
            map_info={},
        ),
        backend=mock_backend(),
        tokenizer=TOKENIZER,
    )
    client = TestClient(service.build_app())
    body = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/messages/count_tokens", json=body).status_code == 401
    assert client.post("/v1/messages/count_tokens", json=body, headers={"x-api-key": "secret"}).status_code == 200

# video and audio content parts are refused with a fixed text in each protocol's error shape


@pytest.mark.parametrize(
    "protocol,path,body",
    [
        ("chat_completions", "/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "hi"}, {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}]}]}),
        ("chat_completions", "/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]}]}),
        ("responses", "/v1/responses", {"model": MODEL, "input": [{"role": "user", "content": [
            {"type": "input_video", "video_url": "https://example.com/v.mp4"}]}]}),
        ("messages", "/v1/messages", {"model": MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": [
            {"type": "video", "source": {"type": "url", "url": "https://example.com/v.mp4"}}]}]}),
    ],
)
def test_video_and_audio_are_refused(protocol: str, path: str, body: dict) -> None:
    response = make_client(mock_backend()).post(path, json=body)
    assert response.status_code == 400
    error = error_of(protocol, response)
    assert error["type"] == "invalid_request_error"
    assert error["message"] == service_module.Service.MEDIA_NOT_SERVED_MESSAGE


# 9. Batching: the tokens of one engine step reach the protocol in one chunk, and usage is read from merged frames


def test_tokens_of_one_step_arrive_in_one_chunk(stand_in_deepinfer: DeepInferBackend) -> None:
    async def collect() -> list:
        request = GenerationRequest(
            request_id="batch-test",
            list_token_ids=[5, 6, 7],
            list_images=[],
            prompt_tokens=3,
            max_tokens=4,
            starts_in_reasoning=False,
            inference_options=None,
        )
        stream = stand_in_deepinfer._run(request=request, map_sampling={"max_tokens": 4}, use_prefix_cache=False)
        return [chunk async for chunk in stream]

    list_chunks = asyncio.run(collect())
    list_kinds = [chunk.kind for chunk in list_chunks]
    assert list_kinds == ["ready", "tokens", "finish"], list_kinds
    assert list_chunks[1].token_ids == [7, 7, 7, 7]


def test_usage_is_read_from_merged_sse_frames() -> None:
    frames = [
        'data: {"choices": [{"delta": {"content": "a"}}]}\n\ndata: {"choices": [], "usage": {"prompt_tokens": 3}}\n\n',
        "data: [DONE]\n\n",
    ]
    assert Service._extract_usage_of_frames(frames) == {"prompt_tokens": 3}
    anthropic = 'event: message_delta\ndata: {"type": "message_delta", "usage": {"output_tokens": 9}}\n\nevent: message_stop\ndata: {"type": "message_stop"}\n\n'
    assert Service._extract_usage_of_frames([anthropic]) == {"output_tokens": 9}
    assert Service._extract_usage_of_frames(['{"usage": {"total_tokens": 4}}']) == {"total_tokens": 4}


class OneChunkBackend(MockBackend):
    """The mock's answer in one tokens chunk, as the DeepInfer backend hands over the tokens of one engine step."""

    async def generate(self, request: GenerationRequest):
        list_token_ids = []
        async for chunk in super().generate(request):
            if chunk.kind == "tokens":
                list_token_ids.extend(chunk.token_ids)
                continue
            if chunk.kind == "finish" and list_token_ids:
                yield InferenceChunk.tokens(list_token_ids)
            yield chunk


def sse_events_without_ids(text: str) -> list[str]:
    """The SSE events of a stream with the per-request id and timestamps blanked."""
    list_events = []
    for event in text.split("\n\n"):
        if "data:" not in event:
            continue
        event = re.sub(r'"(id|created|created_at|completed_at|item_id|signature)":("[^"]*"|\d+)', r'"\1":_', event)
        event = re.sub(r'(msg|resp|rs|fc)_[0-9a-f]{8,}', r'\1_', event)
        list_events.append(event)
    return list_events


@pytest.mark.parametrize("protocol", ["chat_completions", "responses", "messages"])
def test_tokens_of_one_chunk_stream_as_one_event_each(protocol: str) -> None:
    """A client timing the gaps between SSE events sees one event per token, however the backend batches them."""
    body = text_body(protocol, stream=True)
    per_token = make_client(mock_backend()).post(MAP_PATHS[protocol], json=body).text
    one_chunk = make_client(OneChunkBackend(tokenizer=TOKENIZER, token_interval_seconds=0.0)).post(
        MAP_PATHS[protocol], json=body
    ).text
    list_per_token = sse_events_without_ids(per_token)
    assert len(TOKENIZER.encode(MockBackend.MOCK_ANSWER)) > 1
    assert sse_events_without_ids(one_chunk) == list_per_token
