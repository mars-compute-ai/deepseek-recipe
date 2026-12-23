"""CPU tests of images and log probabilities on the DeepInfer backend.

The rank loop runs in a thread over a fake DeepInfer engine, which records what the rank adds and returns
scripted outputs; the service runs end to end over forked stand-in ranks, one instance or P/D.

Run from server-deepinfer/ with `PYTHONPATH=. python -m pytest tests`.
"""

import base64
import json
import re
import math
import multiprocessing
import os
import pickle
import queue
import struct
import sys
import threading
import time
import types
import zlib
from pathlib import Path
import pytest
from deepseek_recipe import IMAGE_SPECIAL_TOKEN_ID
from deepseek_recipe import ImageQuota
from deepseek_recipe import ImageResolver
from deepseek_recipe import OpenCvImagePreprocessor
from deepseek_recipe import ReqwestImageFetcher
from deepseek_recipe import Tokenizer
from deepseek_recipe import DataUrlImageSource
from fastapi.testclient import TestClient
from deepinfer_server import deepinfer_backend
from deepinfer_server.deepinfer_backend import BackendError
from deepinfer_server.deepinfer_backend import DeepInferBackend
from deepinfer_server.deepinfer_backend import HandoffLogprobsJoin
from deepinfer_server.engine_rank import AbortCommand
from deepinfer_server.engine_rank import AddCommand
from deepinfer_server.engine_rank import EngineRank
from deepinfer_server.engine_rank import LogprobsCommand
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
EOS_TOKEN_ID = 1
ANSWER_IDS = TOKENIZER.encode("Hello world, how are you")
# DeepInfer's image layout: [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END], from 14-pixel
# patches downsampled by 3; the recipe hands over sizes its own fitting leaves unchanged, which the engine does not resize
PATCH_SIZE = 14
DOWNSAMPLE_RATIO = 3


def engine_image_tokens(width: int, height: int) -> int:
    """The tokens DeepInfer expands an image placeholder of an already fitted width x height into."""
    n_llm_w = math.ceil(width // PATCH_SIZE / DOWNSAMPLE_RATIO)
    n_llm_h = math.ceil(height // PATCH_SIZE / DOWNSAMPLE_RATIO)
    return n_llm_h * (n_llm_w + 1) + 2


def byte_level_alphabet() -> dict[str, int]:
    """The byte-level vocabulary's characters and the bytes they stand for."""
    list_bytes = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    list_chars = list(list_bytes)
    next_char = 0
    for byte in range(256):
        if byte not in list_bytes:
            list_bytes.append(byte)
            list_chars.append(256 + next_char)
            next_char += 1
    return {chr(char): byte for char, byte in zip(list_chars, list_bytes)}


BYTE_OF_CHAR = byte_level_alphabet()
VOCAB_BY_ID = {token_id: token for token, token_id in json.loads(TOKENIZER_PATH.read_text())["model"]["vocab"].items()}


def token_bytes(token_id: int) -> bytes:
    """The bytes a token id stands for."""
    return bytes(BYTE_OF_CHAR[char] for char in VOCAB_BY_ID[token_id])


def logprob_of(index: int) -> float:
    """The stand-in log probability of the index-th answer token."""
    return -0.125 * (index + 1)


def top_of(index: int, top_logprobs: int) -> list[tuple[int, float]]:
    """The stand-in alternatives of the index-th answer token: the token itself first."""
    list_ids = [ANSWER_IDS[index]] + [token_id for token_id in ANSWER_IDS if token_id != ANSWER_IDS[index]]
    return [(token_id, logprob_of(index) - rank) for rank, token_id in enumerate(list_ids[:top_logprobs])]


def png_rect(width: int, height: int) -> bytes:
    """A PNG of width x height pixels with a diagonal gradient."""
    rows = []
    for y in range(height):
        value = (y * 255 // max(height - 1, 1)) & 0xFF
        rows.append(b"\x00" + bytes((value, 255 - value, 128)) * width)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")


def data_url(width: int, height: int) -> str:
    return "data:image/png;base64," + base64.b64encode(png_rect(width, height)).decode()


def make_client(backend) -> TestClient:
    service = Service(
        config=ServiceConfig(
            served_model_name=MODEL,
            list_model_aliases=[],
            api_key=None,
            context_limit=CONTEXT_LIMIT,
            heartbeat_seconds=15.0,
            deployment="test",
            map_info={},
        ),
        backend=backend,
        tokenizer=TOKENIZER,
    )
    return TestClient(service.build_app())


# 1. The join of a prompt rank's handed-off log probabilities with the token its completion rank admits


def token_event(token_id: int, **map_fields) -> TokenEvent:
    return TokenEvent(request_id="r", token_id=token_id, is_finished=False, finish_reason="", prompt_len=10, **map_fields)


def test_join_when_the_log_probabilities_come_first() -> None:
    join = HandoffLogprobsJoin()
    assert join.push(token_event(5, logprob=-0.5, list_top_logprobs=[(5, -0.5)], is_handed_off=True)) == []
    assert not join.is_holding()
    list_ready = join.push(token_event(5, is_admitted=True))
    assert [(event.token_id, event.logprob, event.list_top_logprobs) for event in list_ready] == [(5, -0.5, [(5, -0.5)])]


def test_join_holds_the_admitted_token_and_what_follows_until_its_log_probabilities_come() -> None:
    join = HandoffLogprobsJoin()
    assert join.push(token_event(5, is_admitted=True)) == []
    assert join.push(token_event(6, logprob=-1.0, list_top_logprobs=[])) == []
    assert join.is_holding()
    list_ready = join.push(token_event(5, logprob=-0.5, list_top_logprobs=[(5, -0.5)], is_handed_off=True))
    assert [(event.token_id, event.logprob) for event in list_ready] == [(5, -0.5), (6, -1.0)]
    assert not join.is_holding()


def test_join_refuses_a_different_token() -> None:
    join = HandoffLogprobsJoin()
    join.push(token_event(5, logprob=-0.5, list_top_logprobs=[], is_handed_off=True))
    with pytest.raises(BackendError):
        join.push(token_event(6, is_admitted=True))


# 2. The rank loop over a fake DeepInfer engine


class StopRank(Exception):
    """Ends a rank loop under test."""


class FakeRequestOutput:
    """DeepInfer's RequestOutput: static getters of an output pointer, here an index into a registry."""

    list_outputs: list[dict] = []

    @classmethod
    def make(cls, **map_output) -> int:
        cls.list_outputs.append(map_output)
        return len(cls.list_outputs) - 1

    @classmethod
    def get_request_id(cls, pointer: int) -> str:
        return cls.list_outputs[pointer]["request_id"]

    @classmethod
    def get_finished(cls, pointer: int) -> bool:
        return cls.list_outputs[pointer]["finished"]

    @classmethod
    def get_token_id(cls, pointer: int) -> int:
        return cls.list_outputs[pointer]["token_id"]

    @classmethod
    def get_finish_reason(cls, pointer: int) -> str:
        return cls.list_outputs[pointer].get("finish_reason", "")

    @classmethod
    def get_prompt_len(cls, pointer: int) -> int:
        return cls.list_outputs[pointer]["prompt_len"]

    @classmethod
    def get_token_logprobs(cls, pointer: int) -> float:
        return cls.list_outputs[pointer]["logprob"]

    @classmethod
    def get_top_token_ids(cls, pointer: int) -> list[int]:
        return [token_id for token_id, _ in cls.list_outputs[pointer]["top"]]

    @classmethod
    def get_top_logprobs(cls, pointer: int) -> list[float]:
        return [logprob for _, logprob in cls.list_outputs[pointer]["top"]]


class FakeSamplingParams:
    """DeepInfer's SamplingParams: its keyword arguments, and its refusal of too many top_logprobs."""

    MAX_TOP_LOGPROBS = 1024

    def __init__(self, **map_kwargs) -> None:
        if map_kwargs.get("top_logprobs", 0) > self.MAX_TOP_LOGPROBS:
            raise ValueError(f"top_logprobs must be in [0, {self.MAX_TOP_LOGPROBS}]")
        self.map_kwargs = map_kwargs


class AbsentAttribute:
    """Marks a FakeEngine attribute an older engine lacks; FakeEngine reads it as missing."""


class FakeEngine:
    """An engine that records what it is given and returns the outputs a test queues for its next step."""

    def __init__(self, has_multimodal: bool) -> None:
        self.multi_modal_processor = object() if has_multimodal else None
        self.list_added: list[dict] = []
        self.list_aborted: list = []
        self.queue_steps: queue.Queue = queue.Queue()
        self.list_admitted: list = []
        self.list_rejected: list = []
        # tied to the processor for this fake only: a real completion rank of a vision model has no processor (the
        # prompt rank encodes images) and still takes image token ids; tests of that case set the flag themselves
        self.accepts_image_tokens = has_multimodal
        self.is_dropping = False
        self.list_self_aborts: list[str] = []
        self.stop = threading.Event()

    def add_request(self, user_id, request_id, sampling_params, prompt_token_ids, multi_modal_data=None, extra=None):
        self.list_added.append(
            dict(request_id=request_id, sampling=sampling_params.map_kwargs, token_ids=list(prompt_token_ids), multi_modal_data=multi_modal_data)
        )
        return None if self.is_dropping else types.SimpleNamespace(cached_hit_tokens=0)

    def abort_request(self, request_id) -> tuple[int, int]:
        self.list_aborted.append(request_id)
        return 0, 0

    def step(self) -> list[int]:
        if self.stop.is_set():
            raise StopRank()
        time.sleep(0.002)
        while self.list_self_aborts:
            # as the engine does on an image it cannot decode: through self.abort_request
            self.abort_request([self.list_self_aborts.pop()])
        try:
            return self.queue_steps.get_nowait()
        except queue.Empty:
            return []

    def __getattribute__(self, name: str):
        value = object.__getattribute__(self, name)
        if isinstance(value, AbsentAttribute):
            raise AttributeError(name)
        return value

    def take_admitted(self) -> list:
        list_admitted, self.list_admitted = self.list_admitted, []
        return list_admitted

    def take_rejected(self) -> list:
        list_rejected, self.list_rejected = self.list_rejected, []
        return list_rejected

    def clear_prefix_cache(self) -> int:
        return 0


class RankHarness:
    """One rank loop in a thread over a FakeEngine, with its inbox and outbox."""

    def __init__(self, engine: FakeEngine, role: str) -> None:
        self.engine = engine
        self.inbox: queue.Queue = queue.Queue()
        self.outbox: queue.Queue = queue.Queue()
        config = RankConfig(
            deepinfer_root="/nonexistent",
            model_path="/nonexistent",
            dp_size=1,
            max_model_len=CONTEXT_LIMIT,
            max_num_seqs=4,
            max_num_batched_tokens=512,
            gpu_memory_utilization=0.5,
            pd_role=role,
        )
        self.rank = EngineRank(config=config, dp_rank=0, inbox=self.inbox, outbox=self.outbox)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.list_events: list = []

    def _loop(self) -> None:
        try:
            self.rank._run()
        except StopRank:
            pass

    def events(self, predicate, timeout: float = 5.0) -> list:
        """The events seen so far once one matches predicate."""
        deadline = time.monotonic() + timeout
        while not any(predicate(event) for event in self.list_events):
            assert time.monotonic() < deadline, self.list_events
            try:
                message = self.outbox.get(timeout=0.05)
            except queue.Empty:
                continue
            self.list_events.extend(message if isinstance(message, list) else [message])
        return self.list_events


@pytest.fixture
def run_rank(monkeypatch: pytest.MonkeyPatch):
    """Start a rank loop over a FakeEngine with fake DeepInfer modules; stop it and restore the environment after."""
    map_environ = dict(os.environ)
    list_harnesses = []

    def start(
        role: str = EngineRank.ROLE_OFF,
        has_multimodal: bool = True,
        max_top_logprobs: int = 1024,
        list_absent: tuple[str, ...] = (),
    ) -> RankHarness:
        engine = FakeEngine(has_multimodal)
        for name in list_absent:
            # an older engine without this attribute or method
            setattr(engine, name, AbsentAttribute())
        module_config = types.ModuleType("_config")
        module_config.setup_common_env = lambda **map_kwargs: None
        module_config.create_llm = lambda *args, **map_kwargs: types.SimpleNamespace(llm_engine=engine)
        module_deepinfer = types.ModuleType("deepinfer")
        module_deepinfer.envs = types.SimpleNamespace(DEEPINFER_MAX_TOP_LOGPROBS=max_top_logprobs)
        module_c = types.ModuleType("deepinfer._C")
        module_engine = types.ModuleType("deepinfer._C.engine")
        module_engine.RequestOutput = FakeRequestOutput
        module_sampling = types.ModuleType("deepinfer.sampling_params")
        module_sampling.SamplingParams = type("SamplingParams", (FakeSamplingParams,), {"MAX_TOP_LOGPROBS": max_top_logprobs})
        for name, module in [
            ("_config", module_config),
            ("deepinfer", module_deepinfer),
            ("deepinfer._C", module_c),
            ("deepinfer._C.engine", module_engine),
            ("deepinfer.sampling_params", module_sampling),
        ]:
            monkeypatch.setitem(sys.modules, name, module)
        harness = RankHarness(engine, role)
        harness.thread.start()
        list_harnesses.append(harness)
        return harness

    yield start
    for harness in list_harnesses:
        harness.engine.stop.set()
        harness.thread.join(timeout=5)
    os.environ.clear()
    os.environ.update(map_environ)


def add_command(request_id: str = "r1", **map_fields) -> AddCommand:
    return AddCommand(
        request_id=request_id,
        list_token_ids=[11, IMAGE_SPECIAL_TOKEN_ID, 12, IMAGE_SPECIAL_TOKEN_ID, 13],
        map_sampling={"temperature": 1.0, "top_p": 1.0, "max_tokens": 4},
        **map_fields,
    )


def test_rank_reports_what_it_serves(run_rank) -> None:
    harness = run_rank(has_multimodal=True, max_top_logprobs=64)
    status = harness.events(lambda event: isinstance(event, RankStatus))[0]
    assert (status.state, status.max_top_logprobs) == ("ready", 64)
    harness = run_rank(role=EngineRank.ROLE_COMPLETION, has_multimodal=False)
    status = harness.events(lambda event: isinstance(event, RankStatus))[0]
    assert status.pd_role == "completion"


def test_rank_gives_the_engine_the_images_in_prompt_order(run_rank) -> None:
    harness = run_rank()
    harness.inbox.put(add_command(list_image_bytes=[b"first", b"second"], list_image_sizes=[(546, 546), (1708, 966)]))
    harness.inbox.put(add_command("r2"))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "r2")
    map_added = {added["request_id"]: added for added in harness.engine.list_added}
    assert map_added["r1"]["multi_modal_data"] == {"image_bytes": [b"first", b"second"], "image_sizes": [(546, 546), (1708, 966)]}
    # a text request on an engine with a multimodal processor gets empty lists, as before
    assert map_added["r2"]["multi_modal_data"] == {"image_bytes": [], "image_sizes": []}


def test_rank_without_a_multimodal_processor_refuses_images_and_keeps_running(run_rank) -> None:
    harness = run_rank(has_multimodal=False)
    harness.inbox.put(add_command(list_image_bytes=[b"x"], list_image_sizes=[(546, 546)]))
    harness.inbox.put(add_command("r2"))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "r2")
    list_events = harness.events(lambda event: isinstance(event, TokenEvent) and event.request_id == "r1")
    end = next(event for event in list_events if isinstance(event, TokenEvent) and event.request_id == "r1")
    assert (end.is_finished, end.finish_reason, end.token_id) == (True, EngineRank.FINISH_ADD_REFUSED, None)
    assert "multimodal" in end.detail
    assert [added["request_id"] for added in harness.engine.list_added] == ["r2"]
    assert harness.engine.list_added[0]["multi_modal_data"] is None


def test_rank_ends_a_request_the_engine_refuses_or_drops(run_rank) -> None:
    harness = run_rank(max_top_logprobs=8)
    harness.inbox.put(AddCommand(request_id="r1", list_token_ids=[1], map_sampling={"max_tokens": 4, "top_logprobs": 20}, is_logprobs=True))
    list_events = harness.events(lambda event: isinstance(event, TokenEvent) and event.request_id == "r1")
    assert list_events[-1].finish_reason == EngineRank.FINISH_ADD_REFUSED and "top_logprobs" in list_events[-1].detail
    harness.engine.is_dropping = True
    harness.inbox.put(add_command("r2"))
    list_events = harness.events(lambda event: isinstance(event, TokenEvent) and event.request_id == "r2")
    assert list_events[-1].finish_reason == EngineRank.FINISH_ADD_REFUSED and "out of range" in list_events[-1].detail


def test_rank_ends_a_request_the_engine_aborts_on_its_own(run_rank) -> None:
    harness = run_rank()
    harness.inbox.put(add_command(list_image_bytes=[b"bad", b"bad"], list_image_sizes=[(546, 546), (546, 546)]))
    harness.events(lambda event: isinstance(event, PrefillEvent))
    harness.engine.list_self_aborts.append("r1")
    list_events = harness.events(lambda event: isinstance(event, TokenEvent))
    assert list_events[-1].finish_reason == EngineRank.FINISH_ENGINE_ABORTED
    # the service's own abort of an ended request is not reported again
    harness.inbox.put(AbortCommand(request_id="r1"))
    harness.inbox.put(add_command("r2"))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "r2")
    assert sum(isinstance(event, TokenEvent) and event.request_id == "r1" for event in harness.list_events) == 1


def test_prompt_rank_encodes_images_it_hands_off(run_rank) -> None:
    """Under P/D the prompt rank's vision encoder takes the images, as outside it; the completion engine takes the
    image token ids of the handed-off prompt (DeepInfer 59c22ea), which the service checks before serving images."""
    harness = run_rank(role=EngineRank.ROLE_PROMPT)
    harness.inbox.put(add_command(decode_rank=0, list_image_bytes=[b"x"], list_image_sizes=[(546, 546)]))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "r1")
    [added] = harness.engine.list_added
    assert added["multi_modal_data"] == {"image_bytes": [b"x"], "image_sizes": [(546, 546)]}


def test_completion_rank_ends_a_rejected_handoff_alone(run_rank) -> None:
    """A handoff the completion engine rejects ends that request with ADD_REFUSED; the rank keeps stepping and admits
    the next handoff (before DeepInfer's take_rejected, the engine raised and the rank failed)."""
    harness = run_rank(role=EngineRank.ROLE_COMPLETION, has_multimodal=False)
    harness.events(lambda event: isinstance(event, RankStatus))
    harness.engine.list_rejected = [types.SimpleNamespace(request_id="bad", detail="a token id is out of range")]
    list_events = harness.events(lambda event: isinstance(event, TokenEvent) and event.request_id == "bad")
    [ended] = [event for event in list_events if isinstance(event, TokenEvent) and event.request_id == "bad"]
    assert (ended.is_finished, ended.finish_reason) == (True, EngineRank.FINISH_ADD_REFUSED)
    assert "out of range" in ended.detail
    harness.engine.list_admitted = [types.SimpleNamespace(request_id="good", output_token_ids=[9], prompt_len=5)]
    harness.events(lambda event: isinstance(event, TokenEvent) and event.request_id == "good")


def test_a_rank_whose_engine_predates_the_image_and_rejection_fields(run_rank) -> None:
    """An engine without accepts_image_tokens (before DeepInfer 59c22ea) reports False, and a completion rank whose
    engine has no take_rejected (before DeepInfer #11) still admits and decodes."""
    harness = run_rank(
        role=EngineRank.ROLE_COMPLETION, has_multimodal=False, list_absent=("accepts_image_tokens", "take_rejected")
    )
    [status] = [event for event in harness.events(lambda event: isinstance(event, RankStatus)) if isinstance(event, RankStatus)]
    assert status.accepts_image_tokens is False
    harness.engine.list_admitted = [types.SimpleNamespace(request_id="good", output_token_ids=[9], prompt_len=5)]
    harness.events(lambda event: isinstance(event, TokenEvent) and event.request_id == "good")


def test_rank_reads_log_probabilities_only_for_requests_that_ask(run_rank) -> None:
    harness = run_rank()
    harness.inbox.put(add_command("plain"))
    harness.inbox.put(add_command("asks", is_logprobs=True))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "asks")
    top = [(9, -0.25), (8, -1.5)]
    harness.engine.queue_steps.put(
        [
            FakeRequestOutput.make(request_id="plain", finished=True, token_id=9, finish_reason="FINISHED_STOPPED", prompt_len=5),
            FakeRequestOutput.make(request_id="asks", finished=True, token_id=9, finish_reason="FINISHED_STOPPED", prompt_len=5, logprob=-0.25, top=top),
        ]
    )
    list_events = harness.events(lambda event: isinstance(event, TokenEvent) and event.request_id == "asks")
    map_events = {event.request_id: event for event in list_events if isinstance(event, TokenEvent)}
    assert (map_events["plain"].logprob, map_events["plain"].list_top_logprobs) == (None, None)
    assert (map_events["asks"].logprob, map_events["asks"].list_top_logprobs) == (-0.25, top)


def test_prompt_rank_reports_the_handed_off_token_only_for_its_log_probabilities(run_rank) -> None:
    harness = run_rank(role=EngineRank.ROLE_PROMPT)
    harness.inbox.put(add_command("plain", decode_rank=0))
    harness.inbox.put(add_command("asks", decode_rank=0, is_logprobs=True))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "asks")
    harness.engine.queue_steps.put(
        [
            FakeRequestOutput.make(request_id="plain", finished=False, token_id=9, prompt_len=5),
            FakeRequestOutput.make(request_id="asks", finished=False, token_id=9, prompt_len=5, logprob=-0.25, top=[(9, -0.25)]),
        ]
    )
    list_events = harness.events(lambda event: isinstance(event, TokenEvent))
    list_tokens = [event for event in list_events if isinstance(event, TokenEvent)]
    assert [(event.request_id, event.is_handed_off, event.logprob) for event in list_tokens] == [("asks", True, -0.25)]
    # both left the prompt rank: a later abort is the completion rank's
    harness.inbox.put(AbortCommand(request_id="asks"))
    harness.inbox.put(add_command("r3", decode_rank=0))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "r3")
    assert harness.engine.list_aborted == []


def test_completion_rank_marks_admitted_tokens_and_reads_log_probabilities_it_was_told_of(run_rank) -> None:
    harness = run_rank(role=EngineRank.ROLE_COMPLETION, has_multimodal=False)
    harness.events(lambda event: isinstance(event, RankStatus))
    harness.inbox.put(LogprobsCommand(request_id="asks", is_wanted=True))
    time.sleep(0.05)
    harness.engine.list_admitted = [
        types.SimpleNamespace(request_id="asks", output_token_ids=[9], prompt_len=5),
        types.SimpleNamespace(request_id="plain", output_token_ids=[9], prompt_len=5),
    ]
    list_events = harness.events(lambda event: isinstance(event, TokenEvent) and event.request_id == "plain")
    assert all(event.is_admitted and event.logprob is None for event in list_events if isinstance(event, TokenEvent))
    harness.engine.queue_steps.put(
        [
            FakeRequestOutput.make(request_id="asks", finished=False, token_id=10, prompt_len=5, logprob=-0.5, top=[]),
            FakeRequestOutput.make(request_id="plain", finished=False, token_id=10, prompt_len=5),
        ]
    )
    list_events = harness.events(lambda event: isinstance(event, TokenEvent) and event.token_id == 10 and event.request_id == "plain")
    map_decoded = {event.request_id: event for event in list_events if isinstance(event, TokenEvent) and event.token_id == 10}
    assert (map_decoded["asks"].logprob, map_decoded["asks"].list_top_logprobs) == (-0.5, [])
    assert map_decoded["plain"].logprob is None


# 3. The service end to end over forked stand-in ranks


ADDED_DIR_ENV = "DEEPINFER_TEST_ADDED_DIR"
PD_IMAGES_ENV = "STAND_IN_PD_IMAGES"
PD_REJECT_ENV = "STAND_IN_PD_REJECT"
ORDER_ENV = "DEEPINFER_TEST_HANDOFF_ORDER"
FAIL_TOKEN_ENV = "DEEPINFER_TEST_FAIL_TOKEN"
MAX_TOP_LOGPROBS_ENV = "DEEPINFER_TEST_MAX_TOP_LOGPROBS"
HANDOFF_QUEUES: dict = {}


def record_added(command: AddCommand) -> None:
    """Save an AddCommand where the test reads it."""
    directory = os.environ.get(ADDED_DIR_ENV)
    if directory:
        (Path(directory) / f"{command.request_id}.pickle").write_bytes(pickle.dumps(command))


def engine_prompt_len(command: AddCommand) -> int:
    """The prompt length DeepInfer counts: each placeholder expanded by its image's size."""
    num_images = len(command.list_image_sizes)
    return len(command.list_token_ids) - num_images + sum(engine_image_tokens(width, height) for width, height in command.list_image_sizes)


def answer_event(command_request_id: str, index: int, num_tokens: int, prompt_len: int, top_logprobs: int | None, **map_fields) -> TokenEvent:
    is_last = index == num_tokens - 1
    return TokenEvent(
        request_id=command_request_id,
        token_id=ANSWER_IDS[index],
        is_finished=is_last,
        finish_reason="FINISHED_LENGTH_CAPPED" if is_last else "",
        prompt_len=prompt_len,
        logprob=None if top_logprobs is None else logprob_of(index),
        list_top_logprobs=None if top_logprobs is None else top_of(index, top_logprobs),
        **map_fields,
    )


def stand_in_rank(config: RankConfig, dp_rank: int, inbox, outbox) -> None:
    """One instance: answer every request with its max_tokens answer tokens, with log probabilities when asked."""
    max_top_logprobs = int(os.environ.get(MAX_TOP_LOGPROBS_ENV, "1024"))
    outbox.put(RankStatus(dp_rank=dp_rank, state="ready", detail="", pd_role=config.pd_role, max_top_logprobs=max_top_logprobs))
    while True:
        command = inbox.get()
        if not isinstance(command, AddCommand):
            continue
        record_added(command)
        outbox.put([PrefillEvent(request_id=command.request_id, cached_tokens=0)])
        fail_token = os.environ.get(FAIL_TOKEN_ENV)
        if fail_token:
            # an ignored request: the engine reports its prompt's last token with a failed end
            outbox.put([TokenEvent(command.request_id, int(fail_token), True, "FINISHED_IGNORED", engine_prompt_len(command))])
            continue
        num_tokens = min(command.map_sampling["max_tokens"], len(ANSWER_IDS))
        top_logprobs = command.map_sampling.get("top_logprobs", 0) if command.is_logprobs else None
        prompt_len = engine_prompt_len(command)
        outbox.put([answer_event(command.request_id, index, num_tokens, prompt_len, top_logprobs) for index in range(num_tokens)])


def stand_in_pd_rank(config: RankConfig, dp_rank: int, inbox, outbox) -> None:
    """P/D: the prompt rank samples the first answer token and hands the request to the completion rank, which
    reports it on admission and decodes the rest; ORDER_ENV says whether the prompt rank's log probabilities of
    the first token reach the service before or after the admission."""
    handoffs = HANDOFF_QUEUES["handoffs"]
    is_prompt = config.pd_role == EngineRank.ROLE_PROMPT
    is_taking_images = is_prompt or os.environ.get(PD_IMAGES_ENV) == "1"
    outbox.put(
        RankStatus(
            dp_rank=dp_rank,
            state="ready",
            detail="",
            pd_role=config.pd_role,
            max_top_logprobs=1024,
            accepts_image_tokens=is_taking_images,
        )
    )
    if is_prompt:
        while True:
            command = inbox.get()
            if not isinstance(command, AddCommand):
                continue
            record_added(command)
            outbox.put([PrefillEvent(request_id=command.request_id, cached_tokens=0)])
            top_logprobs = command.map_sampling.get("top_logprobs", 0) if command.is_logprobs else None
            prompt_len = engine_prompt_len(command)
            handed_off = answer_event(command.request_id, 0, 2, prompt_len, top_logprobs, is_handed_off=True)
            is_after = os.environ.get(ORDER_ENV) == "admitted_first"
            if command.is_logprobs and not is_after:
                outbox.put([handed_off])
            handoffs.put((command.request_id, command.map_sampling["max_tokens"], prompt_len))
            if command.is_logprobs and is_after:
                time.sleep(0.3)
                outbox.put([handed_off])
    set_logprobs = set()
    while True:
        try:
            command = inbox.get(timeout=0.01)
        except queue.Empty:
            command = None
        if isinstance(command, LogprobsCommand):
            if command.is_wanted:
                set_logprobs.add(command.request_id)
            else:
                set_logprobs.discard(command.request_id)
        try:
            request_id, max_tokens, prompt_len = handoffs.get_nowait()
        except queue.Empty:
            continue
        if os.environ.get(PD_REJECT_ENV) == "1":
            # as the completion rank does for a handoff its engine rejects (take_rejected)
            outbox.put([TokenEvent(request_id, None, True, EngineRank.FINISH_ADD_REFUSED, prompt_len, detail="rejected")])
            continue
        num_tokens = min(max_tokens, len(ANSWER_IDS))
        top_logprobs = 2 if request_id in set_logprobs else None
        list_events = [TokenEvent(request_id, ANSWER_IDS[0], num_tokens == 1, "FINISHED_LENGTH_CAPPED" if num_tokens == 1 else "", prompt_len, is_admitted=True)]
        list_events += [answer_event(request_id, index, num_tokens, prompt_len, top_logprobs) for index in range(1, num_tokens)]
        outbox.put(list_events)


def start_backend(monkeypatch: pytest.MonkeyPatch, rank_main, is_pd: bool) -> DeepInferBackend:
    monkeypatch.setattr(EngineRank, "main", staticmethod(rank_main))
    fork_context = multiprocessing.get_context("fork")
    monkeypatch.setattr(deepinfer_backend.multiprocessing, "get_context", lambda method: fork_context)
    HANDOFF_QUEUES["handoffs"] = fork_context.Queue()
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
        eos_token_id=EOS_TOKEN_ID,
        list_thinking_end_ids=[2],
        is_pd=is_pd,
        is_serving_images=True,
    )
    backend.start()
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while not backend.is_ready():
        assert time.monotonic() < deadline, "the stand-in ranks did not report ready"
        time.sleep(0.05)
    return backend


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A started DeepInferBackend over one stand-in instance; its AddCommands are saved under tmp_path."""
    monkeypatch.setenv(ADDED_DIR_ENV, str(tmp_path))
    backend = start_backend(monkeypatch, stand_in_rank, is_pd=False)
    yield backend
    for process in backend._list_processes:
        process.kill()


@pytest.fixture(params=["logprobs_first", "admitted_first"])
def stand_in_pd(request, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A started P/D DeepInferBackend over stand-in prompt and completion ranks, in either order of arrival; the
    completion rank's engine does not take image token ids."""
    monkeypatch.setenv(ADDED_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(ORDER_ENV, request.param)
    monkeypatch.delenv(PD_IMAGES_ENV, raising=False)
    backend = start_backend(monkeypatch, stand_in_pd_rank, is_pd=True)
    yield backend
    for process in backend._list_processes:
        process.kill()


def expected_content(num_tokens: int, top_logprobs: int) -> list[dict]:
    """The protocol's logprobs.content of the stand-in answer."""
    list_content = []
    for index in range(num_tokens):
        list_content.append(
            {
                "token": token_bytes(ANSWER_IDS[index]).decode(),
                "logprob": logprob_of(index),
                "bytes": list(token_bytes(ANSWER_IDS[index])),
                "top_logprobs": [
                    {"token": token_bytes(token_id).decode(), "logprob": logprob, "bytes": list(token_bytes(token_id))}
                    for token_id, logprob in top_of(index, top_logprobs)
                ],
            }
        )
    return list_content


CHAT_BASE = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "disabled"}, "max_tokens": 4}


@pytest.mark.parametrize("top_logprobs", [None, 0, 3, 20])
def test_chat_logprobs_as_deepseek_shapes_them(stand_in: DeepInferBackend, top_logprobs: int | None) -> None:
    body = {**CHAT_BASE, "logprobs": True}
    if top_logprobs is not None:
        body["top_logprobs"] = top_logprobs
    response = make_client(stand_in).post("/v1/chat/completions", json=body)
    assert response.status_code == 200, response.text
    logprobs = response.json()["choices"][0]["logprobs"]
    # the buyer's 4.55 and 4.59: content[] with top_logprobs of the requested length, [] for logprobs alone
    assert logprobs["content"] == expected_content(4, top_logprobs or 0), logprobs


def test_chat_without_logprobs_has_a_null_logprobs(stand_in: DeepInferBackend) -> None:
    response = make_client(stand_in).post("/v1/chat/completions", json=CHAT_BASE)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["logprobs"] is None


def test_chat_stream_carries_each_token_s_logprobs(stand_in: DeepInferBackend) -> None:
    body = {**CHAT_BASE, "logprobs": True, "top_logprobs": 2, "stream": True}
    response = make_client(stand_in).post("/v1/chat/completions", json=body)
    assert response.status_code == 200, response.text
    list_content = []
    for line in response.text.splitlines():
        if line.startswith("data: {"):
            for choice in json.loads(line.removeprefix("data: "))["choices"]:
                list_content += (choice.get("logprobs") or {}).get("content") or []
    assert list_content == expected_content(4, 2)


def test_responses_top_logprobs(stand_in: DeepInferBackend) -> None:
    body = {"model": MODEL, "input": "hi", "top_logprobs": 2, "max_output_tokens": 4, "reasoning": {"effort": "none"}}
    response = make_client(stand_in).post("/v1/responses", json=body)
    assert response.status_code == 200, response.text
    document = response.json()
    message = next(item for item in document["output"] if item["type"] == "message")
    logprobs = message["content"][0]["logprobs"]
    assert [entry["logprob"] for entry in logprobs] == [logprob_of(index) for index in range(4)], logprobs
    assert all(len(entry["top_logprobs"]) == 2 for entry in logprobs)
    assert document["top_logprobs"] == 2


@pytest.mark.parametrize("is_logprobs", [True, False], ids=["logprobs", "plain"])
def test_pd_joins_the_first_token_s_log_probabilities(stand_in_pd: DeepInferBackend, is_logprobs: bool) -> None:
    body = {**CHAT_BASE, "max_tokens": 4}
    if is_logprobs:
        body.update(logprobs=True, top_logprobs=2)
    response = make_client(stand_in_pd).post("/v1/chat/completions", json=body)
    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    assert choice["message"]["content"] == b"".join(token_bytes(token_id) for token_id in ANSWER_IDS[:4]).decode()
    if is_logprobs:
        assert choice["logprobs"]["content"] == expected_content(4, 2)
    else:
        assert choice["logprobs"] is None


def test_a_failed_end_sends_no_token(stand_in: DeepInferBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    leaked_id = TOKENIZER.encode(" LEAKED")[0]
    monkeypatch.setenv(FAIL_TOKEN_ENV, str(leaked_id))
    for process in stand_in._list_processes:
        process.kill()
    # the stand-in reads the variable when forked: restart it
    backend = start_backend(monkeypatch, stand_in_rank, is_pd=False)
    try:
        response = make_client(backend).post("/v1/chat/completions", json={**CHAT_BASE, "stream": True})
        assert "LEAKED" not in response.text, response.text
        assert "[DONE]" not in response.text
    except Exception as error:
        # the stream is cut when the engine fails a request; the client may see that as a transport error
        assert "LEAKED" not in str(error)
    finally:
        for process in backend._list_processes:
            process.kill()


def resolve_images(list_urls: list[str]):
    """The recipe's own resolution of image URLs: the ImageInfo the backend receives."""
    resolver = ImageResolver(ReqwestImageFetcher(), OpenCvImagePreprocessor())
    return resolver.resolve([DataUrlImageSource(url) for url in list_urls], ImageQuota())


IMAGE_SIZES = [(32, 32), (2000, 700), (640, 480), (300, 2400)]


def test_images_reach_the_engine_in_prompt_order_with_deepseek_s_token_counts(stand_in: DeepInferBackend, tmp_path: Path) -> None:
    check_images_reach_the_engine(stand_in, tmp_path)


@pytest.fixture
def stand_in_pd_images(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A started P/D DeepInferBackend whose completion rank reports that its engine takes image token ids."""
    monkeypatch.setenv(ADDED_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(ORDER_ENV, "logprobs_first")
    monkeypatch.setenv(PD_IMAGES_ENV, "1")
    backend = start_backend(monkeypatch, stand_in_pd_rank, is_pd=True)
    yield backend
    for process in backend._list_processes:
        process.kill()


def test_pd_serves_images_when_the_completion_engine_takes_them(stand_in_pd_images: DeepInferBackend, tmp_path: Path) -> None:
    """Under P/D, with every completion rank taking image token ids, images reach the prompt rank as outside P/D
    (cand3b, 2P+6D: PDF 2.12 31/31)."""
    assert stand_in_pd_images.serves_images()
    check_images_reach_the_engine(stand_in_pd_images, tmp_path)


def test_an_image_before_the_ranks_report_is_a_503(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under P/D, until the completion ranks report whether they take image token ids, images are not yet served; the
    request gets the 503 every request gets while the model starts, not the 400 of a deployment without images."""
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
        eos_token_id=EOS_TOKEN_ID,
        list_thinking_end_ids=[2],
        is_pd=True,
        is_serving_images=True,
    )
    assert not backend.is_ready() and not backend.serves_images()
    content = [{"type": "text", "text": "What?"}, {"type": "image_url", "image_url": {"url": data_url(64, 64)}}]
    response = make_client(backend).post("/v1/chat/completions", json={**CHAT_BASE, "messages": [{"role": "user", "content": content}]})
    assert response.status_code == 503, response.text
    assert make_client(backend).post("/v1/chat/completions", json=CHAT_BASE).status_code == 503


@pytest.mark.parametrize("is_logprobs", [False, True], ids=["plain", "logprobs"])
@pytest.mark.parametrize("is_stream", [False, True], ids=["body", "stream"])
def test_a_rejected_handoff_is_a_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, is_stream: bool, is_logprobs: bool
) -> None:
    """What a client sees when the completion rank rejects the handoff: the prompt rank had taken the request, so a
    stream has sent its headers and first frames, and ends with an error chunk and [DONE]; a body, which sends nothing
    before its end, gets a 500. A rejection is deterministic (the completion rank's add_request refusing the same
    request), so it is no 503 a client would retry. Either way it comes at once."""
    monkeypatch.setenv(ADDED_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(ORDER_ENV, "logprobs_first")
    monkeypatch.setenv(PD_REJECT_ENV, "1")
    backend = start_backend(monkeypatch, stand_in_pd_rank, is_pd=True)
    try:
        client = make_client(backend)
        map_logprobs = {"logprobs": True, "top_logprobs": 2} if is_logprobs else {}
        start = time.monotonic()
        response = client.post("/v1/chat/completions", json={**CHAT_BASE, "stream": is_stream, **map_logprobs})
        if is_stream:
            assert response.status_code == 200, response.text
            list_data = [block.removeprefix("data: ") for block in response.text.split("\n\n") if block.startswith("data: ")]
            assert json.loads(list_data[-2])["error"]["type"] == "api_error"
            assert list_data[-1] == "[DONE]"
            # the role chunk only: no token was sent
            assert not re.search(r'"content":"[^"]', response.text)
        else:
            assert response.status_code == 500, response.text
            assert response.json()["error"]["type"] == "api_error"
        # the prompt rank's log probabilities wait for no admitted token: the end is released at once
        assert time.monotonic() - start < DeepInferBackend.HANDOFF_LOGPROBS_TIMEOUT_SECONDS / 3
    finally:
        for process in backend._list_processes:
            process.kill()


def test_pd_refuses_images_before_any_fetch(stand_in_pd: DeepInferBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under P/D with a completion engine that does not take image token ids (before DeepInfer 59c22ea), the engine
    drops a handed-off vision prompt and its rank fails (8xB300 3P+5D, 2 December 2026): the service refuses pictures
    with a 400, as DeepSeek's code refuses what its engine cannot serve."""
    from deepinfer_server import service as service_module

    def resolve_nothing(*args, **map_kwargs):
        raise AssertionError("an image was resolved under P/D")

    monkeypatch.setattr(service_module, "ImageResolver", resolve_nothing)
    content = [{"type": "text", "text": "What?"}, {"type": "image_url", "image_url": {"url": data_url(64, 64)}}]
    body = {**CHAT_BASE, "messages": [{"role": "user", "content": content}]}
    response = make_client(stand_in_pd).post("/v1/chat/completions", json=body, headers={"x-request-id": "req-pd-image"})
    assert response.status_code == 400, response.text
    assert "image" in response.json()["error"]["message"].lower()
    assert not (tmp_path / "req-pd-image.pickle").exists()
    assert make_client(stand_in_pd).post("/v1/chat/completions", json=CHAT_BASE).status_code == 200


def check_images_reach_the_engine(backend: DeepInferBackend, tmp_path: Path) -> None:
    """Four images of one request reach the rank that prefills, in prompt order, as the recipe resolved them."""
    list_urls = [data_url(width, height) for width, height in IMAGE_SIZES]
    content = [{"type": "text", "text": "Describe these."}] + [{"type": "image_url", "image_url": {"url": url}} for url in list_urls]
    body = {**CHAT_BASE, "messages": [{"role": "user", "content": content}]}
    response = make_client(backend).post("/v1/chat/completions", json=body, headers={"x-request-id": "req-images"})
    assert response.status_code == 200, response.text
    command = pickle.loads((tmp_path / "req-images.pickle").read_bytes())
    multimodal = resolve_images(list_urls)
    assert list(command.list_image_sizes) == [(image.width, image.height) for image in multimodal.images]
    assert list(command.list_image_bytes) == [image.data for image in multimodal.images]
    assert all(data[:4] == b"RIFF" and data[8:12] == b"WEBP" for data in command.list_image_bytes)
    assert command.list_token_ids.count(IMAGE_SPECIAL_TOKEN_ID) == len(IMAGE_SIZES)
    usage = response.json()["usage"]
    # the recipe's count is DeepSeek's encoder's; the engine expands the placeholders to the same total
    assert usage["prompt_tokens"] == len(command.list_token_ids) + multimodal.image_token_adjustment()
    assert usage["prompt_tokens"] == engine_prompt_len(command)


def test_responses_and_messages_images_reach_the_engine(stand_in: DeepInferBackend, tmp_path: Path) -> None:
    url = data_url(640, 480)
    image = resolve_images([url]).images[0]
    bodies = {
        "/v1/responses": {
            "model": MODEL,
            "max_output_tokens": 4,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "What?"}, {"type": "input_image", "image_url": url}]}],
        },
        "/v1/messages": {
            "model": MODEL,
            "max_tokens": 4,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": url.split(",", 1)[1]}},
                        {"type": "text", "text": "What?"},
                    ],
                }
            ],
        },
    }
    for path, body in bodies.items():
        request_id = "req" + path.replace("/", "-")
        response = make_client(stand_in).post(path, json=body, headers={"x-request-id": request_id})
        assert response.status_code == 200, (path, response.text)
        command = pickle.loads((tmp_path / f"{request_id}.pickle").read_bytes())
        assert list(command.list_image_sizes) == [(image.width, image.height)], path
        assert list(command.list_image_bytes) == [image.data], path


def test_logprobs_refused_where_a_rank_returns_too_few_alternatives(monkeypatch: pytest.MonkeyPatch) -> None:
    # a sampler built with DEEPINFER_MAX_TOP_LOGPROBS below DeepSeek's 20 would refuse top_logprobs 20 at add
    monkeypatch.setenv(MAX_TOP_LOGPROBS_ENV, "8")
    backend = start_backend(monkeypatch, stand_in_rank, is_pd=False)
    try:
        response = make_client(backend).post("/v1/chat/completions", json={**CHAT_BASE, "logprobs": True, "top_logprobs": 3})
        assert response.status_code == 400, response.text
        assert response.json()["error"]["param"] == "top_logprobs"
        assert make_client(backend).post("/v1/chat/completions", json=CHAT_BASE).status_code == 200
    finally:
        for process in backend._list_processes:
            process.kill()


def test_rank_fails_one_request_when_the_engine_raises_while_adding_it_and_keeps_running(run_rank) -> None:
    """12-08 01:34Z: a prefix-cache load raised inside add_request and the prompt rank exited, failing every request on it.

    Any exception but ValueError now ends that request as ENGINE_ABORTED; the rank goes on with the next one.
    """
    harness = run_rank()
    add_request = harness.engine.add_request

    def failing_add_request(user_id, request_id, *args, **kwargs):
        if request_id == "r1":
            raise RuntimeError("staging buffer has no free block slot for a load")
        return add_request(user_id, request_id, *args, **kwargs)

    harness.engine.add_request = failing_add_request
    harness.inbox.put(add_command("r1"))
    harness.inbox.put(add_command("r2"))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "r2")
    list_events = harness.events(lambda event: isinstance(event, TokenEvent) and event.request_id == "r1")
    end = next(event for event in list_events if isinstance(event, TokenEvent) and event.request_id == "r1")
    assert (end.is_finished, end.finish_reason, end.token_id) == (True, EngineRank.FINISH_ENGINE_ABORTED, None)
    assert "staging buffer" in end.detail
    assert harness.thread.is_alive()


def test_rank_keeps_running_when_an_abort_fails(run_rank) -> None:
    """12-08 02:45Z: the engine raised inside abort_request and the prompt rank exited; now the failed abort is logged."""
    harness = run_rank()

    def failing_abort(request_id):
        raise RuntimeError("block is not allocated")

    harness.inbox.put(add_command("r1"))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "r1")
    harness.engine.abort_request = failing_abort
    harness.inbox.put(AbortCommand(request_id="r1"))
    harness.inbox.put(add_command("r2"))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "r2")
    assert harness.thread.is_alive()


def test_prompt_rank_takes_an_abort_that_follows_its_add_through_the_intake_queue(run_rank) -> None:
    """A request cancelled while its add still sits in the intake queue (the shape of the 12-08 02:45Z crash, where the
    engine's abort then raised). With the prompt feeder (F2, catch5) a request aborted while held never reaches the
    engine; if its add was already fed, the engine aborts it. Either way it ends once, and an abort of a request the
    rank never saw is dropped. A failing engine abort of a fed request does not end the rank."""
    harness = run_rank(role=EngineRank.ROLE_PROMPT)
    harness.inbox.put(AbortCommand(request_id="ghost"))
    harness.inbox.put(add_command("r1"))
    harness.inbox.put(AbortCommand(request_id="r1"))
    harness.inbox.put(add_command("r0"))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "r0")
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        time.sleep(0.01)
    is_fed = any(isinstance(e, PrefillEvent) and e.request_id == "r1" for e in harness.list_events)
    assert harness.engine.list_aborted == (["r1"] if is_fed else [])
    assert "ghost" not in harness.engine.list_aborted

    def failing_abort(request_id):
        raise RuntimeError("block is not allocated")

    harness.inbox.put(add_command("r2"))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "r2")  # r2 is in the engine
    harness.engine.abort_request = failing_abort
    harness.inbox.put(AbortCommand(request_id="r2"))
    harness.inbox.put(add_command("r3"))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "r3")
    assert harness.thread.is_alive()


def test_rank_ends_one_request_whose_output_it_cannot_report_and_keeps_running(run_rank) -> None:
    harness = run_rank()
    harness.inbox.put(add_command("r1"))
    harness.inbox.put(add_command("r2"))
    harness.events(lambda event: isinstance(event, PrefillEvent) and event.request_id == "r2")
    broken = FakeRequestOutput.make(request_id="r1", token_id=5, prompt_len=5)  # no "finished": the getter raises
    good = FakeRequestOutput.make(request_id="r2", finished=True, finish_reason="stop", token_id=6, prompt_len=5, logprob=0.0, top=[])
    harness.engine.queue_steps.put([broken, good])
    list_events = harness.events(
        lambda event: isinstance(event, TokenEvent) and event.request_id == "r1" and event.is_finished
    )
    end = next(event for event in list_events if isinstance(event, TokenEvent) and event.request_id == "r1")
    assert end.finish_reason == EngineRank.FINISH_ENGINE_ABORTED
    assert "r1" in harness.engine.list_aborted
    harness.events(lambda event: isinstance(event, TokenEvent) and event.request_id == "r2" and event.is_finished)
    assert harness.thread.is_alive()
