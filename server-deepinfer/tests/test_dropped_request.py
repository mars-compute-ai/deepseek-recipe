"""A request the engine drops at add_request (it returns None, e.g. for a token outside the vocabulary) is ended at
once instead of waiting forever (7bcd0fdc saw func.py hang on manifold on a logit_bias past the vocabulary)."""

import queue
import sys
import threading
import time
import types
import pytest
from deepinfer_server.engine_rank import AddCommand
from deepinfer_server.engine_rank import EngineRank
from deepinfer_server.engine_rank import PrefillEvent
from deepinfer_server.engine_rank import RankConfig
from deepinfer_server.engine_rank import RankStatus
from deepinfer_server.engine_rank import TokenEvent

TIMEOUT_SECONDS = 5
BAD_TOKEN = -1


class FakeEngine:
    """Drops prompts holding BAD_TOKEN as DeepInfer's LLMEngine.add_request does; keeps the rest without stepping them."""

    multi_modal_processor = None

    def __init__(self) -> None:
        self.list_kept: list[str] = []

    def add_request(self, *, request_id, prompt_token_ids, **_kwargs):
        if (prompt_token_ids == BAD_TOKEN).any():
            return None
        self.list_kept.append(request_id)
        return types.SimpleNamespace(request_id=request_id, cached_hit_tokens=0)

    def step(self):
        time.sleep(0.001)
        return []

    def abort_request(self, request_id) -> None:
        pass

    def take_admitted(self):
        return []


@pytest.fixture
def rank(monkeypatch: pytest.MonkeyPatch):
    engine = FakeEngine()
    module_config = types.ModuleType("_config")
    module_config.setup_common_env = lambda **_kwargs: None
    module_config.create_llm = lambda *_args, **_kwargs: types.SimpleNamespace(llm_engine=engine)
    module_engine = types.ModuleType("deepinfer._C.engine")
    module_engine.RequestOutput = object
    module_sampling = types.ModuleType("deepinfer.sampling_params")
    module_sampling.SamplingParams = lambda **kwargs: kwargs
    for name, module in [("_config", module_config), ("deepinfer", types.ModuleType("deepinfer")),
                         ("deepinfer._C", types.ModuleType("deepinfer._C")), ("deepinfer._C.engine", module_engine),
                         ("deepinfer.sampling_params", module_sampling)]:
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("DEVICE_OFFSET", "0")
    inbox: queue.Queue = queue.Queue()
    outbox: queue.Queue = queue.Queue()
    config = RankConfig(deepinfer_root="/nonexistent", model_path="/nonexistent", dp_size=1, max_model_len=64,
                        max_num_seqs=4, max_num_batched_tokens=64, gpu_memory_utilization=0.5)
    threading.Thread(target=EngineRank(config=config, dp_rank=0, inbox=inbox, outbox=outbox)._run, daemon=True).start()
    assert isinstance(outbox.get(timeout=TIMEOUT_SECONDS), RankStatus)
    return engine, inbox, outbox


def events_for(outbox: queue.Queue, request_id: str) -> list:
    list_events = []
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        try:
            message = outbox.get(timeout=0.1)
        except queue.Empty:
            continue
        list_events.extend(e for e in message if e.request_id == request_id)
        if any(isinstance(e, TokenEvent) and e.is_finished for e in list_events):
            break
    return list_events


def test_dropped_request_is_ended(rank) -> None:
    _engine, inbox, outbox = rank
    inbox.put(AddCommand(request_id="bad", list_token_ids=[5, BAD_TOKEN, 6], map_sampling={"max_tokens": 4}))
    list_events = events_for(outbox, "bad")
    assert isinstance(list_events[0], PrefillEvent)
    end = list_events[-1]
    assert isinstance(end, TokenEvent) and end.is_finished and end.token_id is None
    assert end.finish_reason == EngineRank.FINISH_DROPPED == "FINISHED_IGNORED"


def test_kept_request_is_not_ended(rank) -> None:
    engine, inbox, outbox = rank
    inbox.put(AddCommand(request_id="good", list_token_ids=[5, 6], map_sampling={"max_tokens": 4}))
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while not engine.list_kept:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    list_events = outbox.get(timeout=TIMEOUT_SECONDS)
    assert [type(e) for e in list_events] == [PrefillEvent]
    time.sleep(0.1)
    assert outbox.empty()
