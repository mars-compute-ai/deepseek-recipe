"""F2 (12-08): a prompt rank reads its inbox at once (intake thread) but gives the engine at most PROMPT_WAITING_CAP
waiting requests; the rest wait in order in the rank's PromptFeeder. An abort of a held request drops it there.

The loop tests run the real EngineRank._run against a fake engine (no GPU): `_config.create_llm` and the few deepinfer
imports the loop makes are stubbed.
"""
import pickle
import queue
import sys
import threading
import time
import types
from array import array
from dataclasses import replace

import pytest

from deepinfer_server.engine_rank import (
    AbortCommand, AddCommand, EngineRank, FrontEvents, FrontRequestId, PrefillEvent, PromptFeeder, RankConfig, TokenEvent
)


def add(request_id: str, num_tokens: int = 10) -> AddCommand:
    return AddCommand(request_id=request_id, list_token_ids=[5] * num_tokens, map_sampling={})


# ---- the feeder alone


def test_feeder_keeps_order_and_the_cap() -> None:
    feeder = PromptFeeder(cap=4, max_add_tokens=1 << 20)
    for index in range(10):
        feeder.hold(add(str(index)))
    assert [c.request_id for c in feeder.take(num_waiting=0)] == ["0", "1", "2", "3"]
    assert feeder.take(num_waiting=4) == []
    assert [c.request_id for c in feeder.take(num_waiting=2)] == ["4", "5"]
    assert len(feeder) == 4


def test_feeder_token_budget_takes_at_least_one_and_keeps_the_crossing_one() -> None:
    feeder = PromptFeeder(cap=64, max_add_tokens=1 << 20)
    for index in range(30):
        feeder.hold(add(str(index), 110_000))
    assert len(feeder.take(num_waiting=0)) == 10  # 9 x 110k < 1M, the 10th crosses and is kept
    huge = PromptFeeder(cap=64, max_add_tokens=1 << 20)
    huge.hold(add("big", (1 << 20) + 5))
    huge.hold(add("next", 10))
    assert [c.request_id for c in huge.take(num_waiting=0)] == ["big"]


def test_feeder_drop_removes_only_a_held_request() -> None:
    feeder = PromptFeeder(cap=64, max_add_tokens=1 << 20)
    for index in range(3):
        feeder.hold(add(str(index)))
    assert feeder.drop("1") is True
    assert feeder.drop("1") is False
    assert feeder.drop("never") is False
    assert [c.request_id for c in feeder.take(num_waiting=0)] == ["0", "2"]


# ---- the real rank loop over a fake engine


class FakeScheduler:
    def __init__(self) -> None:
        self.waiting = []
        self.max_waiting = 0


class FakeSeq:
    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self.cached_hit_tokens = 0


class FakeEngine:
    """Prefills at most `per_step` waiting requests per step (oldest first) and finishes each with one token."""

    multi_modal_processor = None

    def __init__(self, per_step: int) -> None:
        self.scheduler = FakeScheduler()
        self.per_step = per_step
        self.list_added = []
        self.list_aborted = []
        self.num_steps = 0
        self.is_parked = False

    def add_request(self, user_id, request_id, sampling_params, prompt_token_ids, multi_modal_data, extra):
        self.list_added.append(request_id)
        self.scheduler.waiting.append(FakeSeq(request_id))
        self.scheduler.max_waiting = max(self.scheduler.max_waiting, len(self.scheduler.waiting))
        return self.scheduler.waiting[-1]

    def abort_request(self, request_id):
        self.list_aborted.append(request_id)
        self.scheduler.waiting = [s for s in self.scheduler.waiting if s.request_id != request_id]

    def step(self):
        while self.is_parked:  # the test is over: the rank thread idles instead of spinning through later tests
            time.sleep(0.5)
        self.num_steps += 1
        done, self.scheduler.waiting = self.scheduler.waiting[: self.per_step], self.scheduler.waiting[self.per_step :]
        time.sleep(0.002)
        return [s.request_id for s in done]


class FakeRequestOutput:
    get_request_id = staticmethod(lambda pointer: pointer)
    get_finished = staticmethod(lambda pointer: True)
    get_token_id = staticmethod(lambda pointer: 7)


@pytest.fixture
def stubs(monkeypatch: pytest.MonkeyPatch):
    """Stand-ins for the modules _run imports, and a fake engine it builds."""
    holder = {}
    list_engines = []

    def create_llm(*args, **kwargs):
        return types.SimpleNamespace(llm_engine=holder["engine"])

    monkeypatch.setitem(sys.modules, "_config", types.SimpleNamespace(create_llm=create_llm, setup_common_env=lambda **kw: None))
    monkeypatch.setitem(sys.modules, "numpy", __import__("numpy"))
    deepinfer = types.ModuleType("deepinfer")
    envs = types.SimpleNamespace(DEEPINFER_MAX_TOP_LOGPROBS=20)
    deepinfer.envs = envs
    monkeypatch.setitem(sys.modules, "deepinfer", deepinfer)
    monkeypatch.setitem(sys.modules, "deepinfer.envs", envs)
    monkeypatch.setitem(sys.modules, "deepinfer._C", types.ModuleType("deepinfer._C"))
    monkeypatch.setitem(sys.modules, "deepinfer._C.engine", types.SimpleNamespace(RequestOutput=FakeRequestOutput))
    monkeypatch.setitem(sys.modules, "deepinfer.sampling_params", types.SimpleNamespace(SamplingParams=lambda **kw: kw))
    holder["engines"] = list_engines
    yield holder
    for engine in list_engines:
        engine.is_parked = True


def run_rank(stubs, monkeypatch, commands, *, intake: bool, per_step: int, cap: int | None = None, settle_s: float = 1.5,
             engine_cls=None, is_fronted: bool = False):
    """Start the real loop on a prompt rank, put the commands, let it run, and return (engine, events)."""
    monkeypatch.setenv("DEEPINFER_RANK_INTAKE", "1" if intake else "0")
    if cap is not None:
        monkeypatch.setenv("DEEPINFER_PROMPT_WAITING_CAP", str(cap))
    engine = (engine_cls or FakeEngine)(per_step)
    stubs["engine"] = engine
    stubs["engines"].append(engine)
    inbox, outbox = queue.Queue(), queue.Queue()
    for command in commands:
        inbox.put(command)
    rank = EngineRank(
        config=RankConfig(deepinfer_root="/nonexistent", model_path="/nonexistent", dp_size=1, max_model_len=1024,
                          max_num_seqs=4, max_num_batched_tokens=512, gpu_memory_utilization=0.5,
                          pd_role=EngineRank.ROLE_PROMPT, is_fronted=is_fronted),
        dp_rank=0, inbox=inbox, outbox=outbox)
    monkeypatch.setattr(rank, "_token_event", lambda *a, **k: TokenEvent(request_id=a[2], token_id=7, is_finished=True,
                                                                         finish_reason="stop", prompt_len=1))
    threading.Thread(target=rank._run, daemon=True).start()
    time.sleep(settle_s)
    events = []
    while not outbox.empty():
        item = outbox.get()
        events.extend(item if isinstance(item, list) else [item])
    return engine, events


@pytest.mark.parametrize("intake", [True, False], ids=["intake", "no-intake"])
def test_loop_adds_every_request_in_order(stubs, monkeypatch, intake: bool) -> None:
    commands = [add(f"r{index}") for index in range(300)]
    engine, events = run_rank(stubs, monkeypatch, commands, intake=intake, per_step=8)
    assert engine.list_added == [c.request_id for c in commands]
    prefilled = [e.request_id for e in events if isinstance(e, PrefillEvent)]
    assert prefilled == [c.request_id for c in commands]


def test_loop_sorts_its_events_by_front(stubs, monkeypatch) -> None:
    """What the real loop reports reaches each front whole and in order, and the service's own requests apart."""
    list_ids = [f"warmup-{index}" if index % 4 == 3 else FrontRequestId.of(index % 4, index, "r") for index in range(200)]
    commands = [replace(add(request_id), list_token_ids=array("i", [index, 2, 3])) for index, request_id in enumerate(list_ids)]
    engine, events = run_rank(stubs, monkeypatch, commands, intake=True, per_step=8, is_fronted=True)
    assert engine.list_added == list_ids
    map_seen = {None: [event for event in events if isinstance(event, (PrefillEvent, TokenEvent))], 0: [], 1: [], 2: []}
    for event in events:
        if isinstance(event, FrontEvents):
            for serial, payload in event.map_payloads.items():
                map_seen[serial].extend(pickle.loads(payload))
    for serial, list_seen in map_seen.items():
        list_own = [request_id for request_id in list_ids if FrontRequestId.serial(request_id) == serial]
        assert [event.request_id for event in list_seen if isinstance(event, PrefillEvent)] == list_own
        assert [event.request_id for event in list_seen if isinstance(event, TokenEvent)] == list_own


def test_loop_with_intake_never_lets_more_than_the_cap_wait_in_the_engine(stubs, monkeypatch) -> None:
    commands = [add(f"r{index}") for index in range(500)]
    engine, _ = run_rank(stubs, monkeypatch, commands, intake=True, per_step=4, cap=64, settle_s=3.0)
    assert len(engine.list_added) == 500
    assert engine.scheduler.max_waiting <= 64


class HoldingEngine(FakeEngine):
    """catch7: like a prompt engine with DEEPINFER_PREFIX_HOLD_LOADING=1, it keeps each added request out of its waiting
    queue for a step (its prefix "loads") and reports the held ones through num_waiting_prompts."""

    def __init__(self, per_step: int) -> None:
        super().__init__(per_step)
        self.list_held = []
        self.max_total = 0

    def num_waiting_prompts(self) -> int:
        return len(self.scheduler.waiting) + len(self.list_held)

    def add_request(self, user_id, request_id, sampling_params, prompt_token_ids, multi_modal_data, extra):
        self.list_added.append(request_id)
        seq = FakeSeq(request_id)
        self.list_held.append(seq)
        self.max_total = max(self.max_total, self.num_waiting_prompts())
        return seq

    def step(self):
        self.scheduler.waiting.extend(self.list_held)  # the loads ended
        self.list_held = []
        return super().step()


def test_loop_counts_held_loading_requests_against_the_cap(stubs, monkeypatch) -> None:
    commands = [add(f"r{index}") for index in range(500)]
    engine, events = run_rank(stubs, monkeypatch, commands, intake=True, per_step=4, cap=64, settle_s=3.0, engine_cls=HoldingEngine)
    assert len(engine.list_added) == 500
    assert engine.max_total <= 64  # waiting + held: the held ones are counted, not invisible to the cap
    assert [e.request_id for e in events if isinstance(e, PrefillEvent)] == [c.request_id for c in commands]


def test_loop_without_the_cap_gives_the_engine_the_whole_burst(stubs, monkeypatch) -> None:
    """The control: DEEPINFER_PROMPT_WAITING_CAP=0 is the 05:00Z intake behaviour (the whole burst in the engine)."""
    commands = [add(f"r{index}") for index in range(500)]
    engine, _ = run_rank(stubs, monkeypatch, commands, intake=True, per_step=1, cap=0, settle_s=1.5)
    assert engine.scheduler.max_waiting > 64


def test_loop_abort_of_a_held_request_never_reaches_the_engine(stubs, monkeypatch) -> None:
    commands = [add(f"r{index}") for index in range(200)] + [AbortCommand(request_id="r150"), AbortCommand(request_id="r199")]
    engine, events = run_rank(stubs, monkeypatch, commands, intake=True, per_step=1, cap=64, settle_s=3.0)
    assert "r150" not in engine.list_added and "r199" not in engine.list_added
    assert engine.list_aborted == []  # nothing to free: they were only held
    assert len(engine.list_added) == 198
    assert not any(getattr(e, "request_id", None) in ("r150", "r199") for e in events)


@pytest.mark.parametrize("intake", [True, False], ids=["intake", "no-intake"])
def test_loop_abort_right_after_its_add_in_one_batch_is_not_lost(stubs, monkeypatch, intake: bool) -> None:
    """An abort that follows its add in the same batch: held (intake) it is dropped; added (no intake) it is aborted."""
    commands = [add("a"), AbortCommand(request_id="a"), add("b")]
    engine, events = run_rank(stubs, monkeypatch, commands, intake=intake, per_step=0, settle_s=1.0)
    if intake:
        assert engine.list_added == ["b"] and engine.list_aborted == []
    else:
        assert engine.list_added == ["a", "b"] and engine.list_aborted == ["a"]
    assert [s.request_id for s in engine.scheduler.waiting] == ["b"]
