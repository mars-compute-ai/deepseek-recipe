"""The rank's intake thread: commands reach the step loop as fast as the service sends them, in order.

Before the intake thread, the loop read a spawn-context multiprocessing queue with get_nowait between steps. A long
prompt's AddCommand is about half a megabyte, so the reader often found the queue empty while the service's feeder was
still writing the next one, and took in about one command per step: a burst of long prompts queued before the engine.
"""
import multiprocessing
import queue
import time

import pytest

from deepinfer_server.engine_rank import AddCommand, EngineRank, RankConfig


@pytest.fixture(autouse=True)
def intake_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The intake thread is off by default since 12-08; these tests are about it."""
    monkeypatch.setenv("DEEPINFER_RANK_INTAKE", "1")


def test_intake_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without DEEPINFER_RANK_INTAKE=1 the loop reads the inbox itself, as 2a0b1ca does (no thread, no token budget)."""
    monkeypatch.delenv("DEEPINFER_RANK_INTAKE")
    rank = make_rank(multiprocessing.get_context("spawn").Queue())
    rank._start_intake()
    assert rank._intake is None


def make_rank(inbox) -> EngineRank:
    config = RankConfig(
        deepinfer_root="/nonexistent",
        model_path="/nonexistent",
        dp_size=1,
        max_model_len=1024,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.5,
        pd_role=EngineRank.ROLE_PROMPT,
    )
    return EngineRank(config=config, dp_rank=0, inbox=inbox, outbox=queue.Queue())


def drain_loop(rank: EngineRank, num_commands: int, step_seconds: float, use_intake: bool) -> tuple[float, list[int], list]:
    """Drain like the rank loop: take what is waiting, then 'step'; the time from the first command to the last."""
    if use_intake:
        rank._start_intake()
    list_per_step, list_got = [], []
    start = None
    deadline = time.monotonic() + 60
    while len(list_got) < num_commands:
        assert time.monotonic() < deadline, len(list_got)
        list_commands = rank._drain_inbox(EngineRank.PROMPT_ADD_TOKENS_PER_STEP)
        if list_commands and start is None:
            start = time.monotonic()
        list_got.extend(list_commands)
        if list_commands:
            list_per_step.append(len(list_commands))
        time.sleep(step_seconds)
    return time.monotonic() - start, list_per_step, list_got


def produce(inbox, num_commands: int) -> None:
    """The service's side: put the commands, as the service process does (its feeder thread writes them)."""
    for index in range(num_commands):
        inbox.put(AddCommand(request_id=str(index), list_token_ids=list(range(110_000)), map_sampling={}))
    inbox.close()
    inbox.join_thread()


def test_long_prompt_burst_is_not_paced_by_steps() -> None:
    """40 commands of 110k token ids from another process, against 0.2 s steps: a step takes in all that arrived."""
    context = multiprocessing.get_context("spawn")
    inbox = context.Queue()
    rank = make_rank(inbox)
    num_commands, step_seconds = 40, 0.2
    producer = multiprocessing.get_context("fork").Process(target=produce, args=(inbox, num_commands))
    producer.start()
    try:
        seconds, list_per_step, list_got = drain_loop(rank, num_commands, step_seconds, use_intake=True)
    finally:
        producer.join(timeout=30)
    assert [command.request_id for command in list_got] == [str(index) for index in range(num_commands)]  # order kept
    # the old loop took in about one command per step here (5 per second); the thread takes in what has arrived
    assert num_commands / max(seconds, 1e-6) > 2 / step_seconds, (seconds, list_per_step)
    assert max(list_per_step) >= 4, list_per_step


def test_prompt_rank_take_stops_at_its_token_budget() -> None:
    """A prompt rank's step takes adds until they hold PROMPT_ADD_TOKENS_PER_STEP prompt tokens; other commands are free."""
    inbox = queue.Queue()
    rank = make_rank(inbox)
    rank._start_intake()
    budget = EngineRank.PROMPT_ADD_TOKENS_PER_STEP
    size = budget // 4 + 1  # four of these cross the budget
    for index in range(10):
        inbox.put(AddCommand(request_id=str(index), list_token_ids=[0] * size, map_sampling={}))
    deadline = time.monotonic() + 5
    while rank._intake.qsize() < 10:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert [c.request_id for c in rank._drain_inbox(budget)] == ["0", "1", "2", "3"]
    assert [c.request_id for c in rank._drain_inbox(budget)] == ["4", "5", "6", "7"]
    assert [c.request_id for c in rank._drain_inbox(budget)] == ["8", "9"]
    # one prompt over the budget still goes in, alone
    inbox.put(AddCommand(request_id="big", list_token_ids=[0] * (budget + 1), map_sampling={}))
    inbox.put(AddCommand(request_id="next", list_token_ids=[0], map_sampling={}))
    while rank._intake.qsize() < 2:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert [c.request_id for c in rank._drain_inbox(budget)] == ["big"]
    assert [c.request_id for c in rank._drain_inbox(budget)] == ["next"]
    # completion ranks (no budget) take up to COMMAND_BATCH_MAX of anything
    for index in range(EngineRank.COMMAND_BATCH_MAX + 3):
        inbox.put(index)
    while rank._intake.qsize() < EngineRank.COMMAND_BATCH_MAX + 3:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert rank._drain_inbox() == list(range(EngineRank.COMMAND_BATCH_MAX))
    assert rank._drain_inbox() == list(range(EngineRank.COMMAND_BATCH_MAX, EngineRank.COMMAND_BATCH_MAX + 3))


def test_inbox_failure_fails_the_loop() -> None:
    """A rank whose inbox breaks raises in its loop rather than waiting forever for commands."""

    class BrokenInbox:
        def get(self):
            raise OSError("pipe closed")

    rank = make_rank(BrokenInbox())
    rank._start_intake()
    deadline = time.monotonic() + 5
    while True:
        try:
            rank._drain_inbox()
        except RuntimeError as error:
            assert "inbox failed" in str(error)
            break
        assert time.monotonic() < deadline
        time.sleep(0.01)
