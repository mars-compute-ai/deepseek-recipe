"""catch6 (12-08, TTFT): DEEPINFER_SERVER_{ROLE}_MAX_NUM_BATCHED_TOKENS sets one role's prefill step budget; the other
role keeps --max-num-batched-tokens. Runs the real EngineRank._run up to create_llm with the stubs of test_prompt_feeder.
"""
import queue
import sys
import threading
import time
import types

import pytest

from deepinfer_server.engine_rank import EngineRank, RankConfig
from test_prompt_feeder import FakeEngine, stubs  # noqa: F401  (stubs is a fixture)


def built_with(stubs, monkeypatch, role: str, env: dict) -> dict:  # noqa: F811
    """Start a rank of the role with the env and return the kwargs _run passed to create_llm."""
    for key in ("DEEPINFER_SERVER_PROMPT_MAX_NUM_BATCHED_TOKENS", "DEEPINFER_SERVER_COMPLETION_MAX_NUM_BATCHED_TOKENS"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("DEEPINFER_RANK_INTAKE", "0")
    seen = {}
    engine = FakeEngine(8)
    stubs["engines"].append(engine)

    def create_llm(*args, **kwargs):
        seen.update(kwargs)
        return types.SimpleNamespace(llm_engine=engine)

    monkeypatch.setitem(sys.modules, "_config", types.SimpleNamespace(create_llm=create_llm, setup_common_env=lambda **kw: None))
    errors = []
    rank = EngineRank(
        config=RankConfig(deepinfer_root="/nonexistent", model_path="/nonexistent", dp_size=1, max_model_len=1024,
                          max_num_seqs=4, max_num_batched_tokens=16384, gpu_memory_utilization=0.5, pd_role=role),
        dp_rank=0, inbox=queue.Queue(), outbox=queue.Queue())

    def run():
        try:
            rank._run()
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    threading.Thread(target=run, daemon=True).start()
    deadline = time.monotonic() + 3
    while not seen and not errors and time.monotonic() < deadline:
        time.sleep(0.02)
    if errors:
        raise errors[0]
    return seen


def test_prompt_override_sets_only_the_prompt_rank(stubs, monkeypatch) -> None:  # noqa: F811
    env = {"DEEPINFER_SERVER_PROMPT_MAX_NUM_BATCHED_TOKENS": "32768"}
    assert built_with(stubs, monkeypatch, EngineRank.ROLE_PROMPT, env)["max_num_batched_tokens"] == 32768
    assert built_with(stubs, monkeypatch, EngineRank.ROLE_COMPLETION, env)["max_num_batched_tokens"] == 16384


def test_without_the_override_every_role_keeps_the_flag(stubs, monkeypatch) -> None:  # noqa: F811
    assert built_with(stubs, monkeypatch, EngineRank.ROLE_PROMPT, {})["max_num_batched_tokens"] == 16384


@pytest.mark.parametrize("bad", ["0", "-5", "32k", "1.5"])
def test_a_bad_value_refuses_to_start(stubs, monkeypatch, bad: str) -> None:  # noqa: F811
    with pytest.raises(ValueError, match="MAX_NUM_BATCHED_TOKENS"):
        built_with(stubs, monkeypatch, EngineRank.ROLE_PROMPT, {"DEEPINFER_SERVER_PROMPT_MAX_NUM_BATCHED_TOKENS": bad})
