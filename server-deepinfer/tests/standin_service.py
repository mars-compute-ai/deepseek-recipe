"""The service as `python -m deepinfer_server` runs it, over stand-in ranks instead of the engine.

The ranks answer every request with a text of its own, made from its prompt, so an event that reaches another request
shows. They write what they are told to `$STANDIN_DIR/<role><rank>.jsonl`. A prompt that holds the word of a behaviour
gets it (`BEHAVIOURS`).
"""

import json
import os
import queue
import threading
import time
from multiprocessing.connection import Client
from multiprocessing.connection import Listener
from pathlib import Path
from deepseek_recipe import Tokenizer
from deepinfer_server.__main__ import TOKENIZER_DEFAULT
from deepinfer_server.__main__ import main
from deepinfer_server.engine_rank import AbortCommand
from deepinfer_server.engine_rank import AddCommand
from deepinfer_server.engine_rank import EngineRank
from deepinfer_server.engine_rank import FlushCommand
from deepinfer_server.engine_rank import FlushEvent
from deepinfer_server.engine_rank import Outgoing
from deepinfer_server.engine_rank import PrefillEvent
from deepinfer_server.engine_rank import RankStatus
from deepinfer_server.engine_rank import TokenEvent
from deepinfer_server.output_schema import OutputSchema

STEP_SECONDS = 0.002
# a prompt rank says what it had cached, computes the rest, and only then hands the request over
PREFILL_SECONDS = 0.05
SLOW_STEP_SECONDS = 0.05
NUM_REMOVED = 7
LOGPROB = -0.25
BEHAVIOURS = ("slow-answer", "never-answer", "end-the-rank")


def answer_ids(list_token_ids) -> list[int]:
    """The stand-in answer to a prompt: a sum of it, spelled in ordinary tokens."""
    checksum = 0
    for token_id in list_token_ids:
        checksum = (checksum * 31 + token_id) % 1_000_000_007
    return [1000 + (checksum >> shift) % 97 for shift in range(0, 24)]


class _Log:
    def __init__(self, role: str, dp_rank: int) -> None:
        self._file = open(Path(os.environ["STANDIN_DIR"]) / f"{role}{dp_rank}.jsonl", "a", buffering=1)

    def write(self, **map_fields) -> None:
        self._file.write(json.dumps(map_fields) + "\n")


def _address(dp_rank: int) -> str:
    return os.path.join(os.environ["STANDIN_DIR"], f"d{dp_rank}")


def _prompt_rank(outbox: Outgoing, raw_outbox, inbox, log: _Log) -> None:
    tokenizer = Tokenizer.from_file(str(TOKENIZER_DEFAULT))
    map_words = {word: tokenizer.encode(word) for word in BEHAVIOURS}
    prefilled: queue.SimpleQueue = queue.SimpleQueue()

    def hand_over() -> None:
        map_clients = {}
        while True:
            due_time, rank, handover = prefilled.get()
            time.sleep(max(0.0, due_time - time.monotonic()))
            if rank not in map_clients:
                map_clients[rank] = Client(_address(rank))
            map_clients[rank].send(handover)

    threading.Thread(target=hand_over, daemon=True).start()

    def has(list_token_ids: list[int], word: str) -> bool:
        list_word = map_words[word]
        return any(list_token_ids[index : index + len(list_word)] == list_word for index in range(len(list_token_ids)))

    while True:
        command = inbox.get()
        if isinstance(command, FlushCommand):
            raw_outbox.put(FlushEvent(num_removed=NUM_REMOVED, detail=""))
        elif isinstance(command, AbortCommand):
            log.write(abort=command.request_id)
        elif isinstance(command, AddCommand):
            list_last = list(command.list_token_ids[-100:])
            log.write(
                add=command.request_id, tokens=len(command.list_token_ids), images=[len(data) for data in command.list_image_bytes]
            )
            if has(list_last, "end-the-rank"):
                raise RuntimeError("the stand-in rank was told to end")
            outbox.put([PrefillEvent(request_id=command.request_id, cached_tokens=len(command.list_token_ids) // 2)])
            if has(list_last, "never-answer"):
                continue
            list_ids = answer_ids(command.list_token_ids)
            if command.is_logprobs:
                outbox.put(
                    [
                        TokenEvent(command.request_id, list_ids[0], False, "", 0, LOGPROB, [(list_ids[0], LOGPROB)], is_handed_off=True)
                    ]
                )
            handover = (command.request_id, list_ids, len(command.list_token_ids), command.map_sampling, has(list_last, "slow-answer"))
            prefilled.put((time.monotonic() + PREFILL_SECONDS, command.decode_rank, handover))


def _completion_rank(outbox: Outgoing, raw_outbox, inbox, log: _Log, dp_rank: int, ready: RankStatus) -> None:
    # every prompt rank may connect at once
    listener = Listener(_address(dp_rank), backlog=16)
    arrivals: queue.SimpleQueue = queue.SimpleQueue()

    def take(connection) -> None:
        try:
            while True:
                arrivals.put(connection.recv())
        except EOFError:
            pass

    def accept() -> None:
        while True:
            threading.Thread(target=take, args=(listener.accept(),), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    raw_outbox.put(ready)
    map_live: dict[str, dict] = {}
    # aborted before they were handed over
    set_aborted: set[str] = set()
    while True:
        time.sleep(STEP_SECONDS)
        while True:
            try:
                command = inbox.get_nowait()
            except queue.Empty:
                break
            if isinstance(command, AbortCommand):
                was_live = map_live.pop(command.request_id, None) is not None
                if not was_live:
                    set_aborted.add(command.request_id)
                log.write(abort=command.request_id, was_live=was_live)
        list_events = []
        while not arrivals.empty():
            request_id, list_ids, prompt_len, map_sampling, is_slow = arrivals.get()
            if request_id in set_aborted:
                continue
            budget = map_sampling["max_tokens"]
            map_live[request_id] = {
                "ids": (list_ids * (budget // len(list_ids) + 1))[:budget] if is_slow else list_ids[:budget],
                "sent": 0, "len": prompt_len, "slow": is_slow, "at": 0.0, "logprobs": "top_logprobs" in map_sampling,
            }
            log.write(admit=request_id)
        now = time.monotonic()
        for request_id, live in list(map_live.items()):
            if live["slow"] and now < live["at"]:
                continue
            live["at"] = now + SLOW_STEP_SECONDS
            token_id = live["ids"][live["sent"]]
            live["sent"] += 1
            is_finished = live["sent"] == len(live["ids"])
            is_admitted = live["sent"] == 1 and not is_finished
            has_logprobs = live["logprobs"] and not is_admitted
            list_events.append(
                TokenEvent(
                    request_id, token_id, is_finished, "FINISHED_LENGTH_CAPPED" if is_finished else "", live["len"],
                    LOGPROB if has_logprobs else None, [(token_id, LOGPROB)] if has_logprobs else None, is_admitted=is_admitted,
                )
            )
            if is_finished:
                del map_live[request_id]
        if list_events:
            outbox.put(list_events)


def rank_main(config, dp_rank, inbox, outbox) -> None:
    """Takes the place of `EngineRank.main`."""
    log = _Log(config.pd_role, dp_rank)
    ready = RankStatus(
        dp_rank=dp_rank, state=EngineRank.STATE_READY, detail="", pd_role=config.pd_role, max_top_logprobs=20, accepts_image_tokens=True
    )
    outgoing = Outgoing(outbox, config.is_fronted)
    try:
        if config.pd_role == EngineRank.ROLE_PROMPT:
            outbox.put(ready)
            _prompt_rank(outgoing, outbox, inbox, log)
        else:
            _completion_rank(outgoing, outbox, inbox, log, dp_rank, ready)
    except Exception as error:
        outbox.put(RankStatus(dp_rank=dp_rank, state=EngineRank.STATE_FAILED, detail=repr(error), pd_role=config.pd_role))
        raise


EngineRank.main = staticmethod(rank_main)
# loaded by the first request that needs it: it takes seconds, in each front of each service a test starts
OutputSchema.preload = staticmethod(lambda: None)

if __name__ == "__main__":
    main()
