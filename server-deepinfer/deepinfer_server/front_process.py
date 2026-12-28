"""A front process: the whole service for the requests it accepts, with the engine behind `FrontBackend`."""

import logging
import os
import socket
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
import uvicorn
from deepseek_recipe import Tokenizer
from deepinfer_server.deepinfer_backend import DeepInferBackend
from deepinfer_server.front_backend import FrontBackend
from deepinfer_server.front_backend import FrontHolds
from deepinfer_server.front_link import LOGGER_NAME
from deepinfer_server.output_schema import OutputSchema
from deepinfer_server.preparation import PreparationPool
from deepinfer_server.service import Service
from deepinfer_server.service import ServiceConfig
from deepinfer_server.uploads import read_in_large_pieces

KEEP_ALIVE_SECONDS = 75


@dataclass(frozen=True)
class FrontSettings:
    """What a front needs to build its service.

    Attributes:
        config: the service's configuration
        tokenizer_path: the tokenizer's file; the object does not cross processes
        access_log: the access log every front appends to
        eos_token_id, list_thinking_end_ids, is_pd: as `DeepInferBackend` has them
        num_fronts: how many fronts the service has, for GET /info
        prepare_processes: this front's own preparation processes
        prepare_threads: the tokenizer's threads in each of them
    """

    config: ServiceConfig
    tokenizer_path: Path
    access_log: Path
    eos_token_id: int
    list_thinking_end_ids: list[int]
    is_pd: bool
    num_fronts: int
    prepare_processes: int
    prepare_threads: int


def open_logs(access_log: Path) -> None:
    """Write this process's access and engine log lines; every process of the service appends to the same two files."""
    for name, path in (
        (Service.LOGGER_NAME, access_log),
        (DeepInferBackend.LOGGER_NAME, access_log.with_suffix(".engine.jsonl")),
    ):
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.addHandler(logging.FileHandler(path))
        logger.propagate = False


class _Server(uvicorn.Server):
    """uvicorn on a socket it shares with the other fronts."""

    # what the kernel keeps for all fronts while none is free to accept
    WAITING_CONNECTIONS = 2048

    def __init__(self, config: uvicorn.Config, backend: FrontBackend) -> None:
        super().__init__(config)
        self._backend = backend

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        for listener in sockets or []:
            # asyncio set the kernel's queue to the few connections a front accepts in one turn
            listener.listen(self.WAITING_CONNECTIONS)
        self._backend.say_up()


def serve_front(settings: FrontSettings, serial: int, connection: Connection, listener: socket.socket) -> None:
    """A front process's main function.

    Args:
        settings: what to serve
        serial: this front's number, which no other front of the service has had
        connection: the pipe to the engine's process
        listener: the listening socket all fronts share
    """
    open_logs(settings.access_log)
    front_logger = logging.getLogger(LOGGER_NAME)
    front_logger.addHandler(logging.StreamHandler())
    front_logger.propagate = False

    def lost() -> None:
        # the engine went with its process: nothing here can be answered any more, and a front left alone would keep
        # the port from the next service
        front_logger.error("front %d: the engine's process is gone", serial)
        os._exit(1)

    backend = FrontBackend(
        connection=connection,
        serial=serial,
        eos_token_id=settings.eos_token_id,
        list_thinking_end_ids=settings.list_thinking_end_ids,
        is_pd=settings.is_pd,
        lost=lost,
    )
    backend.start(seconds=60)
    tokenizer = Tokenizer.from_file(str(settings.tokenizer_path))
    OutputSchema.preload()
    service = Service(
        config=settings.config,
        backend=backend,
        tokenizer=tokenizer,
        holds=FrontHolds(backend),
        num_fronts=settings.num_fronts,
    )
    if settings.prepare_processes:
        service.prepare_in(
            PreparationPool(
                service.preparation_config(),
                settings.tokenizer_path,
                num_processes=settings.prepare_processes,
                num_threads=settings.prepare_threads,
            )
        )
    read_in_large_pieces()
    config = uvicorn.Config(
        service.build_app(),
        timeout_keep_alive=KEEP_ALIVE_SECONDS,
        # accept one connection a turn: asyncio would accept every waiting one at once, so a burst would all go to the
        # front that wakes first; a busy front, whose turns are long, now takes fewer
        backlog=1,
    )
    _Server(config, backend).run(sockets=[listener])
