"""Reading request bodies in larger pieces than uvicorn and asyncio do on their own."""

import asyncio.selector_events
import importlib.util
from uvicorn.protocols.http import h11_impl

READ_BYTES = 1 << 20
WAITING_BYTES = 1 << 27
"""Past every body the service is sent in practice, so reading does not pause."""


def read_in_large_pieces() -> None:
    """Have this process read up to READ_BYTES of a request body in each turn of its event loop.

    asyncio reads at most 256 KiB at a time, and uvicorn stops reading once 64 KiB wait and goes on a turn later: about
    128 KiB a turn. A turn takes as long as sending what every answer has ready, 20 ms and more when the service is busy
    (28 December 2026, 8xB300), so a body of 12 MB took 2 s to read however fast it came. The service joins the whole
    body in memory anyway, so nothing more is held.
    """
    transport = getattr(asyncio.selector_events, "_SelectorSocketTransport", None)
    if transport is not None and getattr(transport, "max_size", READ_BYTES) < READ_BYTES:
        transport.max_size = READ_BYTES
    list_modules = [h11_impl]
    if importlib.util.find_spec("httptools") is not None:
        # uvicorn then reads with it
        list_modules.append(importlib.import_module("uvicorn.protocols.http.httptools_impl"))
    for module in list_modules:
        if getattr(module, "HIGH_WATER_LIMIT", WAITING_BYTES) < WAITING_BYTES:
            module.HIGH_WATER_LIMIT = WAITING_BYTES
