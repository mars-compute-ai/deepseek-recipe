"""In-process fleet admission for an ASGI inference front."""

import asyncio
import hmac
import json
import re
from dataclasses import dataclass


class HoldError(Exception):
    def __init__(self, status):
        self.status = status


@dataclass
class Hold:
    decision: asyncio.Future
    expires: float
    claimed: bool = False
    abandoned: bool = False


class Holds:
    def __init__(self, seconds, limit):
        self.entries = {}
        self.seconds = seconds
        self.limit = limit

    def slot(self, hold_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]{16,64}", hold_id):
            raise HoldError(400)
        loop = asyncio.get_running_loop()
        now = loop.time()
        for key in [key for key, entry in self.entries.items() if entry.expires <= now]:
            del self.entries[key]
        if hold_id not in self.entries:
            if len(self.entries) >= self.limit:
                raise HoldError(503)
            self.entries[hold_id] = Hold(loop.create_future(), now + self.seconds)
        return self.entries[hold_id]

    def decide(self, hold_id, payload):
        if payload not in ({"decision": "go"}, {"decision": "cancel"}):
            raise HoldError(400)
        entry = self.slot(hold_id)
        decision = payload["decision"]
        if entry.abandoned or (entry.decision.done() and entry.decision.result() != decision):
            raise HoldError(409)
        if not entry.decision.done():
            entry.decision.set_result(decision)
        return "applied" if entry.claimed else "recorded"


async def read_body(receive, limit):
    body = bytearray()
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise HoldError(499)
        chunk = message.get("body", b"")
        if len(body) + len(chunk) > limit:
            raise HoldError(413)
        body.extend(chunk)
        if not message.get("more_body"):
            return bytes(body)


class HeldInference:
    paths = {"/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens"}

    def __init__(self, app, engine_key, decision_key, seconds=15):
        if (engine_key, decision_key) != (None, None) and (
                not engine_key or not decision_key or engine_key == decision_key):
            raise ValueError("distinct engine and decision keys required")
        self.app = app
        self.engine_key = ("Bearer " + engine_key).encode() if engine_key else None
        self.decision_key = ("Bearer " + decision_key).encode() if decision_key else None
        self.holds = Holds(seconds, 1024)
        self.uploads = asyncio.Semaphore(64)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        path = scope["path"]
        decision = path.startswith("/v1/holds/")
        if not decision and b"x-hold-id" not in headers:
            return await self.app(scope, receive, send)
        try:
            if scope["method"] != "POST" or (not decision and path not in self.paths):
                raise HoldError(400)
            key = self.decision_key if decision else self.engine_key
            if key is None:
                raise HoldError(404 if decision else 400)
            if not hmac.compare_digest(headers.get(b"authorization", b""), key):
                raise HoldError(401)
            async with asyncio.timeout(self.holds.seconds):
                if decision:
                    payload = json.loads(await read_body(receive, 128))
                    result = self.holds.decide(path.removeprefix("/v1/holds/"), payload)
                else:
                    if self.uploads.locked():
                        raise HoldError(503)
                    async with self.uploads:
                        entry = self.holds.slot(headers[b"x-hold-id"].decode("ascii"))
                        if entry.claimed:
                            raise HoldError(409)
                        entry.claimed = True
                        entry.expires = float("inf")
                        ready = False
                        try:
                            body = await read_body(receive, 8 * 1024 * 1024)
                            disconnect = asyncio.create_task(receive())
                            try:
                                await asyncio.wait((entry.decision, disconnect), return_when=asyncio.FIRST_COMPLETED)
                                if disconnect.done():
                                    raise HoldError(499)
                                if entry.decision.result() != "go":
                                    raise HoldError(409)
                                ready = True
                            finally:
                                disconnect.cancel()
                                await asyncio.gather(disconnect, return_exceptions=True)
                        finally:
                            entry.expires = asyncio.get_running_loop().time() + self.holds.seconds
                            entry.abandoned = not ready and not entry.decision.done()
        except (HoldError, ValueError, TimeoutError) as error:
            status = error.status if isinstance(error, HoldError) else 504 if isinstance(error, TimeoutError) else 400
            if status != 499:
                await send({"type": "http.response.start", "status": status, "headers": []})
                await send({"type": "http.response.body", "body": b""})
            return
        if decision:
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
            return await send({"type": "http.response.body", "body": json.dumps({"status": result}).encode()})

        async def replay():
            nonlocal body
            if body is None:
                return await receive()
            chunk, body = body, None
            return {"type": "http.request", "body": chunk, "more_body": False}

        clean = [(name, value) for name, value in scope["headers"] if name not in (b"x-hold-id", b"authorization")]
        await self.app({**scope, "headers": clean}, replay, send)
