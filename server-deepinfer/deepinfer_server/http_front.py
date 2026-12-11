"""Fleet hold/go/cancel front for a locally served HTTP inference API."""

import argparse
import asyncio
import hmac
import ipaddress
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, web


HOLD_ID = re.compile(r"[A-Za-z0-9_-]{16,64}")
REQUEST_HEADERS = ("content-type", "content-encoding", "accept", "anthropic-version",
                   "anthropic-beta", "x-request-id")
RESPONSE_HEADERS = ("content-type", "content-encoding", "cache-control", "x-request-id",
                    "retry-after", "x-engine-timing")


@dataclass
class Hold:
    decision: asyncio.Future
    expires: float
    claimed: bool = False
    abandoned: bool = False


def create_app(upstream, engine_key, decision_key, *, hold_seconds=15, max_slots=1024,
               max_uploads=64, body_limit=8 * 1024 * 1024, upstream_key=None):
    origin = urlsplit(upstream)
    if (origin.scheme != "http" or not ipaddress.ip_address(origin.hostname).is_loopback
            or origin.path not in ("", "/") or origin.username or origin.password
            or origin.query or origin.fragment):
        raise ValueError("upstream must be a fixed loopback HTTP origin")
    if not engine_key or not decision_key or engine_key == decision_key:
        raise ValueError("distinct engine and decision keys are required")
    if not 0 < hold_seconds <= 300:
        raise ValueError("invalid hold timeout")

    app = web.Application(client_max_size=body_limit, handler_args={"auto_decompress": False})
    holds = {}
    uploads = asyncio.Semaphore(max_uploads)
    session = None

    async def connect(_app):
        nonlocal session
        async with ClientSession(auto_decompress=False, timeout=ClientTimeout(
                total=None, sock_connect=10), skip_auto_headers={"Accept-Encoding"}) as session:
            yield

    def authorize(request, key):
        actual = request.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(actual, f"Bearer {key}".encode()):
            raise web.HTTPUnauthorized()

    def slot(hold_id):
        if not HOLD_ID.fullmatch(hold_id):
            raise web.HTTPBadRequest(text="invalid hold id")
        loop = asyncio.get_running_loop()
        now = loop.time()
        for expired in [key for key, value in holds.items() if value.expires <= now]:
            del holds[expired]
        if hold_id not in holds:
            if len(holds) >= max_slots:
                raise web.HTTPServiceUnavailable(text="too many holds")
            holds[hold_id] = Hold(loop.create_future(), now + hold_seconds)
        return holds[hold_id]

    async def decide(request):
        authorize(request, decision_key)
        if request.content_length is None or request.content_length > 128:
            raise web.HTTPBadRequest()
        try:
            payload = await request.json()
        except (UnicodeError, ValueError):
            raise web.HTTPBadRequest() from None
        if payload not in ({"decision": "go"}, {"decision": "cancel"}):
            raise web.HTTPBadRequest()
        entry = slot(request.match_info["hold_id"])
        decision = payload["decision"]
        if entry.abandoned:
            raise web.HTTPConflict()
        if entry.decision.done():
            if entry.decision.result() != decision:
                raise web.HTTPConflict()
        else:
            entry.decision.set_result(decision)
        return web.json_response({"status": "applied" if entry.claimed else "recorded"})

    async def forward(request):
        authorize(request, engine_key)
        hold_id = request.headers.get("x-hold-id")
        if hold_id is None:
            body = request.content.iter_any() if request.can_read_body else None
        else:
            if request.method != "POST":
                raise web.HTTPBadRequest()
            if uploads.locked():
                raise web.HTTPServiceUnavailable(text="held upload capacity reached")
            entry = slot(hold_id)
            if entry.claimed:
                raise web.HTTPConflict()
            entry.claimed = True
            entry.expires = float("inf")
            async with uploads:
                try:
                    async with asyncio.timeout(hold_seconds):
                        body = await request.read()
                        decision = await asyncio.shield(entry.decision)
                except TimeoutError:
                    raise web.HTTPGatewayTimeout() from None
                finally:
                    entry.expires = asyncio.get_running_loop().time() + hold_seconds
                    if not entry.decision.done():
                        entry.abandoned = True
                if decision != "go":
                    raise web.HTTPConflict(text="hold_cancelled")

        headers = {key: request.headers[key] for key in REQUEST_HEADERS if key in request.headers}
        if upstream_key:
            headers["authorization"] = f"Bearer {upstream_key}"
        try:
            async with session.request(request.method, upstream.rstrip("/") + request.path_qs,
                                       headers=headers, data=body, allow_redirects=False) as response:
                output = web.StreamResponse(status=response.status, headers={
                    key: response.headers[key] for key in RESPONSE_HEADERS if key in response.headers
                })
                await output.prepare(request)
                async for chunk in response.content.iter_any():
                    await output.write(chunk)
                await output.write_eof()
                return output
        except ClientError as error:
            raise web.HTTPBadGateway() from error

    app.cleanup_ctx.append(connect)
    app.router.add_post("/v1/holds/{hold_id}", decide)
    for path in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses"):
        app.router.add_post(path, forward)
    for path in ("/v1/models", "/health"):
        app.router.add_get(path, forward)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--hold-decision-key-file", type=Path, required=True)
    parser.add_argument("--upstream-key-file", type=Path)
    args = parser.parse_args()
    app = create_app(args.upstream, args.api_key_file.read_text().strip(),
                     args.hold_decision_key_file.read_text().strip(),
                     upstream_key=args.upstream_key_file.read_text().strip() if args.upstream_key_file else None)
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
