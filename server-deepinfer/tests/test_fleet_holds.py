import asyncio
import json
from unittest import IsolatedAsyncioTestCase

from deepinfer_server.fleet_holds import HeldInference


class InProcessHoldTest(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.hold_id = "hold_0123456789abcdef"

        async def inference(scope, receive, send):
            self.calls.append((scope["path"], (await receive())["body"], dict(scope["headers"])))
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})

        self.app = HeldInference(inference, "upload", "decision", seconds=0.25)

    async def post(self, path, body, key, held=False, incoming=None):
        headers = [(b"authorization", ("Bearer " + key).encode())]
        if held:
            headers.append((b"x-hold-id", self.hold_id.encode()))
        queue = incoming or asyncio.Queue()
        if incoming is None:
            queue.put_nowait({"type": "http.request", "body": body})
        sent = []

        async def send(message):
            sent.append(message)

        await self.app({"type": "http", "method": "POST", "path": path, "headers": headers}, queue.get, send)
        return sent

    async def decide(self, decision, key="decision"):
        messages = await self.post("/v1/holds/" + self.hold_id, json.dumps({"decision": decision}).encode(), key)
        return messages[0]["status"]

    async def test_parallel_upload_calls_existing_app_once(self):
        queue = asyncio.Queue()
        queue.put_nowait({"type": "http.request", "body": b"abc", "more_body": True})
        request = asyncio.create_task(self.post("/v1/messages", None, "upload", True, queue))
        await asyncio.sleep(0)
        self.assertEqual(await self.decide("go", "upload"), 401)
        self.assertEqual(await self.decide("go"), 200)
        self.assertFalse(self.calls)
        queue.put_nowait({"type": "http.request", "body": b"def"})
        self.assertEqual((await request)[1]["body"], b"data: [DONE]\n\n")
        self.assertEqual((await self.post("/v1/messages", b"", "upload", True))[0]["status"], 409)
        self.assertEqual(self.calls, [("/v1/messages", b"abcdef", {})])

    async def test_cancel_and_timeout(self):
        self.assertEqual(await self.decide("cancel"), 200)
        self.assertEqual((await self.post("/v1/responses", b"{}", "upload", True))[0]["status"], 409)
        self.hold_id += "b"
        self.assertEqual((await self.post("/v1/chat/completions", b"{}", "upload", True))[0]["status"], 504)
        self.assertEqual(self.calls, [])

    async def test_disconnect_and_disabled(self):
        queue = asyncio.Queue()
        queue.put_nowait({"type": "http.request", "body": b"x"})
        queue.put_nowait({"type": "http.disconnect"})
        self.assertEqual(await self.post("/v1/messages", None, "upload", True, queue), [])
        self.assertEqual(await self.decide("go"), 409)
        self.app = HeldInference(self.app.app, None, None)
        self.assertEqual((await self.post("/v1/messages", b"", "upload", True))[0]["status"], 400)
        self.assertEqual(await self.decide("go"), 404)
        self.assertEqual(self.calls, [])
        self.assertEqual((await self.post("/v1/messages", b"hello", "existing"))[0]["status"], 200)
