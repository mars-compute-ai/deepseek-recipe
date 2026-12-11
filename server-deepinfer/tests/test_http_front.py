import asyncio
from unittest import IsolatedAsyncioTestCase

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from deepinfer_server.http_front import create_app


class HttpFrontTest(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []

        async def infer(request):
            self.calls.append((await request.read(), request.headers.get("Authorization"),
                               request.headers.get("x-hold-id")))
            return web.Response(body=b"data: [DONE]\n\n", content_type="text/event-stream")

        upstream = web.Application()
        upstream.router.add_post("/v1/chat/completions", infer)
        server = TestServer(upstream)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        front = create_app(str(server.make_url("/")), "engine", "gateway",
                           hold_seconds=0.4, upstream_key="sglang")
        self.client = TestClient(TestServer(front, handler_cancellation=True))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.hold_id = "hold_0123456789abcdef"
        self.payload = b'{"model":"glm","messages":[]}'

    async def decide(self, decision, key="gateway"):
        return await self.client.post("/v1/holds/" + self.hold_id, json={"decision": decision},
                                      headers={"Authorization": "Bearer " + key})

    async def send(self, body=None):
        return await self.client.post("/v1/chat/completions", data=body or self.payload, headers={
            "Authorization": "Bearer engine", "x-hold-id": self.hold_id,
        })

    async def test_overlap_upload_and_admission(self):
        started = asyncio.Event()
        resume = asyncio.Event()

        async def chunks():
            yield self.payload[:8]
            started.set()
            await resume.wait()
            yield self.payload[8:]

        request = asyncio.create_task(self.send(chunks()))
        await asyncio.wait_for(started.wait(), timeout=1)
        self.assertEqual((await self.decide("go", key="engine")).status, 401)
        self.assertEqual((await self.decide("go")).status, 200)
        self.assertEqual(self.calls, [])
        resume.set()
        response = await request
        self.assertEqual(response.status, 200)
        self.assertEqual(await response.read(), b"data: [DONE]\n\n")
        self.assertEqual((await self.decide("go")).status, 200)
        self.assertEqual((await self.send()).status, 409)
        self.assertEqual(self.calls, [(self.payload, "Bearer sglang", None)])

    async def test_early_cancel(self):
        self.assertEqual(await (await self.decide("cancel")).json(), {"status": "recorded"})
        self.assertEqual((await self.decide("go")).status, 409)
        self.assertEqual((await self.send()).status, 409)
        self.assertEqual(self.calls, [])

    async def test_timeout_without_go(self):
        self.assertEqual((await self.send()).status, 504)
        self.assertEqual((await self.decide("go")).status, 409)
        self.assertEqual(self.calls, [])

    async def test_uploaded_body_waits_for_admission(self):
        request = asyncio.create_task(self.send())
        await asyncio.sleep(0.05)
        self.assertFalse(request.done())
        self.assertEqual(self.calls, [])
        self.assertEqual((await self.send()).status, 409)
        self.assertEqual(await (await self.decide("cancel")).json(), {"status": "applied"})
        self.assertEqual((await request).status, 409)
        self.assertEqual(self.calls, [])

    async def test_ordinary_request(self):
        response = await self.client.post("/v1/chat/completions", data=self.payload,
                                          headers={"Authorization": "Bearer engine"})
        self.assertEqual(response.status, 200)
        self.assertEqual(self.calls, [(self.payload, "Bearer sglang", None)])

    async def test_decision_before_body(self):
        self.assertEqual(await (await self.decide("go")).json(), {"status": "recorded"})
        self.assertEqual((await self.send()).status, 200)
        self.assertEqual(len(self.calls), 1)
