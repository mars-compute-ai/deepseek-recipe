# Run the HTTP inference front

Run one front per fleet endpoint on the inference host with Python 3.11 or newer. The upstream is a fixed loopback HTTP origin serving SGLang or the Kimi front. Use the fleet engine key and the separate hostname-derived hold decision key for that endpoint.

```
python -m pip install -r requirements-http-front.txt
python -m deepinfer_server.http_front \
  --upstream http://127.0.0.1:30001 --port 31001 \
  --api-key-file /run/secrets/fleet-engine-key \
  --hold-decision-key-file /run/secrets/fleet-hold-decision-key
```

Use `--upstream-key-file` if the local service requires a bearer key. Point the fleet tunnel at the front's listening port. All uploads and decisions for a fleet hostname must reach the same process. Route each replica through its own fleet endpoint.

The front accepts normal requests and preserves streamed response bytes. A request with `x-hold-id` waits for a separately authenticated `POST /v1/holds/{id}` before the front connects to the inference backend. Admission can finish before or after upload. Held uploads have a 15-second deadline, an 8 MiB body limit and 64 concurrent upload slots. The front supports 1,024 pending or recently consumed IDs. The loopback inference server must accept the request's content encoding to enable origin gzip.

Before advertising `holdsRequests`, verify a normal request, upload-before-decision, decision-before-upload, cancellation, and streaming on the endpoint. Verify an admitted request reaches the engine once and a cancelled request never reaches it. Enable the endpoint capability only after the tunnel reaches the qualified front.
