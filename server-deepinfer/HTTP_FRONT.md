# Run the HTTP inference front

## Kimi

Install `kimi/mc_front.py` in the existing `/mc` mount beside `mc_compat.py` and make `deepinfer_server/fleet_holds.py` importable with `PYTHONPATH`. Keep the existing `python /mc/mc_front.py` command, container, port, tunnel and single Uvicorn process. Set `FLEET_ENGINE_KEY_FILE` and `FLEET_HOLD_DECISION_KEY_FILE` to separate mounted key files. With both omitted, ordinary traffic continues and held requests are refused. On `go` the same process invokes its existing Kimi ASGI application for the original path and request body. Preserve its `K3_RECIPE`, router, prefill and decode settings. Qualify the running front before advertising `holdsRequests`.

## Standalone SGLang endpoint

Run one front per fleet endpoint on the inference host with Python 3.11 or newer. The upstream is a fixed loopback HTTP origin serving SGLang. Use the fleet engine key and the separate hostname-derived hold decision key for that endpoint.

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
