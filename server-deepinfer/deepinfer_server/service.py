import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from anyio import CancelScope
from deepseek_recipe import CalcResizeError
from deepseek_recipe import ChatCompletionRequest
from deepseek_recipe import ChatCompletionResponse
from deepseek_recipe import ConversionError
from deepseek_recipe import ConversionOptions
from deepseek_recipe import DeepseekV41Encoding
from deepseek_recipe import ImageError
from deepseek_recipe import ImageQuota
from deepseek_recipe import ImageResolver
from deepseek_recipe import MessagesRequest
from deepseek_recipe import MessagesResponse
from deepseek_recipe import ModelVersion
from deepseek_recipe import OpenCvImagePreprocessor
from deepseek_recipe import ReqwestImageFetcher
from deepseek_recipe import ResponsesRequest
from deepseek_recipe import ResponsesResponse
from deepseek_recipe import StreamProcessor
from deepseek_recipe import Tokenizer
from fastapi import FastAPI
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.responses import Response
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.backend import InferenceBackend


@dataclass(frozen=True)
class ServiceConfig:
    """Settings of one service instance.

    Attributes:
        served_model_name: the model id listed by /v1/models and accepted in requests
        list_model_aliases: further accepted model ids, such as the original vendor's
        api_key: the bearer key requests must present, or None to accept any
        context_limit: the tokens the model's context holds
        heartbeat_seconds: the idle time after which a stream sends a keep-alive
        deployment: the image tag or build the access log names
        map_info: what GET /info reports: model, commits, image tag, limits
    """

    served_model_name: str
    list_model_aliases: list[str]
    api_key: str | None
    context_limit: int
    heartbeat_seconds: float
    deployment: str
    map_info: dict


@dataclass(frozen=True)
class Protocol:
    """One public API protocol and the recipe types that speak it.

    Attributes:
        name: the protocol's name in logs
        path: the route it is served on
        request_type: the recipe request class
        response_type: the recipe response class
        is_anthropic: whether errors and keep-alives follow Anthropic's format
    """

    name: str
    path: str
    request_type: type
    response_type: type
    is_anthropic: bool


@dataclass(frozen=True)
class PreparedRequest:
    """A converted, rendered and encoded request.

    Attributes:
        protocol: the protocol it came in on
        model: the model id the client named
        conversation_request: the recipe's converted request
        generation: what the backend receives
    """

    protocol: Protocol
    model: str
    conversation_request: object
    generation: GenerationRequest


class ServiceError(Exception):
    """A request failure the service answers with an HTTP status of its own choice."""

    def __init__(
        self,
        message: str,
        status_code: int,
        error_type: str,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type


class Service:
    """The three-protocol API (Chat Completions, Responses, Messages) over one backend.

    Requests are converted and encoded by deepseek-recipe; usage and token counts
    come from the encoded prompt and the backend, never from the client.
    """

    LIST_PROTOCOLS = [
        Protocol(
            name="chat_completions",
            path="/v1/chat/completions",
            request_type=ChatCompletionRequest,
            response_type=ChatCompletionResponse,
            is_anthropic=False,
        ),
        Protocol(
            name="responses",
            path="/v1/responses",
            request_type=ResponsesRequest,
            response_type=ResponsesResponse,
            is_anthropic=False,
        ),
        Protocol(
            name="messages",
            path="/v1/messages",
            request_type=MessagesRequest,
            response_type=MessagesResponse,
            is_anthropic=True,
        ),
    ]
    HEADER_REQUEST_ID = "x-request-id"
    STATUS_UNAUTHORIZED = 401
    STATUS_INTERNAL = 500
    STATUS_BAD_REQUEST = 400
    STATUS_UNAVAILABLE = 503
    SET_SERVER_IMAGE_ERRORS = {"Client", "TokenBudget"}
    KEEPALIVE_OPENAI = ": ping\n\n"
    KEEPALIVE_ANTHROPIC = 'event: ping\ndata: {"type": "ping"}\n\n'
    KEEPALIVE_JSON = "\n"
    LOGGER_NAME = "deepinfer_server.access"

    def __init__(
        self,
        config: ServiceConfig,
        backend: InferenceBackend,
        tokenizer: Tokenizer,
    ) -> None:
        self._config = config
        self._backend = backend
        self._tokenizer = tokenizer
        self._encoding = DeepseekV41Encoding().with_tokenizer(tokenizer)
        self._options = ConversionOptions()
        for model_id in [config.served_model_name, *config.list_model_aliases]:
            self._options = self._options.with_model_alias(model_id, ModelVersion.DeepseekV41Flash)
        self._logger = logging.getLogger(self.LOGGER_NAME)

    def build_app(self) -> FastAPI:
        """Build the HTTP application.

        Returns:
            the FastAPI application serving the protocols, /v1/models and /health
        """
        app = FastAPI(title="deepinfer-server")
        for protocol in self.LIST_PROTOCOLS:
            app.add_api_route(
                protocol.path,
                self._make_handler(protocol),
                methods=["POST"],
                name=protocol.name,
            )
        app.add_api_route("/v1/models", self._list_models, methods=["GET"])
        app.add_api_route("/health", self._health, methods=["GET"])
        app.add_api_route("/info", self._info, methods=["GET"])
        app.add_api_route("/flush_cache", self._flush_cache, methods=["POST"])
        return app

    async def _list_models(self, request: Request) -> Response:
        """List the served model in the OpenAI format."""
        failure = self._check_auth(request, self.LIST_PROTOCOLS[0])
        if failure is not None:
            return failure
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": self._config.served_model_name,
                        "object": "model",
                        "created": 0,
                        "owned_by": "deepseek",
                    },
                ],
            },
        )

    async def _info(self, _request: Request) -> Response:
        """Report the deployment: model, served name, commits, image tag and limits."""
        return JSONResponse(
            {
                "served_model_name": self._config.served_model_name,
                "deployment": self._config.deployment,
                "backend": self._backend.describe(),
                **self._config.map_info,
                "warmup": self._backend.warmup_report(),
            },
        )

    async def _flush_cache(self, request: Request) -> Response:
        """Drop every cached prefix, so the next requests run cold."""
        failure = self._check_auth(request, self.LIST_PROTOCOLS[0])
        if failure is not None:
            return failure
        try:
            num_removed = await self._backend.flush_cache()
        except RuntimeError as error:
            return self._error_response(
                self.LIST_PROTOCOLS[0],
                ServiceError(str(error), self.STATUS_INTERNAL, "api_error"),
            )
        return JSONResponse({"status": "ok", "removed": num_removed})

    async def _health(self, _request: Request) -> Response:
        """Answer 200 once the backend accepts requests."""
        failure = self._backend.failure()
        if failure is not None:
            return JSONResponse({"status": "failed", "detail": failure}, status_code=self.STATUS_INTERNAL)
        if not self._backend.is_ready():
            warmup = self._backend.warmup_report()
            state = "warming" if warmup is not None and warmup["state"] == "running" else "starting"
            return JSONResponse({"status": state, "warmup": warmup}, status_code=self.STATUS_UNAVAILABLE)
        return JSONResponse({"status": "ok", "backend": self._backend.describe()})

    def _make_handler(self, protocol: Protocol):
        """Bind the request handler of one protocol."""

        async def handler(request: Request) -> Response:
            return await self._handle(protocol, request)

        return handler

    async def _handle(
        self,
        protocol: Protocol,
        request: Request,
    ) -> Response:
        """Serve one protocol request end to end and log it."""
        request_id = request.headers.get(self.HEADER_REQUEST_ID) or f"req-{uuid.uuid4().hex}"
        map_log = {
            "request_id": request_id,
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "protocol": protocol.name,
            "path": protocol.path,
            "deployment": self._config.deployment,
            "backend": self._backend.describe(),
        }
        start_time = time.monotonic()
        failure = self._check_auth(request, protocol)
        if failure is not None:
            self._finish_log(map_log, start_time, failure.status_code, "unauthorized", None)
            return self._with_request_id(failure, request_id)
        body = await request.body()
        map_log["request_bytes"] = len(body)
        map_log["request_sha256"] = hashlib.sha256(body).hexdigest()
        try:
            prepared = await run_in_threadpool(self._prepare, protocol, body, request_id)
        except ConversionError as error:
            self._finish_log(map_log, start_time, error.status_code, "rejected", None, str(error.body))
            return self._with_request_id(self._conversion_error_response(protocol, error), request_id)
        except ServiceError as error:
            self._finish_log(map_log, start_time, error.status_code, "rejected", None, str(error))
            return self._with_request_id(self._error_response(protocol, error), request_id)
        map_log["prepare_seconds"] = round(time.monotonic() - start_time, 4)
        map_log["prompt_tokens"] = prepared.generation.prompt_tokens
        map_log["stream"] = prepared.conversation_request.stream
        if not self._backend.is_ready():
            error = ServiceError("the model is starting", self.STATUS_UNAVAILABLE, "overloaded_error")
            self._finish_log(map_log, start_time, error.status_code, "rejected", None, str(error))
            return self._with_request_id(self._error_response(protocol, error), request_id)
        if prepared.conversation_request.stream:
            keepalive = self.KEEPALIVE_ANTHROPIC if protocol.is_anthropic else self.KEEPALIVE_OPENAI
            media_type = "text/event-stream"
        else:
            keepalive = self.KEEPALIVE_JSON
            media_type = "application/json"
        body_iter = self._relay_body(prepared, map_log, start_time, keepalive)
        return self._with_request_id(StreamingResponse(body_iter, media_type=media_type), request_id)

    def _prepare(
        self,
        protocol: Protocol,
        body: bytes,
        request_id: str,
    ) -> PreparedRequest:
        """Convert, render and encode a request, and resolve its images."""
        try:
            protocol_request = protocol.request_type(body)
        except ValueError as error:
            raise ServiceError(str(error), self.STATUS_BAD_REQUEST, "invalid_request_error") from error
        model = protocol_request.model
        converted = protocol_request.convert(self._options)
        rendered = self._encoding.render_conversation(converted.conversation)
        list_token_ids = self._encoding.encode(converted.conversation)
        list_images = []
        image_token_adjustment = 0
        if rendered.image_sources:
            try:
                resolver = ImageResolver(ReqwestImageFetcher(), OpenCvImagePreprocessor())
                multimodal = resolver.resolve(rendered.image_sources, ImageQuota())
                image_token_adjustment = multimodal.image_token_adjustment()
            except ImageError as error:
                is_server_fault = error.kind in self.SET_SERVER_IMAGE_ERRORS
                raise ServiceError(
                    str(error),
                    self.STATUS_INTERNAL if is_server_fault else self.STATUS_BAD_REQUEST,
                    "api_error" if is_server_fault else "invalid_request_error",
                ) from error
            except CalcResizeError as error:
                raise ServiceError(str(error), self.STATUS_INTERNAL, "api_error") from error
            list_images = multimodal.images
        prompt_tokens = len(list_token_ids) + image_token_adjustment
        max_tokens = converted.resolve_max_tokens(prompt_tokens, self._config.context_limit)
        thinking_stage = converted.parsing_options.thinking_initial_stage
        conversation = converted.conversation
        has_tool_prompt = bool(conversation.tools) and conversation.tool_choice != "none"
        return PreparedRequest(
            protocol=protocol,
            model=model,
            conversation_request=converted,
            generation=GenerationRequest(
                request_id=request_id,
                list_token_ids=list_token_ids,
                list_images=list_images,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                starts_in_reasoning=thinking_stage is not None and thinking_stage.starts_in_reasoning(),
                inference_options=converted.inference_options,
                is_answer_kept=not conversation.thinking_mode or has_tool_prompt,
            ),
        )

    async def _protocol_body(self, prepared: PreparedRequest) -> AsyncIterator[str]:
        """Turn the backend's chunks into the protocol's SSE frames or JSON body."""
        protocol = prepared.protocol
        response_id = uuid.uuid4().hex
        model = prepared.model or self._config.served_model_name
        is_stream = prepared.conversation_request.stream
        generator = protocol.request_type.chunk_generator(prepared.conversation_request, response_id, model)
        processor = StreamProcessor(generator, prepared.conversation_request.parsing_options, self._tokenizer)
        response = None if is_stream else protocol.response_type(response_id, model, int(time.time()), 0, 0)
        inference = self._backend.generate(prepared.generation)
        try:
            while not processor.finished:
                try:
                    chunk = await anext(inference)
                except StopAsyncIteration:
                    list_outputs = processor.finish()
                else:
                    list_outputs = processor.push(chunk)
                for output in list_outputs:
                    if is_stream:
                        event = protocol.response_type.sse_event_name(output)
                        prefix = f"event: {event}\n" if event is not None else ""
                        yield f"{prefix}data: {output.to_json()}\n\n"
                    else:
                        response.accumulate(output)
            if is_stream:
                done = protocol.response_type.sse_done_data()
                if done is not None:
                    yield f"data: {done}\n\n"
            else:
                yield response.to_json()
        finally:
            with CancelScope(shield=True):
                await inference.aclose()
            processor.close()

    async def _relay_body(
        self,
        prepared: PreparedRequest,
        map_log: dict,
        start_time: float,
        keepalive: str,
    ) -> AsyncIterator[str]:
        """Relay the protocol's SSE frames or JSON body, with keep-alives while the backend is silent.

        The response headers leave at once; a non-streaming body is preceded by
        newlines, which JSON parsers skip, so idle proxies keep the connection.
        """
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        source = self._protocol_body(prepared)
        pump = asyncio.create_task(self._pump(source, queue))
        usage = None
        state = "disconnected"
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(queue.get(), timeout=self._config.heartbeat_seconds)
                except TimeoutError:
                    yield keepalive
                    continue
                if frame is None:
                    break
                usage = self._extract_usage(frame) or usage
                yield frame
            state = "completed"
            await pump
        except Exception as error:
            state = f"error: {error}"
            raise
        finally:
            with CancelScope(shield=True):
                if not pump.done():
                    pump.cancel()
                    await asyncio.gather(pump, return_exceptions=True)
                await source.aclose()
            self._finish_log(map_log, start_time, 200, state, usage)

    @staticmethod
    async def _pump(
        source: AsyncIterator[str],
        queue: asyncio.Queue,
    ) -> None:
        """Move frames from the protocol body into the relay queue, then a None."""
        try:
            async for frame in source:
                await queue.put(frame)
        finally:
            await queue.put(None)

    def _check_auth(
        self,
        request: Request,
        protocol: Protocol,
    ) -> Response | None:
        """Return the protocol's 401 response when the request lacks the service key."""
        if self._config.api_key is None:
            return None
        authorization = request.headers.get("authorization", "")
        presented = authorization.removeprefix("Bearer ").strip() or request.headers.get("x-api-key", "")
        if presented == self._config.api_key:
            return None
        return self._error_response(
            protocol,
            ServiceError("invalid api key", self.STATUS_UNAUTHORIZED, "authentication_error"),
        )

    def _conversion_error_response(
        self,
        protocol: Protocol,
        error: ConversionError,
    ) -> Response:
        """Answer a recipe conversion error, in Anthropic's envelope on the Messages protocol."""
        if not protocol.is_anthropic:
            return Response(content=error.body, status_code=error.status_code, media_type="application/json")
        try:
            map_error = json.loads(error.body).get("error") or {}
        except (json.JSONDecodeError, AttributeError):
            map_error = {}
        if "message" not in map_error:
            map_error = {"message": str(error.body), "type": "invalid_request_error"}
        return self._error_response(
            protocol,
            ServiceError(map_error["message"], error.status_code, map_error.get("type") or "invalid_request_error"),
        )

    @staticmethod
    def _error_response(
        protocol: Protocol,
        error: ServiceError,
    ) -> Response:
        """Format an error in the protocol's own envelope."""
        if protocol.is_anthropic:
            content = {"type": "error", "error": {"type": error.error_type, "message": str(error)}}
        else:
            content = {"error": {"message": str(error), "type": error.error_type, "param": None, "code": None}}
        return JSONResponse(content, status_code=error.status_code)

    def _with_request_id(
        self,
        response: Response,
        request_id: str,
    ) -> Response:
        """Return the response with the request id header set."""
        response.headers[self.HEADER_REQUEST_ID] = request_id
        return response

    @staticmethod
    def _extract_usage(text: str) -> dict | None:
        """Read the usage object of a JSON body or of one SSE frame, if it carries one."""
        if '"usage"' not in text:
            return None
        payload = text.split("data: ", 1)[-1].strip() if text.startswith(("data:", "event:")) else text
        try:
            map_document = json.loads(payload)
        except json.JSONDecodeError:
            return None
        for map_holder in (map_document, map_document.get("response") or {}, map_document.get("message") or {}):
            if isinstance(map_holder, dict) and isinstance(map_holder.get("usage"), dict):
                return map_holder["usage"]
        return None

    def _finish_log(
        self,
        map_log: dict,
        start_time: float,
        status: int,
        state: str,
        usage: dict | None,
        error: str | None = None,
    ) -> None:
        """Write the request's access log line."""
        map_log["status"] = status
        map_log["state"] = state
        map_log["usage"] = usage
        map_log["error"] = error
        map_log["seconds"] = round(time.monotonic() - start_time, 4)
        self._logger.info(json.dumps(map_log, ensure_ascii=False))
