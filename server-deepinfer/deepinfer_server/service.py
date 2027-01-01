import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import re
import time
import uuid
import zlib
from collections.abc import AsyncIterator
from collections.abc import Awaitable
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace
from typing import TYPE_CHECKING
from anyio import CancelScope
from deepseek_recipe import CalcResizeError
from deepseek_recipe import ChatCompletionRequest
from deepseek_recipe import ChatCompletionResponse
from deepseek_recipe import Conversation
from deepseek_recipe import ConversionError
from deepseek_recipe import ConversionOptions
from deepseek_recipe import DeepseekV41Encoding
from deepseek_recipe import ImageError
from deepseek_recipe import ImageQuota
from deepseek_recipe import ImageResolver
from deepseek_recipe import InferenceChunk
from deepseek_recipe import MessagesRequest
from deepseek_recipe import MessagesResponse
from deepseek_recipe import ModelVersion
from deepseek_recipe import OpenCvImagePreprocessor
from deepseek_recipe import OutputConstraint
from deepseek_recipe import ReasoningContentBehavior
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
from deepinfer_server.body_errors import BodyErrors
from deepinfer_server.body_location import BodyLocator
from deepinfer_server.body_location import StringValue
from deepinfer_server.forced_tools import ForcedToolChoice
from deepinfer_server.latest_reminder import LatestReminders
from deepinfer_server.output_schema import OutputSchema
from deepinfer_server.structured_output_log import StructuredOutputLog
from deepinfer_server.output_schema import StrictTools
from deepinfer_server.thinking_usage import ThinkingTokens

if TYPE_CHECKING:
    from deepinfer_server.preparation import PreparationPool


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
        reasoning_content_behavior: on Chat Completions, fill_empty fills a thinking-mode assistant
            turn's missing reasoning_content; reject (the default) answers 400 where DeepSeek's API
            requires it passed back (after the last user message, with tool calls or tools).
            Responses and Messages always fill
        system_fingerprint: what every chat answer says in `system_fingerprint`; by default
            derived from the deployment, its commits and layout (`Service.fingerprint_of`)
        hold_decision_key: the bearer key of POST /v1/holds/{id}, which only the admitting gateway holds; None
            turns holding off, and a request sent with `x-hold-id` is refused
        hold_seconds: how long a held request waits for its decision, and a decision for its request
    """

    served_model_name: str
    list_model_aliases: list[str]
    api_key: str | None
    context_limit: int
    heartbeat_seconds: float
    deployment: str
    map_info: dict
    reasoning_content_behavior: str = "reject"
    system_fingerprint: str | None = None
    hold_decision_key: str | None = None
    hold_seconds: float = 15.0


class DestinationFilter:
    """The addresses the image fetcher may connect to: global unicast only.

    The fetcher asks about every resolved address of an image URL's host and of each
    redirect target before it connects, so a name resolving to an internal address is
    refused as an address literal is. IPv4-mapped IPv6 addresses are judged as IPv4.
    """

    LIST_BLOCKED_IPV4 = [
        ipaddress.ip_network(cidr)
        for cidr in (
            "0.0.0.0/8",  # this network, the unspecified address
            "10.0.0.0/8",  # private
            "100.64.0.0/10",  # carrier-grade NAT, cloud metadata such as 100.100.100.200
            "127.0.0.0/8",  # loopback
            "169.254.0.0/16",  # link-local, cloud metadata 169.254.169.254
            "172.16.0.0/12",  # private
            "192.0.0.0/24",  # IETF protocol assignments
            "192.0.2.0/24",  # documentation
            "192.88.99.0/24",  # 6to4 relay anycast
            "192.168.0.0/16",  # private
            "198.18.0.0/15",  # benchmarking
            "198.51.100.0/24",  # documentation
            "203.0.113.0/24",  # documentation
            "224.0.0.0/4",  # multicast
            "240.0.0.0/4",  # reserved, limited broadcast
        )
    ]
    # IPv6 is allowed only inside global unicast, which leaves out ::, ::1, fc00::/7, fe80::/10,
    # ff00::/8 and the NAT64 prefix 64:ff9b::/96
    IPV6_GLOBAL_UNICAST = ipaddress.ip_network("2000::/3")
    LIST_BLOCKED_IPV6 = [
        ipaddress.ip_network(cidr)
        for cidr in (
            "2001::/23",  # IETF protocol assignments, Teredo among them
            "2001:db8::/32",  # documentation
            "2002::/16",  # 6to4, which can carry any IPv4 address
            "3fff::/20",  # documentation
        )
    ]

    @classmethod
    def allows(
        cls,
        _host: str,
        address: str,
    ) -> bool:
        """Whether the fetcher may connect to one resolved address.

        Args:
            _host: the host of the image URL or redirect target
            address: one address it resolved to, such as "10.0.0.1"

        Returns:
            True for a global unicast address, False for anything else or an unreadable address
        """
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            return False
        if ip.version == 6 and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if ip.version == 4:
            is_blocked = any(ip in network for network in cls.LIST_BLOCKED_IPV4)
        else:
            is_blocked = ip not in cls.IPV6_GLOBAL_UNICAST or any(ip in network for network in cls.LIST_BLOCKED_IPV6)
        return not is_blocked and ip.is_global and not ip.is_multicast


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
        conversation_request: the recipe's converted request; from a preparation process, only what the answer's
            format depends on (`Service.settings_body`)
        generation: what the backend receives
        wait_seconds: how long it waited for a free preparation process; None when the service prepared it itself
    """

    protocol: Protocol
    model: str
    conversation_request: object
    generation: GenerationRequest
    wait_seconds: float | None = None


_CLIENT_GONE = object()
"""What `_first_item` returns when the client disconnected before the headers."""


@dataclass
class _HoldEntry:
    """One hold id: its decision once made, whether a request waits on it, and when an unclaimed decision lapses."""

    decision: asyncio.Future
    expires_at: float
    is_waited: bool = False


class HoldConflict(Exception):
    """The other decision for a hold id already decided."""


class HoldsFull(Exception):
    """No room for another held request or recorded decision."""


class Holds:
    """Held requests and their admission decisions, by hold id, on the service's event loop.

    A held request waits for its id's decision after preparation; a decision that arrives first is kept until its
    request comes or `hold_seconds` pass. Waiting requests and kept decisions together are at most `max_entries`.
    """

    SET_DECISIONS = frozenset({"go", "cancel"})

    def __init__(self, max_entries: int) -> None:
        self._max_entries = max_entries
        self._map_entries: dict[str, _HoldEntry] = {}

    def is_waiting(self, hold_id: str) -> bool:
        entry = self._map_entries.get(hold_id)
        return entry is not None and entry.is_waited and not entry.decision.done()

    def decide(self, hold_id: str, decision: str, now: float, lapse_seconds: float) -> str:
        """Record `decision` for `hold_id`: "applied" when its request is waiting, else "recorded".

        Raises:
            HoldConflict: the id already has the other decision
            HoldsFull: the id is new and there is no room
        """
        entry = self._entry(hold_id, now, lapse_seconds)
        if entry.decision.done():
            if entry.decision.result() != decision:
                raise HoldConflict(hold_id)
        else:
            entry.decision.set_result(decision)
        return "applied" if entry.is_waited else "recorded"

    async def decided(self, hold_id: str, decision: str, now: float, lapse_seconds: float) -> str:
        """`decide`, as the service asks for it: with several fronts the holds are in another process (`FrontHolds`)."""
        return self.decide(hold_id, decision, now, lapse_seconds)

    async def wait(
        self,
        hold_id: str,
        now: float,
        seconds: float,
        gone: Callable[[], Awaitable[None]],
    ) -> str:
        """Wait for `hold_id`'s decision: "go", "cancel", "expired" (none in `seconds`), "gone" (the client went
        first), "in_use" (another request waits on the id) or "full" (no room for a new id)."""
        try:
            entry = self._entry(hold_id, now, seconds)
        except HoldsFull:
            return "full"
        if entry.is_waited:
            return "in_use"
        entry.is_waited = True
        watch = asyncio.ensure_future(gone())
        try:
            done, _ = await asyncio.wait({entry.decision, watch}, timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
            if entry.decision in done:
                return entry.decision.result()
            return "gone" if watch in done else "expired"
        finally:
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)
            if self._map_entries.get(hold_id) is entry:
                del self._map_entries[hold_id]

    def _entry(self, hold_id: str, now: float, lapse_seconds: float) -> _HoldEntry:
        """The id's entry, made if new (or lapsed) after dropping lapsed decisions nobody waits on."""
        entry = self._map_entries.get(hold_id)
        if entry is not None and (entry.is_waited or entry.expires_at > now):
            return entry
        for lapsed in [key for key, value in self._map_entries.items() if not value.is_waited and value.expires_at <= now]:
            del self._map_entries[lapsed]
        if len(self._map_entries) >= self._max_entries:
            raise HoldsFull(hold_id)
        entry = _HoldEntry(decision=asyncio.get_running_loop().create_future(), expires_at=now + lapse_seconds)
        self._map_entries[hold_id] = entry
        return entry


@dataclass(frozen=True)
class _PumpFailure:
    """The error a protocol body failed with, queued in place of its next frame."""

    error: BaseException


class _Relay:
    """A protocol body moved into a queue by a task of its own: frames, then a `_PumpFailure` if it fails, then None."""

    def __init__(self, source: AsyncIterator[str]) -> None:
        self.source = source
        self.queue: asyncio.Queue = asyncio.Queue()
        self.pump = asyncio.create_task(self._pump())

    async def _pump(self) -> None:
        try:
            async for frame in self.source:
                await self.queue.put(frame)
        except Exception as error:
            await self.queue.put(_PumpFailure(error))
        finally:
            await self.queue.put(None)

    async def close(self) -> None:
        """Stop the pump and close the body, which ends the backend's request."""
        with CancelScope(shield=True):
            if not self.pump.done():
                self.pump.cancel()
            await asyncio.gather(self.pump, return_exceptions=True)
            await self.source.aclose()


class _ResponsesTracker:
    """What a Responses stream has sent so far, for the `response.failed` that ends it: the response object of its last
    `response.created` or `response.in_progress`, and its last sequence number."""

    RE_SEQUENCE = re.compile(r'"sequence_number":(\d+)')

    def __init__(self) -> None:
        self._response: dict | None = None
        self._sequence = -1

    def read(self, list_frames: list[str]) -> None:
        for frame in list_frames:
            for match in self.RE_SEQUENCE.finditer(frame):
                self._sequence = max(self._sequence, int(match.group(1)))
            if '"response":{' not in frame:
                continue
            for event in frame.split("\n\n"):
                data = event.partition("data: ")[2]
                if '"type":"response.created"' in data or '"type":"response.in_progress"' in data:
                    try:
                        self._response = json.loads(data)["response"]
                    except (ValueError, KeyError):
                        continue

    def next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def failed_response(self, message: str, model: str) -> dict:
        """The response object, failed with `message`; a minimal one when none was sent yet."""
        map_response = dict(self._response) if self._response is not None else {
            "id": uuid.uuid4().hex,
            "object": "response",
            "created_at": int(time.time()),
            "model": model,
            "output": [],
        }
        map_response["status"] = "failed"
        map_response["error"] = {"code": "server_error", "message": message}
        return map_response


class ServiceError(Exception):
    """A request failure the service answers with an HTTP status of its own choice.

    Attributes:
        status_code: the HTTP status
        error_type: the error type of the protocol's envelope
        param: the request parameter at fault, which the OpenAI envelope names
        detail: what only the access log records, such as the image fetcher's own error
        code: the error code the OpenAI envelope carries, None for most errors
    """

    def __init__(
        self,
        message: str,
        status_code: int,
        error_type: str,
        param: str | None = None,
        detail: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.param = param
        self.detail = detail
        self.code = code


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
    # where the service's own time went before the response's headers, in Server-Timing syntax (milliseconds): `body`
    # waiting for the request body, `prepare` converting, rendering and encoding it, `first` from then to the first
    # frame (for a stream, the engine has taken the request; for a JSON answer, its first byte). A gateway in front can
    # fold it into its own Server-Timing.
    HEADER_TIMING = "x-engine-timing"
    # a request sent ahead of its admission: prepared, then held without generating until POST /v1/holds/{id}
    HEADER_HOLD_ID = "x-hold-id"
    RE_HOLD_ID = re.compile(r"[A-Za-z0-9_-]{16,64}")
    MAX_HOLDS = 1024
    DIGEST_OFF_LOOP_BYTES = 256 * 1024
    # a gzip body decodes to at most this many bytes, as many as the gateway sends plain
    MAX_DECODED_BODY_BYTES = 32 * 1024 * 1024
    SET_IDENTITY_ENCODINGS = frozenset({"", "identity"})
    STATUS_TOO_LARGE = 413
    STATUS_UNSUPPORTED_MEDIA = 415
    STATUS_UNAUTHORIZED = 401
    STATUS_INTERNAL = 500
    STATUS_BAD_REQUEST = 400
    STATUS_UNPROCESSABLE = 422
    STATUS_UNAVAILABLE = 503
    STATUS_NOT_FOUND = 404
    STATUS_CONFLICT = 409
    STATUS_GATEWAY_TIMEOUT = 504
    ENGINE_STARTING_MESSAGE = "the model is starting"
    ENGINE_FAILED_MESSAGE = "the engine failed while serving the request"
    # a BackendError's words for an engine that cannot take requests yet; every refusal of one request (ADD_REFUSED:
    # sampling limits, a token id out of range, a handoff the completion rank rejects for the same) is deterministic,
    # so it is a failure, not something a retry gets past
    LIST_RETRYABLE_MARKERS = ["the engine is starting"]
    DISCONNECT_POLL_SECONDS = 0.25
    SET_SERVER_IMAGE_ERRORS = {"Client", "TokenBudget"}
    IMAGE_UNSUPPORTED_MESSAGE = (
        "You have uploaded an unsupported image. Please make sure your image is valid and has one of the "
        "following formats: webp, png, jpeg, and gif."
    )
    # Fetch, FetchStatus and DestinationRejected share one text, so a reply never tells whether
    # a host resolved, answered, or resolved to an address the filter refuses
    IMAGE_FETCH_MESSAGE = "An image could not be downloaded from its URL; only public internet addresses are fetched."
    IMAGE_TOKEN_BUDGET_MESSAGE = "An image could not be fitted into the image token budget."
    MAP_IMAGE_ERROR_MESSAGES = {
        "Unsupported": "An image operation is not supported by this deployment.",
        "UrlTooLong": "An image URL is longer than the limit allows.",
        "InvalidUrl": "An image URL is invalid: it must be an http or https URL.",
        "TooManyImages": "The request carries more images than the limit allows.",
        "ImageTooLarge": "An image is larger than the limit allows.",
        "TotalSizeTooLarge": "The request's images together are larger than the limit allows.",
        "InvalidDataUrl": IMAGE_UNSUPPORTED_MESSAGE,
        "EmptyImage": IMAGE_UNSUPPORTED_MESSAGE,
        "UnsupportedMediaType": IMAGE_UNSUPPORTED_MESSAGE,
        "ImageDimensionsTooLarge": IMAGE_UNSUPPORTED_MESSAGE,
        "Decode": IMAGE_UNSUPPORTED_MESSAGE,
        "Resize": IMAGE_UNSUPPORTED_MESSAGE,
        "Encode": IMAGE_UNSUPPORTED_MESSAGE,
        "EncodeFailed": IMAGE_UNSUPPORTED_MESSAGE,
        "TokenBudget": IMAGE_TOKEN_BUDGET_MESSAGE,
        "Fetch": IMAGE_FETCH_MESSAGE,
        "FetchStatus": IMAGE_FETCH_MESSAGE,
        "DestinationRejected": IMAGE_FETCH_MESSAGE,
        "Client": "The image fetcher is unavailable.",
    }
    IMAGE_ERROR_MESSAGE_DEFAULT = "An image in the request could not be used."
    MEDIA_NOT_SERVED_MESSAGE = "Video and audio input are not supported by this model; send text and images only."
    # the content-part types of video and audio in Chat (video_url, input_audio), Responses (input_video, input_audio)
    # and Messages (video, audio), which the recipe's request types reject as unknown variants
    # the recipe's rejection of a body that is JSON but does not fit the request type
    RE_UNKNOWN_VARIANT = re.compile(r"^invalid request body: (unknown variant `(.*?)`, expected .*)$", re.DOTALL)
    LOCATE_SENTINEL = "deepinfer-locate"
    RE_ERROR_POSITION = re.compile(r" at line (\d+) column (\d+)$")
    MAX_LOCATE_CANDIDATES = 8
    RE_CHAT_ROLE_PATH = re.compile(r"^messages\[\d+\]\.role$")
    CHAT_ROLES_EXPECTED = "expected one of `system`, `user`,"
    # DeepSeek's API lists its Chat roles in this order
    CHAT_ROLES_EXPECTED_WITH_DEVELOPER = "expected one of `system`, `developer`, `user`,"
    MESSAGES_ROLES_EXPECTED = "expected one of `user`, `assistant`, `system`"
    MESSAGES_ROLES_EXPECTED_WITH_REMINDER = "expected one of `user`, `assistant`, `system`, `latest_reminder`"
    BODY_DATA_ERROR_PREFIX = "Failed to deserialize the JSON body into the target type: "
    RE_MEDIA_NOT_SERVED = re.compile(r"unknown variant `(video_url|video|input_video|input_audio|audio|audio_url)`")
    IMAGES_NOT_SERVED_MESSAGE = "Image input is not supported by this deployment; send the request without images."
    LOGPROBS_NOT_SERVED_MESSAGE = "{param} is not supported by this deployment, which returns no token log probabilities."
    PENALTY_NOT_SERVED_MESSAGE = "{param} is not supported by this deployment, which applies no repetition penalties."
    # the Anthropic Messages API takes temperature in [0, 1]; the recipe's shared check is the OpenAI range [0, 2]
    MESSAGES_TEMPERATURE_MESSAGE = "Invalid temperature value, the valid range of temperature is [0, 1]"
    THINKING_TOOL_CHOICE_MESSAGE = "Thinking mode does not support this tool_choice"
    MESSAGES_FORMAT_TYPE_MESSAGE = "Invalid output_config.format type, the supported type is json_schema"
    MAP_REASONING_CONTENT_BEHAVIORS = {
        "fill_empty": ReasoningContentBehavior.FillEmpty,
        "reject": ReasoningContentBehavior.Reject,
    }
    KEEPALIVE_OPENAI = ": keep-alive\n\n"
    KEEPALIVE_ANTHROPIC = 'event: ping\ndata: {"type": "ping"}\n\n'
    KEEPALIVE_JSON = "\n"
    LOGGER_NAME = "deepinfer_server.access"

    def __init__(
        self,
        config: ServiceConfig,
        backend: InferenceBackend,
        tokenizer: Tokenizer,
        holds: "Holds | None" = None,
        num_fronts: int = 0,
    ) -> None:
        """
        Args:
            config: how the service answers
            backend: the engine
            tokenizer: the model's
            holds: where held requests wait; the service's own by default, shared ones when it is one of several fronts
            num_fronts: how many front processes the service is one of, for GET /info; 0 when it is the only process
        """
        self._config = config
        self._num_fronts = num_fronts
        self._backend = backend
        self._tokenizer = tokenizer
        self._holds = Holds(self.MAX_HOLDS) if holds is None else holds
        self._encoding = DeepseekV41Encoding().with_tokenizer(tokenizer)
        reasoning_content_behavior = self.MAP_REASONING_CONTENT_BEHAVIORS.get(config.reasoning_content_behavior)
        if reasoning_content_behavior is None:
            raise ValueError(
                f"reasoning_content_behavior must be one of {sorted(self.MAP_REASONING_CONTENT_BEHAVIORS)}, "
                f"not {config.reasoning_content_behavior!r}"
            )
        # The behaviour applies to Chat Completions, DeepSeek's own API, which answers 400. The
        # Responses API is not DeepSeek's, and its clients may pass reasoning back only as
        # encrypted_content, which the conversion does not read; the Messages API keeps the fill
        # too. Both always fill.
        self._options = ConversionOptions().with_reasoning_content_behavior(reasoning_content_behavior)
        self._options_filled = ConversionOptions().with_reasoning_content_behavior(ReasoningContentBehavior.FillEmpty)
        for model_id in [config.served_model_name, *config.list_model_aliases]:
            self._options = self._options.with_model_alias(model_id, ModelVersion.DeepseekV41Flash)
            self._options_filled = self._options_filled.with_model_alias(model_id, ModelVersion.DeepseekV41Flash)
        # DeepSeek's chat answers name the serving setup as a string; null was all this service said
        self._system_fingerprint = config.system_fingerprint or self.fingerprint_of(
            config.served_model_name,
            config.deployment,
            backend.describe(),
            *(
                f"{key}={config.map_info[key]}"
                for key in ("deepinfer_commit", "recipe_commit", "layout")
                if config.map_info.get(key) is not None
            ),
        )
        # clients supply image URLs, so the fetcher connects only to public addresses
        self._image_fetcher = ReqwestImageFetcher().with_destination_filter(DestinationFilter.allows)
        self._logger = logging.getLogger(self.LOGGER_NAME)
        self._structured_output_log = StructuredOutputLog()
        self._preparation: PreparationPool | None = None

    def preparation_config(self) -> ServiceConfig:
        """This service's configuration for its preparation processes: the same prompts and fingerprint, no keys."""
        return replace(self._config, api_key=None, hold_decision_key=None, system_fingerprint=self._system_fingerprint)

    def prepare_in(self, preparation: "PreparationPool") -> None:
        """Have requests prepared by the pool's processes from now on, and here only those no process can take."""
        self._preparation = preparation

    @classmethod
    def protocol_named(cls, name: str) -> Protocol:
        """The protocol of this name."""
        return next(protocol for protocol in cls.LIST_PROTOCOLS if protocol.name == name)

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
        app.add_api_route("/v1/messages/count_tokens", self._count_tokens, methods=["POST"])
        app.add_api_route("/v1/models", self._list_models, methods=["GET"])
        app.add_api_route("/health", self._health, methods=["GET"])
        app.add_api_route("/info", self._info, methods=["GET"])
        app.add_api_route("/flush_cache", self._flush_cache, methods=["POST"])
        app.add_api_route("/v1/holds/{hold_id}", self._decide_hold, methods=["POST"])
        return app

    @staticmethod
    def fingerprint_of(*list_parts: str) -> str:
        """A `system_fingerprint`: fp_ and 16 hex digits of the parts' hash, which change with any part."""
        return "fp_" + hashlib.sha256("|".join(list_parts).encode()).hexdigest()[:16]

    async def _count_tokens(self, request: Request) -> Response:
        """Count a Messages request's input tokens as its prompt is encoded: Anthropic's count_tokens.

        The count is the `input_tokens` the same request's answer would report before any cache
        read. Nothing is generated; what the backend cannot serve is refused as for /v1/messages.
        """
        protocol = self.LIST_PROTOCOLS[2]
        request_id = request.headers.get(self.HEADER_REQUEST_ID) or f"req-{uuid.uuid4().hex}"
        map_log = {
            "request_id": request_id,
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "protocol": "messages_count_tokens",
            "path": "/v1/messages/count_tokens",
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
        try:
            body = await self._decoded_body(request, body, map_log)
            prepared = await run_in_threadpool(self._prepare, protocol, body, request_id)
        except ConversionError as error:
            self._finish_log(map_log, start_time, error.status_code, "rejected", None, str(error.body))
            return self._with_request_id(self._conversion_error_response(protocol, error), request_id)
        except ServiceError as error:
            self._finish_log(map_log, start_time, error.status_code, "rejected", None, error.detail or str(error))
            return self._with_request_id(self._error_response(protocol, error), request_id)
        map_log["prompt_tokens"] = prepared.generation.prompt_tokens
        self._finish_log(map_log, start_time, 200, "counted", None)
        return self._with_request_id(JSONResponse({"input_tokens": prepared.generation.prompt_tokens}), request_id)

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
                # with several fronts, those of the front that answers
                "prepare_processes": self._preparation.report() if self._preparation is not None else None,
                "front_processes": self._num_fronts,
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
        hold_id = request.headers.get(self.HEADER_HOLD_ID)
        if hold_id is not None:
            map_log["hold_id"] = hold_id[:64]
            refusal = self._hold_refusal(hold_id)
            if refusal is not None:
                self._finish_log(map_log, start_time, refusal.status_code, "rejected", None, str(refusal))
                return self._with_request_id(self._error_response(protocol, refusal), request_id)
        body = await request.body()
        body_time = time.monotonic()
        map_log["request_bytes"] = len(body)
        map_log["body_seconds"] = round(body_time - start_time, 4)
        try:
            body = await self._decoded_body(request, body, map_log)
            map_log["request_sha256"] = await self._digest(body)
            prepared = await run_in_threadpool(self._prepare, protocol, body, request_id)
        except ConversionError as error:
            self._finish_log(map_log, start_time, error.status_code, "rejected", None, str(error.body))
            response = self._with_request_id(self._conversion_error_response(protocol, error), request_id)
            return self._with_timing(response, start_time, body_time, time.monotonic())
        except ServiceError as error:
            self._finish_log(map_log, start_time, error.status_code, "rejected", None, error.detail or str(error))
            response = self._with_request_id(self._error_response(protocol, error), request_id)
            return self._with_timing(response, start_time, body_time, time.monotonic())
        prepared_time = time.monotonic()
        map_log["prepare_seconds"] = round(prepared_time - start_time, 4)
        if prepared.wait_seconds is not None:
            map_log["prepare_wait_seconds"] = round(prepared.wait_seconds, 4)
        map_log["prompt_tokens"] = prepared.generation.prompt_tokens
        map_log["stream"] = prepared.conversation_request.stream
        self._structured_output_log.add(map_log, prepared.generation)
        held_time = None
        if hold_id is not None:
            # nothing reaches the backend before the admitting gateway's go
            outcome = await self._holds.wait(
                hold_id, prepared_time, self._config.hold_seconds, lambda: self._wait_for_disconnect(request)
            )
            held_time = time.monotonic()
            map_log["hold_seconds"] = round(held_time - prepared_time, 4)
            map_log["hold_outcome"] = outcome
            if outcome == "gone":
                self._finish_log(map_log, start_time, 499, "disconnected while held", None)
                return Response(status_code=499)
            if outcome != "go":
                error = self._hold_error(outcome)
                self._finish_log(map_log, start_time, error.status_code, "rejected", None, str(error))
                response = self._with_request_id(self._error_response(protocol, error), request_id)
                return self._with_timing(response, start_time, body_time, prepared_time, held_time=held_time)
        if not self._backend.is_ready():
            error = ServiceError("the model is starting", self.STATUS_UNAVAILABLE, "overloaded_error")
            self._finish_log(map_log, start_time, error.status_code, "rejected", None, str(error))
            response = self._with_request_id(self._error_response(protocol, error), request_id)
            return self._with_timing(response, start_time, body_time, prepared_time, held_time=held_time)
        if prepared.conversation_request.stream:
            keepalive = self.KEEPALIVE_ANTHROPIC if protocol.is_anthropic else self.KEEPALIVE_OPENAI
            media_type = "text/event-stream"
        else:
            keepalive = self.KEEPALIVE_JSON
            media_type = "application/json"
        relay = _Relay(self._protocol_body(prepared))
        # the headers wait for the first frame, which a stream sends once the engine has taken the request (the role
        # chunk, message_start, response.created, during the prefill, as DeepSeek's API does), or until a keep-alive is
        # due: a request the engine refuses or fails before either gets its own status instead of a 200 with an empty
        # body
        try:
            first = await self._first_item(relay, request, keepalive)
        except BaseException:
            await relay.close()
            raise
        if first is _CLIENT_GONE:
            await relay.close()
            self._finish_log(map_log, start_time, 499, "disconnected before the headers", None)
            return Response(status_code=499)
        first_time = time.monotonic()
        if isinstance(first, _PumpFailure):
            await relay.close()
            error = self._generation_error(first.error)
            self._finish_log(map_log, start_time, error.status_code, "failed", None, error.detail or str(error))
            response = self._with_request_id(self._error_response(protocol, error), request_id)
            return self._with_timing(response, start_time, body_time, prepared_time, first_time, held_time)
        body_iter = self._relay_body(prepared, relay, first, map_log, start_time, keepalive)
        response = self._with_request_id(StreamingResponse(body_iter, media_type=media_type), request_id)
        return self._with_timing(response, start_time, body_time, prepared_time, first_time, held_time)

    def _prepare(
        self,
        protocol: Protocol,
        body: bytes,
        request_id: str,
    ) -> PreparedRequest:
        """Prepare a request: in a preparation process when the service has them and one can take it, else here."""
        if self._preparation is not None:
            preparation = self._preparation.prepare(protocol.name, body, request_id, self._backend)
            if preparation is not None:
                return PreparedRequest(
                    protocol=protocol,
                    model=preparation.model,
                    conversation_request=protocol.request_type(preparation.settings_body).convert(
                        self._conversion_options(protocol)
                    ),
                    generation=preparation.generation,
                    wait_seconds=preparation.wait_seconds,
                )
        prepared, _ = self.prepare_here(protocol, body, request_id)
        return prepared

    def _conversion_options(self, protocol: Protocol) -> ConversionOptions:
        """The recipe's conversion options of one protocol."""
        return self._options if protocol.name == "chat_completions" else self._options_filled

    def settings_body(self, protocol: Protocol, body: bytes, converted: object) -> bytes:
        """A body that converts to the same answer settings as `body`, which converted to `converted`.

        The answer's format depends on the converted request, but not on its messages: `body` with one short message
        for all of them does, which costs next to nothing to convert again. `body` itself is returned where that does
        not hold: the last message of a prefix continuation decides where the answer starts, and the tools a Responses
        `tool_search_output` found name their calls.
        """
        try:
            map_body = json.loads(body)
            if protocol.name == "responses":
                list_items = map_body.get("input")
                if isinstance(list_items, list) and any(
                    isinstance(item, dict) and item.get("type") == "tool_search_output" for item in list_items
                ):
                    # what they add is not among the settings Python can compare
                    return body
                map_body["input"] = self.SETTINGS_MESSAGE
            else:
                map_body["messages"] = [{"role": "user", "content": self.SETTINGS_MESSAGE}]
                if protocol.is_anthropic:
                    map_body.pop("system", None)
            small_body = json.dumps(map_body).encode()
            small = protocol.request_type(small_body).convert(self._conversion_options(protocol))
        except (ConversionError, ValueError, RecursionError):
            return body
        return small_body if self._answer_settings(small) == self._answer_settings(converted) else body

    # a JSON response format requires the word in the prompt
    SETTINGS_MESSAGE = "json"

    @staticmethod
    def _answer_settings(converted: object) -> tuple:
        """What of a converted request decides how its answer is parsed and formatted, as far as Python sees it."""
        parsing = converted.parsing_options
        return (
            converted.stream,
            converted.conversation.thinking_mode,
            parsing.parse_tool_calls,
            parsing.starts_in_tool_calls,
            parsing.parse_json_output,
            parsing.thinking_initial_stage,
            parsing.stop_sequences,
        )

    def prepare_here(
        self,
        protocol: Protocol,
        body: bytes,
        request_id: str,
    ) -> tuple[PreparedRequest, bytes]:
        """Convert, render and encode a request, and resolve its images.

        What the backend cannot serve is refused here with a 400, before any image is fetched
        and before the response starts, rather than dropped or failed mid-stream.

        Returns:
            the prepared request, and the body that was converted, as this service rewrote it
        """
        body_sent = body
        # a key given twice: json.loads keeps the last, so the recipe never sees it; serde refuses it
        duplicate_error = None
        is_duplicate_yielding = False
        if BodyErrors.has_duplicate_key(body_sent):
            answer = BodyErrors(protocol.name, lambda b: protocol.request_type(self._recipe_body(protocol, b))).duplicate(
                body_sent
            )
            if answer is not None:
                duplicate_error = ServiceError(
                    answer.message, answer.status, "invalid_request_error", code="invalid_request_error"
                )
                is_duplicate_yielding = answer.yields_on_tie
                # serde stops at the duplicate, having read the first copy of each key above it: a fault the recipe
                # finds in a later copy is never reached, so it reads the first copies, as the walk placed them
                body = json.dumps(json.loads(body_sent, object_pairs_hook=BodyErrors.first_values)).encode()
        # drawn for each request, so no input a client sends can pass for it
        empty_marker = f"{self.EMPTY_INPUT_MARKER}-{uuid.uuid4().hex}"
        body = self._recipe_body(protocol, body, empty_marker)
        list_reminder_messages = self._reminder_messages(protocol, body)
        map_reminder_contents: dict[str, str] = {}
        if protocol.is_anthropic and list_reminder_messages is not None:
            # the recipe's Messages request has no reminder role: carry each through conversion as a marked user message
            map_reminder_body = json.loads(body)
            map_reminder_contents = LatestReminders.mark(map_reminder_body)
            body = json.dumps(map_reminder_body).encode()
        try:
            protocol_request = protocol.request_type(body)
        except ValueError as error:
            if self.RE_MEDIA_NOT_SERVED.search(str(error)):
                # a video or audio content part: the model reads text and images only
                raise ServiceError(self.MEDIA_NOT_SERVED_MESSAGE, self.STATUS_BAD_REQUEST, "invalid_request_error") from error
            first_error = self._first_body_error(protocol, str(error), body, body_sent, list_reminder_messages)
            raise self._earlier_error(duplicate_error, first_error, is_duplicate_yielding) from error
        if duplicate_error is not None:
            raise duplicate_error
        if protocol.is_anthropic and list_reminder_messages is not None:
            # a reminder that is not text is a deserialization error, which DeepSeek's API reports before the rest
            reminder_type_error = LatestReminders(True).type_error(list_reminder_messages, body_sent)
            if reminder_type_error is not None:
                raise ServiceError(
                    reminder_type_error.message,
                    self.STATUS_UNPROCESSABLE,
                    "invalid_request_error",
                    code="invalid_request_error",
                )
        model = protocol_request.model
        map_body = self._fields_checked_here(protocol, body)
        options_conversion = self._conversion_options(protocol)
        converted_body = body
        tool_call_grammar = None
        forced = None
        try:
            converted = protocol_request.convert(options_conversion)
        except ConversionError as error:
            # thinking mode with a named or required tool_choice: think, then call, as DeepSeek's API does
            forced = (
                ForcedToolChoice.from_body(protocol.name, body)
                if str(error) == self.THINKING_TOOL_CHOICE_MESSAGE
                else None
            )
            if forced is None:
                raise
            converted_body = forced.body
            converted = protocol.request_type(converted_body).convert(options_conversion)
            tool_call_grammar = forced.grammar()
        if protocol.name == "messages" and tool_call_grammar is None and not converted.conversation.thinking_mode:
            # Messages `any` outside thinking mode forces a call, as DeepSeek's documents say; the recipe reads it as
            # auto, and its prompt stays
            forced = ForcedToolChoice.from_messages_any(body)
            if forced is not None:
                tool_call_grammar = forced.grammar()
        options = converted.inference_options
        output_constraint = self._messages_output_constraint(protocol, map_body, model)
        if tool_call_grammar is not None:
            # a forced call's answer is the call: a Messages output_config.format has no text left to shape
            output_constraint = None
        if b'"strict"' in body:
            tool_call_grammar = self._strict_tool_grammar(options.output_constraint, forced) or tool_call_grammar
        constraint = options.output_constraint or output_constraint
        enforced_schema = None
        if constraint is not None and constraint.kind == "json" and constraint.schema:
            enforced_schema = OutputSchema.enforceable(constraint.schema)
        if (options.logprobs or options.top_logprobs is not None) and not self._backend.serves_logprobs():
            param = "logprobs" if options.top_logprobs is None else "top_logprobs"
            raise ServiceError(
                self.LOGPROBS_NOT_SERVED_MESSAGE.format(param=param),
                self.STATUS_BAD_REQUEST,
                "invalid_request_error",
                param=param,
            )
        if list_reminder_messages is not None:
            # after the conversion, whose errors (a reminder between a tool call and its result breaks the pairing)
            # DeepSeek's API reports first
            self._check_reminders(protocol, list_reminder_messages, body_sent)
        prompt_conversation = converted.conversation
        if map_reminder_contents:
            prompt_conversation = LatestReminders.restore(prompt_conversation, map_reminder_contents)
        if protocol.name == "responses":
            prompt_conversation = self._prompt_without_marker(prompt_conversation, empty_marker)
        rendered = self._encoding.render_conversation(prompt_conversation)
        if rendered.image_sources and not self._backend.serves_images():
            if not self._backend.is_ready():
                # under P/D whether images are served is known once the completion ranks report; until then, as text
                raise ServiceError("the model is starting", self.STATUS_UNAVAILABLE, "overloaded_error")
            raise ServiceError(self.IMAGES_NOT_SERVED_MESSAGE, self.STATUS_BAD_REQUEST, "invalid_request_error")
        list_token_ids = self._encoding.encode(prompt_conversation)
        list_images = []
        image_token_adjustment = 0
        if rendered.image_sources:
            try:
                resolver = ImageResolver(self._image_fetcher, OpenCvImagePreprocessor())
                multimodal = resolver.resolve(rendered.image_sources, ImageQuota())
                image_token_adjustment = multimodal.image_token_adjustment()
            except ImageError as error:
                raise self._image_error(error) from error
            except CalcResizeError as error:
                raise ServiceError(
                    self.IMAGE_TOKEN_BUDGET_MESSAGE,
                    self.STATUS_INTERNAL,
                    "api_error",
                    detail=f"CalcResizeError: {error}",
                ) from error
            list_images = multimodal.images
        prompt_tokens = len(list_token_ids) + image_token_adjustment
        max_tokens = converted.resolve_max_tokens(prompt_tokens, self._config.context_limit)
        thinking_stage = converted.parsing_options.thinking_initial_stage
        conversation = converted.conversation
        has_tool_prompt = bool(conversation.tools) and conversation.tool_choice != "none"
        prepared = PreparedRequest(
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
                system_fingerprint=self._system_fingerprint,
                output_constraint=output_constraint,
                sampling_adjustments=self._sampling_adjustments(protocol, map_body),
                ignore_eos=protocol.name == "chat_completions" and map_body.get("ignore_eos", False),
                tool_call_grammar=tool_call_grammar,
                enforced_schema=enforced_schema,
            ),
        )
        return prepared, converted_body

    async def _protocol_body(self, prepared: PreparedRequest) -> AsyncIterator[str]:
        """Turn the backend's chunks into the protocol's SSE frames or JSON body."""
        protocol = prepared.protocol
        response_id = uuid.uuid4().hex
        model = prepared.model or self._config.served_model_name
        is_stream = prepared.conversation_request.stream
        is_counting_thinking = protocol.is_anthropic and prepared.conversation_request.conversation.thinking_mode
        thinking_tokens = ThinkingTokens(self._tokenizer) if is_counting_thinking else None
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
                    list_outputs = self._push(processor, chunk, is_stream)
                if is_stream:
                    # the frames of one chunk leave as one write
                    list_frames = []
                    for output in list_outputs:
                        event = protocol.response_type.sse_event_name(output)
                        prefix = f"event: {event}\n" if event is not None else ""
                        data = output.to_json() if thinking_tokens is None else thinking_tokens.event(output.to_json())
                        list_frames.append(f"{prefix}data: {data}\n\n")
                    if list_frames:
                        yield "".join(list_frames)
                else:
                    for output in list_outputs:
                        response.accumulate(output)
            if is_stream:
                done = protocol.response_type.sse_done_data()
                if done is not None:
                    yield f"data: {done}\n\n"
            else:
                yield response.to_json() if thinking_tokens is None else thinking_tokens.body(response.to_json())
        finally:
            with CancelScope(shield=True):
                await inference.aclose()
            processor.close()

    @staticmethod
    def _developer_as_system(body: bytes) -> bytes:
        """The Chat body with each `developer` message made a `system` message, as DeepSeek's API reads it.

        The recipe's Chat request knows no developer role and rejects it; its Responses request already reads a
        developer message as a system one. A body without such a message, or that is not JSON, passes unchanged.
        """
        if b'"developer"' not in body:
            return body
        try:
            map_body = json.loads(body)
        except (ValueError, RecursionError):
            return body
        list_messages = map_body.get("messages") if isinstance(map_body, dict) else None
        if not isinstance(list_messages, list):
            return body
        is_changed = False
        for message in list_messages:
            if isinstance(message, dict) and message.get("role") == "developer":
                message["role"] = "system"
                is_changed = True
        # ASCII escapes keep a lone surrogate escaped, for the recipe to refuse as it would the original body
        return json.dumps(map_body).encode() if is_changed else body

    def _reminder_messages(self, protocol: Protocol, body: bytes) -> list | None:
        """The parsed `messages` of a Chat or Messages body that holds a latest_reminder message, None otherwise.

        Only a body that names the role is parsed, so most requests pay nothing.
        """
        if protocol.name not in ("chat_completions", "messages") or b'"latest_reminder"' not in body:
            return None
        try:
            map_body = json.loads(body)
        except (ValueError, RecursionError):
            return None
        list_messages = map_body.get("messages") if isinstance(map_body, dict) else None
        if not isinstance(list_messages, list):
            return None
        is_reminder = any(isinstance(m, dict) and m.get("role") == LatestReminders.ROLE for m in list_messages)
        return list_messages if is_reminder else None

    def _first_body_error(
        self,
        protocol: Protocol,
        message: str,
        body: bytes,
        body_sent: bytes,
        list_reminder_messages: list | None,
    ) -> ServiceError:
        """The error of a body the recipe could not read, or of a Messages reminder whose content is not text when that
        comes first in the body: serde stops at the first fault it meets, and the marked body hid the reminder's."""
        error = self._body_error(protocol, message, body, body_sent)
        if not protocol.is_anthropic or list_reminder_messages is None:
            return error
        reminder_error = LatestReminders(protocol.is_anthropic).type_error(list_reminder_messages, body_sent)
        if reminder_error is None:
            return error
        reminder_position = self._error_position(reminder_error.message)
        position = self._error_position(str(error))
        if reminder_position is None or (position is not None and position < reminder_position):
            # an error without a place (a body read two ways) cannot be ordered: the recipe's stands
            return error
        return ServiceError(reminder_error.message, self.STATUS_UNPROCESSABLE, "invalid_request_error", code="invalid_request_error")

    def _earlier_error(self, first: ServiceError | None, second: ServiceError, is_first_yielding: bool = False) -> ServiceError:
        """Of two body errors, the one serde meets first in body order: the one with the earlier position, or on a tie
        the second when the first yields (`BodyError.yields_on_tie`)."""
        if first is None:
            return second
        position_first = self._error_position(str(first))
        position_second = self._error_position(str(second))
        if position_second is None or position_first is None:
            return first
        if position_second < position_first or (is_first_yielding and position_second == position_first):
            return second
        return first

    @classmethod
    def _error_position(cls, message: str) -> tuple[int, int] | None:
        """The line and column a body error names, or None for one without."""
        match = cls.RE_ERROR_POSITION.search(message)
        return None if match is None else (int(match.group(1)), int(match.group(2)))

    def _check_reminders(self, protocol: Protocol, list_messages: list, body_sent: bytes) -> None:
        """Refuse a request whose reminders break DeepSeek's rules: 400, or 422 for a Messages reminder that is not text."""
        error = LatestReminders(protocol.is_anthropic).check(list_messages, body_sent)
        if error is None:
            return
        if error.is_body_error:
            raise ServiceError(error.message, self.STATUS_UNPROCESSABLE, "invalid_request_error", code="invalid_request_error")
        raise ServiceError(error.message, self.STATUS_BAD_REQUEST, "invalid_request_error", code="invalid_request_error")

    def _recipe_body(self, protocol: Protocol, body: bytes, empty_marker: str = "") -> bytes:
        """The body as the recipe reads it: on Chat, with developer messages made system messages; on Responses,
        without the typed message items of a role DeepSeek's API does not know, which it drops. `empty_marker` is the
        text of the placeholder an input left empty gets (`_without_unknown_role_items`)."""
        if protocol.name == "chat_completions":
            return self._developer_as_system(body)
        if protocol.name == "responses":
            return self._without_unknown_role_items(body, empty_marker or self.EMPTY_INPUT_MARKER)
        return body

    SET_RESPONSES_ROLES = {"user", "assistant", "system", "developer"}
    EMPTY_INPUT_MARKER = "\x00deepinfer-empty-input"

    @classmethod
    def _without_unknown_role_items(cls, body: bytes, empty_marker: str) -> bytes:
        """The Responses body without its `"type": "message"` items of an unknown role.

        DeepSeek's API drops such an item without an error (third probe: `latest_reminder` or `narrator`, typed, gives
        the token count of the request without it; fourth probe: a role of 1 too), while an untyped item of an unknown
        role is a 422. It checks that the input is not empty before it drops, so an input of dropped items only is
        served as an empty prompt (fourth probe, 2a and 2d: 3 input tokens; 2b, with instructions: 7). The recipe
        refuses an empty input, so such a body keeps only its instructions when it has some, and otherwise an input
        of `empty_marker`, the one user message `_prompt_without_marker` takes out again before rendering.
        """
        if b'"message"' not in body:
            return body
        try:
            map_body = json.loads(body)
        except (ValueError, RecursionError):
            return body
        list_input = map_body.get("input") if isinstance(map_body, dict) else None
        if not isinstance(list_input, list):
            return body
        list_kept = [
            item for item in list_input
            if not (isinstance(item, dict) and item.get("type") == "message"
                    and not (isinstance(item.get("role"), str) and item["role"] in cls.SET_RESPONSES_ROLES))
        ]
        if len(list_kept) == len(list_input):
            return body
        if list_kept or not list_input:
            map_body["input"] = list_kept
        elif isinstance(map_body.get("instructions"), str) and map_body["instructions"]:
            del map_body["input"]
        else:
            map_body["input"] = empty_marker
        return json.dumps(map_body).encode()

    @staticmethod
    def _prompt_without_marker(conversation: Conversation, empty_marker: str) -> Conversation:
        """The conversation without the user message that stands for an input left empty, as `restore` rebuilds one."""
        list_messages = [m for m in conversation.messages if not (m.role == "user" and m.content == empty_marker)]
        if len(list_messages) == len(conversation.messages):
            return conversation
        map_format = {}
        if conversation.response_schema is not None:
            map_format["response_schema"] = conversation.response_schema
        elif conversation.response_regex is not None:
            map_format["response_regex"] = conversation.response_regex
        elif conversation.response_format == "json_object":
            map_format["response_format"] = "json_object"
        return Conversation(
            list_messages,
            thinking_mode=conversation.thinking_mode,
            tools=conversation.tools,
            tool_choice=conversation.tool_choice,
            reasoning_effort=conversation.reasoning_effort,
            **map_format,
        )

    def _body_error(self, protocol: Protocol, message: str, body: bytes, body_sent: bytes) -> ServiceError:
        """The rejection of a body the recipe could not read into its request type.

        DeepSeek's API answers a value its request type does not know, such as `thinking.type` "auto", with a 422
        whose message names the value's path and the position just after it in the body the client sent, as
        serde_path_to_error and serde_json print them. The recipe's error has neither, so the value is found in that
        body. When it occurs more than once (`tool_choice` "auto" beside `thinking.type` "auto"), the occurrence at
        fault is the one that, replaced by another unknown value, draws the same error naming that value. When no
        single occurrence is found, or the error is of another kind, the request keeps the recipe's 400.

        This holds for every unknown variant the recipe reports, not only `thinking.type`: serde does the same for any
        field. The path is that of the JSON value, which matches serde_path_to_error for a plain field such as
        `thinking.type`; inside an internally tagged enum (a content part's or `tool_choice`'s `type`) no vendor sample
        has confirmed it yet.
        """
        match = self.RE_UNKNOWN_VARIANT.match(message)
        if match is None:
            # any other value the request type cannot read: a 422 (or the vendor's 400) naming its path and position
            answer = BodyErrors(protocol.name, protocol.request_type).answer(message, body, body_sent)
            if answer is None:
                return ServiceError(message, self.STATUS_BAD_REQUEST, "invalid_request_error")
            return ServiceError(answer.message, answer.status, "invalid_request_error", code="invalid_request_error")
        found = self._value_at_fault(protocol, message, match.group(2), body_sent)
        if found is None:
            return ServiceError(message, self.STATUS_BAD_REQUEST, "invalid_request_error")
        if protocol.name == "responses" and found.path.startswith("input["):
            # input is a string or a list of items, which serde reads whole: the vendor names `input`, at its end
            locator = BodyLocator(body_sent)
            _, end = locator.span(["input"])
            end = locator.after_field(end)
            line, column = locator.line_column(end)
            found = StringValue(path="input", value=found.value, line=line, column=column, start=found.start, end=end)
        path = "" if found.path == "." else f"{found.path}: "
        detail = match.group(1)
        if protocol.name == "chat_completions" and self.RE_CHAT_ROLE_PATH.match(found.path):
            # the recipe's Chat roles lack `developer`, which this service reads as system before the recipe parses
            detail = detail.replace(self.CHAT_ROLES_EXPECTED, self.CHAT_ROLES_EXPECTED_WITH_DEVELOPER, 1)
        elif protocol.name == "messages" and self.RE_CHAT_ROLE_PATH.match(found.path):
            # nor do its Messages roles name `latest_reminder`, which this service carries through itself
            detail = detail.replace(self.MESSAGES_ROLES_EXPECTED, self.MESSAGES_ROLES_EXPECTED_WITH_REMINDER, 1)
        return ServiceError(
            f"{self.BODY_DATA_ERROR_PREFIX}{path}{detail} at line {found.line} column {found.column}",
            self.STATUS_UNPROCESSABLE,
            "invalid_request_error",
            code="invalid_request_error",
        )

    def _value_at_fault(self, protocol: Protocol, message: str, value: str, body: bytes) -> StringValue | None:
        """The one occurrence of the unknown `value` in `body` that the recipe's error is about, or None."""
        locator = BodyLocator(body)
        # one more than the cap tells a body past it, without walking for every match
        list_found = locator.find(value, self.MAX_LOCATE_CANDIDATES + 1)
        if len(list_found) <= 1:
            return list_found[0] if list_found else None
        if len(list_found) > self.MAX_LOCATE_CANDIDATES:
            # one parse per candidate, on a request already refused: past the cap the recipe's 400 stands
            return None
        # the occurrence at fault is the one that, made another unknown value, is refused with the same message
        expected = message.replace(f"unknown variant `{value}`", f"unknown variant `{self.LOCATE_SENTINEL}`", 1)
        list_at_fault = []
        for found in list_found:
            try:
                protocol.request_type(self._recipe_body(protocol, locator.replace(found, self.LOCATE_SENTINEL)))
            except ValueError as error:
                if str(error) == expected:
                    list_at_fault.append(found)
        return list_at_fault[0] if len(list_at_fault) == 1 else None

    def _fields_checked_here(self, protocol: Protocol, body: bytes) -> dict:
        """Check the request fields the recipe's conversion lets through, and return the body when one is present.

        - Chat `presence_penalty`, `frequency_penalty`: the recipe range-checks them and drops them. A backend that
          applies them gets them (`_sampling_adjustments`); otherwise a non-zero penalty is refused rather than
          ignored, as log probabilities are. Only EXTENDED_CONTROLS_MODELS validate and forward `logit_bias`.
        - Messages `temperature`: above 1 is out of the Anthropic range; the recipe checks the OpenAI [0, 2].
        - Messages `output_config.format`: the recipe ignores it; `_messages_output_constraint` decodes under it. The
          schema deliberately stays out of the prompt: DeepSeek's API does not count it as input (32 tokens, not 166).
        The body is parsed only when it names one of these fields, so most requests pay nothing.
        """
        if protocol.name == "chat_completions":
            list_markers = [b'"presence_penalty"', b'"frequency_penalty"', b'"ignore_eos"']
            if self._config.served_model_name in self.EXTENDED_CONTROLS_MODELS:
                list_markers.extend(f'"{name}"'.encode() for name in self.EXTENDED_CONTROLS)
        elif protocol.name == "messages":
            list_markers = [b'"temperature"', b'"output_config"']
        else:
            return {}
        if not any(marker in body for marker in list_markers):
            return {}
        map_body = json.loads(body)
        if not isinstance(map_body, dict):
            return {}
        if protocol.name == "chat_completions" and "ignore_eos" in map_body and not isinstance(map_body["ignore_eos"], bool):
            raise ServiceError("ignore_eos must be a boolean", self.STATUS_BAD_REQUEST, "invalid_request_error", param="ignore_eos")
        if protocol.name == "chat_completions" and not self._backend.serves_sampling_adjustments():
            for name in ("presence_penalty", "frequency_penalty"):
                value = map_body.get(name)
                # out of [-2, 2] is left to the recipe's range check, which answers it as before
                if isinstance(value, (int, float)) and not isinstance(value, bool) and value != 0 and -2 <= value <= 2:
                    raise ServiceError(
                        self.PENALTY_NOT_SERVED_MESSAGE.format(param=name),
                        self.STATUS_BAD_REQUEST,
                        "invalid_request_error",
                        param=name,
                    )
        if protocol.name == "messages":
            temperature = map_body.get("temperature")
            if isinstance(temperature, (int, float)) and not isinstance(temperature, bool) and temperature > 1:
                raise ServiceError(self.MESSAGES_TEMPERATURE_MESSAGE, self.STATUS_BAD_REQUEST, "invalid_request_error")
        return map_body

    # the served names whose Chat requests may set EXTENDED_CONTROLS
    EXTENDED_CONTROLS_MODELS = ("deepseek-v4.1-flash-1214", "deepseek-v4.1-flash")
    EXTENDED_CONTROLS = ("top_k", "min_p", "logit_bias", "repetition_penalty", "reasoning_budget_tokens", "custom_params")

    def _extended_sampling(self, map_body: dict) -> dict:
        map_adjustments = {}

        def invalid(field: str) -> None:
            raise ServiceError("Invalid sampling control: " + field, self.STATUS_BAD_REQUEST, "invalid_request_error", param=field)

        for field, minimum, maximum in (("top_k", -1, 2147483647), ("min_p", 0, 1), ("repetition_penalty", 0.000001, 1000000)):
            value = map_body.get(field)
            if value is None:
                continue
            if type(value) not in (int, float) or not minimum <= value <= maximum:
                invalid(field)
            if field == "top_k":
                if type(value) is not int:
                    invalid(field)
                value = value or -1
            map_adjustments[field] = value
        bias = map_body.get("logit_bias")
        if bias is not None:
            if not isinstance(bias, dict) or len(bias) > 300:
                invalid("logit_bias")
            for token, value in bias.items():
                if (not token.isascii() or not token.isdigit() or len(token) > 6 or int(token) >= 129280
                        or type(value) not in (int, float) or not -100 <= value <= 100):
                    invalid("logit_bias")
            map_adjustments["logit_bias"] = bias
        budget = map_body.get("reasoning_budget_tokens")
        custom = map_body.get("custom_params")
        if budget is None and isinstance(custom, dict) and "thinking_budget" in custom:
            if type(custom["thinking_budget"]) is not int or custom["thinking_budget"] < 0:
                invalid("custom_params.thinking_budget")
            budget = custom["thinking_budget"] + 1
        if budget is not None:
            if type(budget) is not int or budget < 0:
                invalid("reasoning_budget_tokens")
            map_adjustments["reasoning_budget"] = min(budget, 32768)
        if map_adjustments and not self._backend.serves_extended_sampling():
            raise ServiceError("Backend does not support extended sampling", self.STATUS_BAD_REQUEST, "invalid_request_error")
        return map_adjustments

    def _sampling_adjustments(self, protocol: Protocol, map_body: dict) -> dict | None:
        if protocol.name != "chat_completions" or not map_body:
            return None
        map_adjustments = {}
        if self._config.served_model_name in self.EXTENDED_CONTROLS_MODELS:
            map_adjustments = self._extended_sampling(map_body)
        if not self._backend.serves_sampling_adjustments():
            return None
        for name in ("presence_penalty", "frequency_penalty"):
            value = map_body.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value != 0:
                map_adjustments[name] = float(value)
        return map_adjustments or None

    def _messages_output_constraint(self, protocol: Protocol, map_body: dict, model: str) -> OutputConstraint | None:
        """The output constraint of a Messages `output_config.format`, or None.

        The schema goes through the recipe's own check for a Chat `json_schema` response format
        (same Rust code), so a schema Chat refuses is refused here with the same message, and a valid one is
        decoded under the same constraint. Where tools set a constraint of their own, that one is kept, as in Chat.
        """
        if protocol.name != "messages":
            return None
        output_config = map_body.get("output_config")
        output_format = output_config.get("format") if isinstance(output_config, dict) else None
        if output_format is None:
            return None
        if not isinstance(output_format, dict) or output_format.get("type") != "json_schema":
            raise ServiceError(self.MESSAGES_FORMAT_TYPE_MESSAGE, self.STATUS_BAD_REQUEST, "invalid_request_error")
        map_chat = {
            "model": model,
            "messages": [{"role": "user", "content": "json"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": output_format.get("schema")},
            },
        }
        # a refused schema raises the recipe's ConversionError, which the caller answers in Anthropic's envelope
        return ChatCompletionRequest(map_chat).convert(self._options).inference_options.output_constraint

    @staticmethod
    def _strict_tool_grammar(constraint: OutputConstraint | None, forced: ForcedToolChoice | None) -> str | None:
        """The grammar that holds tool calls to their schemas when the request's tools are strict, or None.

        Args:
            constraint: the conversion's constraint; with tools it lists them, all strict or none (the recipe refuses
                a mix)
            forced: the forced tool choice this service turned into auto, if it did
        """
        if constraint is None or not constraint.kind.startswith("tool_call"):
            return None
        if not all(tool["function"]["strict"] for tool in json.loads(constraint.schema)):
            return None
        if forced is not None:
            start = StrictTools.START_CALLS
        elif constraint.kind == "tool_call_required":
            # the prompt of a forced choice outside thinking mode ends with the opened tool-call block
            start = StrictTools.START_INSIDE_CALLS
        else:
            start = StrictTools.START_TEXT
        return StrictTools.grammar(constraint.schema, start, forced is None or forced.is_parallel)

    @staticmethod
    def _push(processor: StreamProcessor, chunk: InferenceChunk, is_stream: bool) -> list:
        """The protocol outputs of one backend chunk; when streaming, one token at a time.

        The DeepInfer backend hands over every token of an engine step in one chunk (one wake-up of the event loop per
        step). A stream still sends one SSE event per token, as before that batching: a client that times the gaps
        between events (TPOT) must see the tokens of one step as separate events, not one event per step. They leave
        in one write all the same (`_protocol_body` joins the frames of one chunk). The split would drop log
        probabilities, which a chunk does not give back: the DeepInfer backend sends a request that asks for them one
        token a chunk, which passes whole.
        """
        list_token_ids = chunk.token_ids if chunk.kind == "tokens" else None
        if not is_stream or list_token_ids is None or len(list_token_ids) <= 1:
            return processor.push(chunk)
        list_outputs = []
        for token_id in list_token_ids:
            if processor.finished:
                # a stop sequence ended the answer inside this step: the step's later tokens are not the answer's,
                # and the processor takes no more (pushing raises "stream processor has finished")
                break
            list_outputs.extend(processor.push(InferenceChunk.tokens([token_id])))
        return list_outputs

    async def _relay_body(
        self,
        prepared: PreparedRequest,
        relay: "_Relay",
        first: "str | _PumpFailure | None",
        map_log: dict,
        start_time: float,
        keepalive: str,
    ) -> AsyncIterator[str]:
        """Relay the protocol's SSE frames or JSON body, with keep-alives while the backend is silent.

        The headers leave with `first`, the first frame or a keep-alive; a non-streaming body is preceded by newlines,
        which JSON parsers skip, so idle proxies keep the connection. A failure after the headers ends the body with the
        protocol's own error: a Chat error chunk and `[DONE]`, a Messages `error` event, a Responses `response.failed`,
        or the error envelope as a non-streaming body.
        """
        usage = None
        state = "disconnected"
        # only a Responses stream ends with what the tracker knows (`_failure_body`)
        tracker = _ResponsesTracker()
        is_responses = prepared.protocol.name == "responses"
        try:
            item = first
            while item is not None:
                # whatever the pump queued meanwhile leaves in the same write
                list_items = [item]
                while isinstance(list_items[-1], str) and not relay.queue.empty():
                    list_items.append(relay.queue.get_nowait())
                list_frames = [frame for frame in list_items if isinstance(frame, str)]
                failure = next((entry for entry in list_items if isinstance(entry, _PumpFailure)), None)
                text = "".join(list_frames)
                if text:
                    usage = self._extract_usage_of_frames(list_frames) or usage
                    if is_responses:
                        tracker.read(list_frames)
                if failure is not None:
                    error = self._generation_error(failure.error)
                    yield text + self._failure_body(prepared, error, tracker)
                    state = f"failed after the headers: {error.detail or error}"
                    break
                if text:
                    yield text
                if list_items[-1] is None:
                    state = "completed"
                    break
                try:
                    item = await asyncio.wait_for(relay.queue.get(), timeout=self._config.heartbeat_seconds)
                except TimeoutError:
                    item = keepalive
        except Exception as error:
            state = f"error: {error}"
            raise
        finally:
            await relay.close()
            self._finish_log(map_log, start_time, 200, state, usage)

    async def _first_item(self, relay: "_Relay", request: Request, keepalive: str):
        """The relay's first item, the keep-alive when none comes within the heartbeat, or `_CLIENT_GONE` when the
        client disconnects first: the request is then ended at once, not when the headers would have left."""
        get = asyncio.ensure_future(relay.queue.get())
        watch = asyncio.ensure_future(self._wait_for_disconnect(request))
        try:
            done, _ = await asyncio.wait({get, watch}, timeout=self._config.heartbeat_seconds, return_when=asyncio.FIRST_COMPLETED)
            if get in done:
                return get.result()
            if watch in done:
                return _CLIENT_GONE
            return keepalive
        finally:
            for task in (get, watch):
                if not task.done():
                    task.cancel()
            await asyncio.gather(get, watch, return_exceptions=True)

    async def _wait_for_disconnect(self, request: Request) -> None:
        """Return once the client has gone; the body is already read, so only `http.disconnect` can arrive."""
        while not await request.is_disconnected():
            await asyncio.sleep(self.DISCONNECT_POLL_SECONDS)

    def _generation_error(self, error: BaseException) -> ServiceError:
        """The error a client gets for a request the backend failed: 503 while the engine is starting, which a retry
        gets past, otherwise 500. The engine's own words go to the access log only."""
        if isinstance(error, ServiceError):
            return error
        text = str(error) or type(error).__name__
        if any(marker in text for marker in self.LIST_RETRYABLE_MARKERS):
            return ServiceError(self.ENGINE_STARTING_MESSAGE, self.STATUS_UNAVAILABLE, "overloaded_error", detail=text)
        return ServiceError(self.ENGINE_FAILED_MESSAGE, self.STATUS_INTERNAL, "api_error", detail=text)

    def _failure_body(self, prepared: PreparedRequest, error: ServiceError, tracker: "_ResponsesTracker") -> str:
        """What ends a body whose headers have gone when the request fails: the protocol's error event, or the error
        envelope as the whole of a non-streaming body."""
        protocol = prepared.protocol
        if protocol.is_anthropic:
            map_error = {"type": "error", "error": {"type": error.error_type, "message": str(error)}}
        else:
            map_error = {"error": {"message": str(error), "type": error.error_type, "param": error.param, "code": error.code}}
        if not prepared.conversation_request.stream:
            return json.dumps(map_error)
        if protocol.is_anthropic:
            return f"event: error\ndata: {json.dumps(map_error)}\n\n"
        if protocol.name == "responses":
            map_response = tracker.failed_response(str(error), prepared.model or self._config.served_model_name)
            map_event = {"type": "response.failed", "response": map_response, "sequence_number": tracker.next_sequence()}
            return f"event: response.failed\ndata: {json.dumps(map_event)}\n\n"
        return f"data: {json.dumps(map_error)}\n\ndata: [DONE]\n\n"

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

    def _image_error(self, error: ImageError) -> ServiceError:
        """Answer an image failure with its kind's fixed text; the fetcher's own text, which can tell
        what an address answered, goes to the access log only."""
        kind = getattr(error, "kind", None)
        is_server_fault = kind in self.SET_SERVER_IMAGE_ERRORS
        return ServiceError(
            self.MAP_IMAGE_ERROR_MESSAGES.get(kind, self.IMAGE_ERROR_MESSAGE_DEFAULT),
            self.STATUS_INTERNAL if is_server_fault else self.STATUS_BAD_REQUEST,
            "api_error" if is_server_fault else "invalid_request_error",
            detail=f"ImageError {kind}: {error}",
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
            content = {"error": {"message": str(error), "type": error.error_type, "param": error.param, "code": error.code}}
        return JSONResponse(content, status_code=error.status_code)

    def _with_request_id(
        self,
        response: Response,
        request_id: str,
    ) -> Response:
        """Return the response with the request id header set."""
        response.headers[self.HEADER_REQUEST_ID] = request_id
        return response

    async def _decoded_body(
        self,
        request: Request,
        body: bytes,
        map_log: dict,
    ) -> bytes:
        """The request body as its `Content-Encoding` says to read it: as sent, or gunzipped.

        A gzip body is decoded off the event loop, so a long prompt does not hold up the frames of the streams in
        flight, and the access log keeps both sizes: `request_bytes` decoded, `wire_bytes` as sent.

        Raises:
            ServiceError: 415 for another encoding, 400 for a body that is not one whole gzip member, 413 for one
                that decodes past MAX_DECODED_BODY_BYTES
        """
        encoding = request.headers.get("content-encoding", "").strip().lower()
        if encoding in self.SET_IDENTITY_ENCODINGS:
            return body
        if encoding != "gzip":
            raise ServiceError(
                f"unsupported content-encoding: {encoding}; send the body plain or as gzip",
                self.STATUS_UNSUPPORTED_MEDIA,
                "invalid_request_error",
            )
        map_log["wire_bytes"] = len(body)
        decoded = await run_in_threadpool(self._gunzip, body)
        map_log["request_bytes"] = len(decoded)
        return decoded

    async def _digest(self, body: bytes) -> str:
        """The body's SHA-256; a large one is hashed off the event loop, where 20 MB take some 15 ms."""
        if len(body) < self.DIGEST_OFF_LOOP_BYTES:
            return hashlib.sha256(body).hexdigest()
        return await run_in_threadpool(lambda: hashlib.sha256(body).hexdigest())

    def _gunzip(
        self,
        body: bytes,
    ) -> bytes:
        """Decode one gzip member, never past MAX_DECODED_BODY_BYTES + 1 bytes."""
        decoder = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
        try:
            decoded = decoder.decompress(body, self.MAX_DECODED_BODY_BYTES + 1)
        except zlib.error as error:
            raise ServiceError(
                "the gzip body is not valid gzip",
                self.STATUS_BAD_REQUEST,
                "invalid_request_error",
            ) from error
        if len(decoded) > self.MAX_DECODED_BODY_BYTES:
            raise ServiceError(
                f"the gzip body decodes to more than {self.MAX_DECODED_BODY_BYTES} bytes",
                self.STATUS_TOO_LARGE,
                "invalid_request_error",
            )
        if not decoder.eof or decoder.unused_data:
            raise ServiceError(
                "the gzip body is not one whole gzip member",
                self.STATUS_BAD_REQUEST,
                "invalid_request_error",
            )
        return decoded

    def _hold_refusal(self, hold_id: str) -> ServiceError | None:
        """Why a request sent with `x-hold-id` cannot be held, checked before its body is read; None if it can."""
        if self._config.hold_decision_key is None:
            return ServiceError("this service does not hold requests", self.STATUS_BAD_REQUEST, "invalid_request_error")
        if not self.RE_HOLD_ID.fullmatch(hold_id):
            return ServiceError(
                f"{self.HEADER_HOLD_ID} must be 16 to 64 of A-Z, a-z, 0-9, _ and -",
                self.STATUS_BAD_REQUEST,
                "invalid_request_error",
            )
        return None

    def _hold_error(self, outcome: str) -> ServiceError:
        """The answer to a held request that does not run."""
        if outcome == "cancel":
            return ServiceError("the request was not admitted", self.STATUS_CONFLICT, "invalid_request_error", code="hold_cancelled")
        if outcome == "expired":
            return ServiceError("no admission decision came in time", self.STATUS_GATEWAY_TIMEOUT, "timeout_error")
        if outcome == "in_use":
            return ServiceError(
                f"another request is held with this {self.HEADER_HOLD_ID}", self.STATUS_CONFLICT, "invalid_request_error"
            )
        return ServiceError("too many requests are held", self.STATUS_UNAVAILABLE, "overloaded_error")

    async def _decide_hold(self, request: Request, hold_id: str) -> Response:
        """Take the admitting gateway's decision for a held request: go starts its generation, cancel ends it."""
        protocol = self.LIST_PROTOCOLS[0]
        key = self._config.hold_decision_key
        if key is None:
            return self._error_response(
                protocol, ServiceError("this service does not hold requests", self.STATUS_NOT_FOUND, "not_found_error")
            )
        presented = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(presented.encode(), key.encode()):
            return self._error_response(
                protocol, ServiceError("invalid hold decision key", self.STATUS_UNAUTHORIZED, "authentication_error")
            )
        try:
            document = json.loads(await request.body())
        except ValueError:
            document = None
        decision = document.get("decision") if isinstance(document, dict) else None
        if not self.RE_HOLD_ID.fullmatch(hold_id) or decision not in Holds.SET_DECISIONS:
            return self._error_response(
                protocol,
                ServiceError(
                    'send {"decision": "go"} or {"decision": "cancel"} to a valid hold id',
                    self.STATUS_BAD_REQUEST,
                    "invalid_request_error",
                ),
            )
        try:
            status = await self._holds.decided(hold_id, decision, time.monotonic(), self._config.hold_seconds)
        except HoldConflict:
            return self._error_response(
                protocol,
                ServiceError("the hold already has the other decision", self.STATUS_CONFLICT, "invalid_request_error"),
            )
        except HoldsFull:
            return self._error_response(
                protocol, ServiceError("too many requests are held", self.STATUS_UNAVAILABLE, "overloaded_error")
            )
        return JSONResponse({"status": status})

    def _with_timing(
        self,
        response: Response,
        start_time: float,
        body_time: float,
        prepared_time: float,
        first_time: float | None = None,
        held_time: float | None = None,
    ) -> Response:
        """Return the response with the service's timing header: body, prepare, hold for a held request, and first
        once known."""
        list_stages = [("body", body_time - start_time), ("prepare", prepared_time - body_time)]
        if held_time is not None:
            list_stages.append(("hold", held_time - prepared_time))
        if first_time is not None:
            list_stages.append(("first", first_time - (held_time if held_time is not None else prepared_time)))
        response.headers[self.HEADER_TIMING] = ", ".join(
            f"{name};dur={max(0.0, seconds) * 1000:.1f}" for name, seconds in list_stages
        )
        return response

    @classmethod
    def _extract_usage_of_frames(cls, list_frames: list[str]) -> dict | None:
        """The last usage object any of the frames carries; one frame may hold several SSE events."""
        usage = None
        for frame in list_frames:
            if '"usage"' not in frame:
                continue
            for event in frame.split("\n\n") if frame.startswith(("data:", "event:")) else [frame]:
                usage = cls._extract_usage(event) or usage
        return usage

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
