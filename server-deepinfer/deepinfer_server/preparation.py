"""Preparing requests in processes of their own (`--prepare-processes`).

Reading a request, rendering its prompt and encoding it hold the interpreter lock for some of the time and wait for it
for the rest, in the process whose one event loop also sends every token of every answer. On the 8xB300 deployment
(23 December 2026, about 70 requests in flight, prompts of about 95k tokens) that lock was taken 90% of the time: a
preparation took 337 ms, 238 ms of it waiting, and the loop answered `/health` after 109 ms at the median.

A worker prepares a request exactly as the service does, with the service's own code (`Service.prepare_here`), and sends
back plain data: the recipe's objects do not cross processes. The one the service still needs, the converted request
that the answer's format depends on, it converts again from a small body the worker made and checked
(`Service.settings_body`).
"""

import dataclasses
import functools
import traceback
from array import array
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from deepseek_recipe import ConversionError
from deepseek_recipe import Tokenizer
from deepinfer_server.backend import GenerationRequest
from deepinfer_server.backend import InferenceBackend
from deepinfer_server.output_schema import OutputSchema
from deepinfer_server.prefill_balance import PrefixKeys
from deepinfer_server.service import Service
from deepinfer_server.service import ServiceConfig
from deepinfer_server.service import ServiceError
from deepinfer_server.worker_pool import Handler
from deepinfer_server.worker_pool import WorkerLost
from deepinfer_server.worker_pool import WorkerPool


@dataclass(frozen=True)
class PlainConstraint:
    """The recipe's `OutputConstraint` as plain data."""

    kind: str
    schema: str

    @classmethod
    def of(cls, constraint: object | None) -> "PlainConstraint | None":
        return None if constraint is None else cls(constraint.kind, constraint.schema)


@dataclass(frozen=True)
class PlainOptions:
    """The recipe's `InferenceOptions` as plain data."""

    max_tokens: int | None
    temperature: float | None
    top_p: float | None
    logprobs: bool
    top_logprobs: int | None
    seed: int | None
    output_constraint: PlainConstraint | None

    @classmethod
    def of(cls, options: object) -> "PlainOptions":
        map_values = {field.name: getattr(options, field.name) for field in dataclasses.fields(cls)}
        return cls(**{**map_values, "output_constraint": PlainConstraint.of(options.output_constraint)})


@dataclass(frozen=True)
class PlainImage:
    """The recipe's `ImageInfo` as plain data."""

    data: bytes
    width: int
    height: int


@dataclass(frozen=True)
class BackendFacts:
    """What the backend says of itself that a preparation depends on, read for each request: it changes at start-up."""

    is_ready: bool
    serves_images: bool
    serves_logprobs: bool
    serves_sampling_adjustments: bool
    serves_extended_sampling: bool
    prefix_block_tokens: int | None

    @classmethod
    def of(cls, backend: InferenceBackend) -> "BackendFacts":
        return cls(**{field.name: getattr(backend, field.name)() for field in dataclasses.fields(cls)})


class FactsBackend(InferenceBackend):
    """The backend a worker's service sees: the facts the request came with."""

    def __init__(self) -> None:
        self.facts: BackendFacts | None = None

    def is_ready(self) -> bool:
        return self.facts.is_ready

    def serves_images(self) -> bool:
        return self.facts.serves_images

    def serves_logprobs(self) -> bool:
        return self.facts.serves_logprobs

    def serves_sampling_adjustments(self) -> bool:
        return self.facts.serves_sampling_adjustments

    def serves_extended_sampling(self) -> bool:
        return self.facts.serves_extended_sampling

    def prefix_block_tokens(self) -> int | None:
        return self.facts.prefix_block_tokens

    def describe(self) -> str:
        return "preparation"


@dataclass(frozen=True)
class _Call:
    """The header of a call; its body is the request's body."""

    protocol_name: str
    request_id: str
    facts: BackendFacts


@dataclass(frozen=True)
class _Prepared:
    """The reply for a prepared request; its parts are the settings body, the token ids and each image's bytes."""

    model: str
    generation: GenerationRequest
    list_image_sizes: list[tuple[int, int]]


@dataclass(frozen=True)
class _Refused:
    """The reply for a request the preparation refuses: the recipe's `ConversionError` or a `ServiceError`."""

    is_conversion: bool
    message: str
    map_attributes: dict

    CONVERSION_ATTRIBUTES = ("status_code", "body")
    SERVICE_ATTRIBUTES = ("status_code", "error_type", "param", "detail", "code")

    @classmethod
    def of(cls, error: ConversionError | ServiceError) -> "_Refused":
        is_conversion = isinstance(error, ConversionError)
        list_names = cls.CONVERSION_ATTRIBUTES if is_conversion else cls.SERVICE_ATTRIBUTES
        return cls(is_conversion, str(error), {name: getattr(error, name) for name in list_names})

    def error(self) -> ConversionError | ServiceError:
        if not self.is_conversion:
            return ServiceError(self.message, **self.map_attributes)
        error = ConversionError(self.message)
        for name, value in self.map_attributes.items():
            setattr(error, name, value)
        return error


@dataclass(frozen=True)
class _Failed:
    """The reply for a preparation that raised anything else: a fault of the service."""

    text: str


class PreparationFailed(Exception):
    """A preparation raised an unexpected error in its process; the message is that process's traceback."""


@dataclass(frozen=True)
class Preparation:
    """A request prepared by a worker.

    Attributes:
        model: the model id the client named
        settings_body: a body that converts to the settings the answer's format depends on
        generation: what the backend receives
        wait_seconds: how long the request waited for a free process
    """

    model: str
    settings_body: bytes
    generation: GenerationRequest
    wait_seconds: float


class _PreparationHandler:
    """A worker's side: a service of its own that only prepares."""

    def __init__(self, config: ServiceConfig, tokenizer: Tokenizer) -> None:
        self._backend = FactsBackend()
        self._service = Service(config=config, backend=self._backend, tokenizer=tokenizer)

    def __call__(self, call: _Call, body: bytes) -> tuple[object, list]:
        self._backend.facts = call.facts
        try:
            return self._prepare(call, body)
        except (ConversionError, ServiceError) as error:
            return _Refused.of(error), []
        except BaseException:
            # a panic in the recipe's Rust is no Exception; in the service it fails its request alone, so it does here
            return _Failed(traceback.format_exc()), []

    def _prepare(self, call: _Call, body: bytes) -> tuple[_Prepared, list]:
        protocol = self._service.protocol_named(call.protocol_name)
        prepared, converted_body = self._service.prepare_here(protocol, body, call.request_id)
        generation = prepared.generation
        block_tokens = call.facts.prefix_block_tokens
        # as an array the prompt crosses to the service, and from there to the engine's rank, as bytes: a list of
        # 300,000 ints would be made and pickled again on the way, each time under the interpreter lock
        token_ids = array("i", generation.list_token_ids)
        reply = _Prepared(
            model=prepared.model,
            generation=dataclasses.replace(
                generation,
                list_token_ids=[],
                list_images=[],
                inference_options=PlainOptions.of(generation.inference_options),
                output_constraint=PlainConstraint.of(generation.output_constraint),
                list_prompt_keys=None if block_tokens is None else PrefixKeys.after([], token_ids, block_tokens),
            ),
            list_image_sizes=[(image.width, image.height) for image in generation.list_images],
        )
        settings_body = self._service.settings_body(protocol, converted_body, prepared.conversation_request)
        list_parts = [settings_body, token_ids, *(image.data for image in generation.list_images)]
        return reply, list_parts


def _build_handler(config: ServiceConfig, tokenizer_path: str) -> Handler:
    """Build a worker's handler, in the worker."""
    OutputSchema.preload()
    return _PreparationHandler(config, Tokenizer.from_file(tokenizer_path))


class PreparationPool:
    """The service's side: requests out, prepared requests back."""

    # past the image fetcher's own worst case, four attempts of 60 s on a link that never answers, whose refusal names
    # the image; the slowest preparation seen took 4.7 s
    CALL_SECONDS = 300.0
    LOST_MESSAGE = "The request could not be prepared."

    def __init__(
        self,
        config: ServiceConfig,
        tokenizer_path: Path,
        num_processes: int,
        num_threads: int,
        build_handler: Callable[[ServiceConfig, str], Handler] = _build_handler,
    ) -> None:
        """Begin starting the processes, without waiting for them.

        Args:
            config: the service's configuration (`Service.preparation_config`)
            tokenizer_path: the tokenizer's file; the object does not cross processes
            num_processes: how many requests are prepared at once
            num_threads: the tokenizer's threads in each process; its default is one per CPU of the machine
            build_handler: builds a worker's handler; tests put their own around the default
        """
        self._pool = WorkerPool(
            functools.partial(build_handler, config, str(tokenizer_path)),
            num_workers=num_processes,
            call_seconds=self.CALL_SECONDS,
            map_env={
                "RAYON_NUM_THREADS": str(num_threads),
                # nothing here computes on a GPU, and nothing a worker imports may take memory on one
                "CUDA_VISIBLE_DEVICES": "",
            },
        )

    def prepare(self, protocol_name: str, body: bytes, request_id: str, backend: InferenceBackend) -> Preparation | None:
        """Prepare a request in a process, blocking the calling thread.

        Returns:
            the prepared request, or None when no process can take it (`WorkerPool.call`): the service then prepares it

        Raises:
            ConversionError, ServiceError: as `Service.prepare_here`; also a ServiceError when the processes given the
                request ended
            PreparationFailed: the preparation raised something else
        """
        try:
            answer = self._pool.call(_Call(protocol_name, request_id, BackendFacts.of(backend)), body)
        except WorkerLost as error:
            raise ServiceError(
                self.LOST_MESSAGE,
                Service.STATUS_INTERNAL,
                "api_error",
                detail=f"preparation: {error}",
            ) from error
        if answer is None:
            return None
        reply = answer.reply
        if isinstance(reply, _Refused):
            raise reply.error()
        if isinstance(reply, _Failed):
            raise PreparationFailed(reply.text)
        settings_body, token_bytes, *list_image_data = answer.list_parts
        token_ids = array("i")
        token_ids.frombytes(token_bytes)
        return Preparation(
            model=reply.model,
            settings_body=settings_body,
            generation=dataclasses.replace(
                reply.generation,
                list_token_ids=token_ids,
                list_images=[
                    PlainImage(data, width, height)
                    for data, (width, height) in zip(list_image_data, reply.list_image_sizes, strict=True)
                ],
            ),
            wait_seconds=answer.wait_seconds,
        )

    def report(self) -> dict:
        """The processes wanted and up, and the requests they could not take, for GET /info."""
        return {
            "wanted": self._pool.num_workers,
            "running": self._pool.num_running(),
            "prepared_by_service": self._pool.num_returned(),
        }

    def close(self) -> None:
        """End the processes."""
        self._pool.close()
