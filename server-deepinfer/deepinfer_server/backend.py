import asyncio
from collections.abc import AsyncIterator
from collections.abc import Sequence
from dataclasses import dataclass
from deepseek_recipe import ImageInfo
from deepseek_recipe import InferenceChunk
from deepseek_recipe import InferenceFinishReason
from deepseek_recipe import InferenceOptions
from deepseek_recipe import OutputConstraint
from deepseek_recipe import PromptUsage
from deepseek_recipe import Tokenizer


@dataclass(frozen=True)
class GenerationRequest:
    """One encoded request handed to an inference backend.

    Attributes:
        request_id: the id the service logs and returns in `x-request-id`
        list_token_ids: the prompt as the model reads it, a list or an array of ints
        list_images: the preprocessed images the prompt's placeholders refer to
        prompt_tokens: the prompt length counted for usage, image tokens included
        max_tokens: the output budget resolved against the context limit
        starts_in_reasoning: whether the prompt leaves the model inside a thinking block
        inference_options: the sampling and constraint settings of the request
        is_answer_kept: whether the next turn's prompt renders this answer as the model wrote it
            (outside thinking mode, or with tools, where earlier reasoning stays); only then is
            the answer worth writing back to the prefix cache
        system_fingerprint: the serving setup's fingerprint, sent with the answer's first chunk
        output_constraint: the constraint to decode under when the protocol conversion sets none
            (Messages `output_config.format`); `inference_options.output_constraint` otherwise
        sampling_adjustments: non-zero Chat penalties and optional Flash 1214 sampling controls
        tool_call_grammar: the EBNF the answer after the thinking block must follow when thinking mode forces a tool
            call (`forced_tools`) or the tools are strict (`output_schema`); it takes the place of any other constraint
        enforced_schema: what the engine can enforce of a JSON constraint's schema (`output_schema`), decoded under in
            its place; None when the constraint has no schema
        list_prompt_keys: the keys of the prompt's full blocks (`prefill_balance.PrefixKeys`) when its preparation made
            them, for a backend that names a block size (`prefix_block_tokens`); None otherwise
    """

    request_id: str
    list_token_ids: Sequence[int]
    list_images: list[ImageInfo]
    prompt_tokens: int
    max_tokens: int
    starts_in_reasoning: bool
    inference_options: InferenceOptions
    is_answer_kept: bool = True
    system_fingerprint: str | None = None
    output_constraint: OutputConstraint | None = None
    sampling_adjustments: dict | None = None
    ignore_eos: bool = False
    tool_call_grammar: str | None = None
    enforced_schema: str | None = None
    list_prompt_keys: list[bytes] | None = None

    def resolve_output_constraint(self) -> OutputConstraint | None:
        """The constraint the backend decodes under: the conversion's, else the one the service adds."""
        return self.inference_options.output_constraint or self.output_constraint


class InferenceBackend:
    """An engine that turns encoded requests into streams of inference chunks.

    The stream opens with a `ready` chunk carrying the prompt usage, then token
    chunks, and ends with a `finish` chunk. Closing the stream early aborts the
    request and releases its cache.
    """

    def generate(self, request: GenerationRequest) -> AsyncIterator[InferenceChunk]:
        """Stream the inference chunks of one request.

        Args:
            request: the encoded request

        Returns:
            an asynchronous iterator of inference chunks
        """
        raise NotImplementedError

    def is_ready(self) -> bool:
        """Whether the backend accepts requests."""
        raise NotImplementedError

    def failure(self) -> str | None:
        """Why the backend cannot serve any more, or None while it is healthy."""
        return None

    def describe(self) -> str:
        """The backend and its version, written into every access log line."""
        raise NotImplementedError

    def warmup_report(self) -> dict | None:
        """The start-up warm-up's state and what it ran, or None for a backend without one."""
        return None

    def serves_images(self) -> bool:
        """Whether the backend reads `list_images`; the service refuses image requests with a 400 before any fetch otherwise."""
        return False

    def serves_logprobs(self) -> bool:
        """Whether the backend returns token log probabilities; the service refuses `logprobs` and `top_logprobs` otherwise."""
        return False

    def serves_sampling_adjustments(self) -> bool:
        """Whether the backend applies `presence_penalty` and `frequency_penalty`; otherwise the service refuses a
        non-zero penalty with a 400 naming the parameter."""
        return False

    def serves_extended_sampling(self) -> bool:
        return False

    def prefix_block_tokens(self) -> int | None:
        """The tokens of the blocks a prompt's keys are made of (`GenerationRequest.list_prompt_keys`), None when the
        backend reads none."""
        return None

    async def flush_cache(self) -> int:
        """Drop every cached prefix.

        Returns:
            the cache objects removed; 0 for a backend without a prefix cache
        """
        return 0


class MockBackend(InferenceBackend):
    """A backend that answers every request with a fixed text, for integration tests.

    Prompt usage is the real encoded length, so token accounting and protocol
    framing can be checked before an engine is attached; a delay before every
    token exercises keep-alives, timeouts and disconnects.
    """

    MOCK_ANSWER = "Hello world!"

    def __init__(
        self,
        tokenizer: Tokenizer,
        token_interval_seconds: float,
        is_serving_sampling_adjustments: bool = False,
    ) -> None:
        self._token_interval_seconds = token_interval_seconds
        self._is_serving_sampling_adjustments = is_serving_sampling_adjustments
        self._list_answer_ids = tokenizer.encode(self.MOCK_ANSWER)
        self._list_thinking_end_ids = tokenizer.encode("</think>")

    def is_ready(self) -> bool:
        """The mock is always ready."""
        return True

    def describe(self) -> str:
        """Name the mock backend."""
        return "mock"

    def serves_images(self) -> bool:
        """The mock takes images and ignores them, so tests reach image resolution."""
        return True

    def serves_sampling_adjustments(self) -> bool:
        """As the test sets it; the mock's answer does not change either way."""
        return self._is_serving_sampling_adjustments

    async def generate(self, request: GenerationRequest) -> AsyncIterator[InferenceChunk]:
        """Stream the fixed answer within the request's output budget.

        Args:
            request: the encoded request

        Returns:
            an asynchronous iterator of inference chunks
        """
        yield InferenceChunk.ready(
            prompt_usage=PromptUsage(
                prompt_tokens=request.prompt_tokens,
                prompt_cache_hit_tokens=0,
            ),
            system_fingerprint=request.system_fingerprint,
        )
        list_output_ids = list(self._list_answer_ids)
        if request.starts_in_reasoning:
            list_output_ids = self._list_thinking_end_ids + list_output_ids
        list_sent_ids = list_output_ids[: request.max_tokens]
        for token_id in list_sent_ids:
            await asyncio.sleep(self._token_interval_seconds)
            yield InferenceChunk.tokens([token_id])
        is_truncated = len(list_sent_ids) < len(list_output_ids)
        yield InferenceChunk.finish(
            finish_reason=InferenceFinishReason.Length if is_truncated else InferenceFinishReason.Stop,
        )
