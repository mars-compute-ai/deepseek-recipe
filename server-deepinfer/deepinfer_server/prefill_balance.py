import array
import hashlib
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PrefixHit:
    """What the index knows of a prompt's start.

    Attributes:
        hit_tokens: the leading prompt tokens of the blocks the index holds, a multiple of the block size
        rank: the prompt rank that last prefilled the deepest hit block a prompt rank prefilled; None when every hit
            block came from an answer written back, or nothing hit
        rank_tokens: the leading prompt tokens up to and including that block, 0 without a rank
        list_keys: the key of every full block of the prompt, in order
    """

    hit_tokens: int
    rank: int | None
    rank_tokens: int
    list_keys: list[bytes]


class PrefixKeys:
    """The keys a sequence's blocks are remembered by: each the hash of everything up to the block's end."""

    DIGEST_BYTES = 16

    @staticmethod
    def after(list_known_keys: Sequence[bytes], list_tail_ids: Sequence[int], block_tokens: int) -> list[bytes]:
        """The keys of a sequence whose leading full blocks are already hashed, hashing only the tokens after them.

        A prompt's keys hashed when it arrived serve again when its answer is recorded, so the long prompt of an
        agent turn is converted and hashed once.

        Args:
            list_known_keys: the keys of the sequence's leading full blocks
            list_tail_ids: the sequence's tokens after those blocks
            block_tokens: the tokens of a block

        Returns:
            the known keys, then one key per full block of the tail
        """
        list_keys = list(list_known_keys)
        num_blocks = len(list_tail_ids) // block_tokens
        if num_blocks == 0:
            return list_keys
        # int32 bytes, as the keys have always been hashed; array converts a list faster than numpy, and an array at once
        data = memoryview(array.array("i", list_tail_ids[: num_blocks * block_tokens])).cast("B")
        block_bytes = block_tokens * 4
        key = list_keys[-1] if list_keys else b""
        for block_index in range(num_blocks):
            hasher = hashlib.blake2b(key, digest_size=PrefixKeys.DIGEST_BYTES)
            hasher.update(data[block_index * block_bytes : (block_index + 1) * block_bytes])
            key = hasher.digest()
            list_keys.append(key)
        return list_keys


class PrefixIndex:
    """The leading prompt tokens a new request likely finds in the shared prefix cache, and the prompt rank that
    prefilled them.

    The service sees every prompt it sends and every answer it writes back, so it can tell, before any rank looks up
    the cache, how much of a new prompt continues one of them. Prompts are cut into blocks, each keyed by the hash of
    everything up to its end; a new prompt hits as many leading blocks as the index holds. A block a prompt rank
    prefilled remembers that rank, which may still hold it; an answer's blocks come from a completion rank through the
    shared store and name none. The index keeps the most recently used blocks only, so it forgets what the cache has
    likely evicted too.
    """

    BLOCK_TOKENS_DEFAULT = 1024
    MAX_BLOCKS_DEFAULT = 262144

    def __init__(
        self,
        block_tokens: int = BLOCK_TOKENS_DEFAULT,
        max_blocks: int = MAX_BLOCKS_DEFAULT,
    ) -> None:
        if block_tokens <= 0 or max_blocks <= 0:
            raise ValueError(f"a prefix index needs positive sizes, got block_tokens {block_tokens}, max_blocks {max_blocks}")
        self._block_tokens = block_tokens
        self._max_blocks = max_blocks
        # block key -> the prompt rank that last prefilled the block, None for a block only an answer wrote
        self._map_blocks: OrderedDict[bytes, int | None] = OrderedDict()

    def __len__(self) -> int:
        return len(self._map_blocks)

    def look_up(self, list_token_ids: Sequence[int]) -> PrefixHit:
        """The blocks of a prompt's start the index holds.

        Args:
            list_token_ids: the prompt

        Returns:
            the hit, with the keys to record the prompt by once its rank is chosen
        """
        return self.look_up_keys(self.keys(list_token_ids))

    def look_up_keys(self, list_keys: list[bytes]) -> PrefixHit:
        """`look_up` for a prompt whose block keys are known."""
        num_hit_blocks = 0
        rank = None
        num_rank_blocks = 0
        for key in list_keys:
            if key not in self._map_blocks:
                break
            self._map_blocks.move_to_end(key)
            num_hit_blocks += 1
            if self._map_blocks[key] is not None:
                rank = self._map_blocks[key]
                num_rank_blocks = num_hit_blocks
        return PrefixHit(
            hit_tokens=num_hit_blocks * self._block_tokens,
            rank=rank,
            rank_tokens=num_rank_blocks * self._block_tokens,
            list_keys=list_keys,
        )

    def record(self, list_keys: Sequence[bytes], rank: int | None) -> None:
        """Remember the blocks of a sequence the cache will hold.

        Args:
            list_keys: the sequence's block keys, from keys or look_up
            rank: the prompt rank that prefills it; None for a prompt with its answer, which a completion rank writes
                back and which leaves the rank of a block a prompt rank prefilled as it was
        """
        for key in list_keys:
            if rank is not None or key not in self._map_blocks:
                self._map_blocks[key] = rank
            self._map_blocks.move_to_end(key)
        while len(self._map_blocks) > self._max_blocks:
            self._map_blocks.popitem(last=False)

    def keys(self, list_token_ids: Sequence[int]) -> list[bytes]:
        """The chained hash of every full block of a sequence, in order.

        Args:
            list_token_ids: the sequence

        Returns:
            one key per full block
        """
        return self.keys_after([], list_token_ids)

    def keys_after(self, list_known_keys: Sequence[bytes], list_tail_ids: Sequence[int]) -> list[bytes]:
        """`PrefixKeys.after` with this index's blocks."""
        return PrefixKeys.after(list_known_keys, list_tail_ids, self._block_tokens)

    @property
    def block_tokens(self) -> int:
        return self._block_tokens


@dataclass(frozen=True)
class PrefillPlan:
    """A request's prefill as the balancer sees it before choosing its rank.

    Attributes:
        tokens: the prompt tokens it will likely compute after its cache hit, at least 1
        affinity_rank: the prompt rank that prefilled the longest start of it, which may still hold that start; None
            without one
        list_keys: its prompt's block keys, empty without an index
    """

    tokens: int
    affinity_rank: int | None
    list_keys: list[bytes]


class PrefillBalancer:
    """Chooses the prompt rank of each request, by the prompt tokens every rank still has to compute or by its prefills.

    The prompt ranks step together as one EP group, so the rank with the most tokens to prefill sets every rank's
    step. A request's tokens to compute are estimated from the prefix index when it is dispatched, corrected to the
    engine's own count once the rank has looked up the cache, and released when its prefill ends. A request that
    continues a prompt goes back to the rank that prefilled it, which may hold its start without loading it, unless
    that rank has more than affinity_slack_tokens to compute beyond the least loaded rank. Without an index the rank
    with the fewest prefills in flight is chosen, as the service did before it counted tokens.
    """

    AFFINITY_SLACK_TOKENS_DEFAULT = 32768

    def __init__(
        self,
        num_ranks: int,
        index: PrefixIndex | None,
        affinity_slack_tokens: int | None = AFFINITY_SLACK_TOKENS_DEFAULT,
    ) -> None:
        if affinity_slack_tokens is not None and affinity_slack_tokens < 0:
            raise ValueError(f"affinity_slack_tokens must be at least 0, got {affinity_slack_tokens}")
        self._index = index
        self._affinity_slack_tokens = affinity_slack_tokens
        self._list_tokens = [0] * num_ranks
        self._list_requests = [0] * num_ranks

    @property
    def list_tokens(self) -> list[int]:
        """The prompt tokens each rank still has to compute."""
        return list(self._list_tokens)

    @property
    def list_requests(self) -> list[int]:
        """The prefills each rank has in flight."""
        return list(self._list_requests)

    def plan(self, list_token_ids: Sequence[int], prompt_tokens: int) -> PrefillPlan:
        """Estimate a request's prefill from the index.

        Args:
            list_token_ids: the prompt as the model reads it
            prompt_tokens: the prompt length counted for usage, image tokens included

        Returns:
            the plan; without an index, the whole prompt and no affinity
        """
        if self._index is None:
            return PrefillPlan(
                tokens=prompt_tokens,
                affinity_rank=None,
                list_keys=[],
            )
        return self.plan_keys(self._index.keys(list_token_ids), prompt_tokens)

    def plan_keys(self, list_keys: list[bytes], prompt_tokens: int) -> PrefillPlan:
        """`plan` for a prompt whose block keys are known; none without an index (`block_tokens`)."""
        if self._index is None:
            return PrefillPlan(
                tokens=prompt_tokens,
                affinity_rank=None,
                list_keys=[],
            )
        hit = self._index.look_up_keys(list_keys)
        return PrefillPlan(
            tokens=max(1, prompt_tokens - hit.hit_tokens),
            affinity_rank=hit.rank if self._affinity_slack_tokens is not None else None,
            list_keys=hit.list_keys,
        )

    def block_tokens(self) -> int | None:
        """The tokens of the blocks whose keys `plan_keys` and `record_answer_keys` take, None without an index."""
        return None if self._index is None else self._index.block_tokens

    def record_answer_keys(self, list_keys: Sequence[bytes]) -> None:
        """`record_answer` for a prompt and answer whose block keys are known."""
        if self._index is not None:
            self._index.record(list_keys=list_keys, rank=None)

    def assign(self, plan: PrefillPlan) -> int:
        """Choose a request's prompt rank and charge it the request's tokens to compute.

        Args:
            plan: the request's plan

        Returns:
            the rank
        """
        if self._index is None:
            rank = min(
                range(len(self._list_requests)),
                key=lambda candidate: self._list_requests[candidate],
            )
        else:
            rank = min(
                range(len(self._list_tokens)),
                key=lambda candidate: (self._list_tokens[candidate], self._list_requests[candidate]),
            )
            if (
                plan.affinity_rank is not None
                and plan.affinity_rank < len(self._list_tokens)
                and self._list_tokens[plan.affinity_rank] <= self._list_tokens[rank] + self._affinity_slack_tokens
            ):
                rank = plan.affinity_rank
        self._list_tokens[rank] += plan.tokens
        self._list_requests[rank] += 1
        return rank

    def remember(self, plan: PrefillPlan, rank: int) -> None:
        """Record that a rank prefills the request's prompt.

        Args:
            plan: the request's plan
            rank: the rank assign chose
        """
        if self._index is not None:
            self._index.record(
                list_keys=plan.list_keys,
                rank=rank,
            )

    def correct(self, rank: int, charged: int, prompt_tokens: int, cached_tokens: int) -> int:
        """Replace a request's estimate with the tokens its rank will compute after its cache hit.

        Args:
            rank: the request's prompt rank
            charged: the tokens charged to it so far
            prompt_tokens: the prompt length counted for usage
            cached_tokens: the prompt tokens the rank loaded from the prefix cache

        Returns:
            the tokens charged to it now
        """
        tokens = max(1, prompt_tokens - cached_tokens)
        self._list_tokens[rank] += tokens - charged
        return tokens

    def release(self, rank: int, charged: int) -> None:
        """End a request's prefill on its rank.

        Args:
            rank: the request's prompt rank
            charged: the tokens charged to it
        """
        self._list_tokens[rank] -= charged
        self._list_requests[rank] -= 1

    def record_answer(
        self,
        list_prompt_ids: Sequence[int],
        list_output_ids: Sequence[int],
        list_prompt_keys: Sequence[bytes] = (),
    ) -> None:
        """Remember a prompt with the answer the cache writes back, which the next turn's prompt starts with.

        Args:
            list_prompt_ids: the prompt
            list_output_ids: the answer's tokens
            list_prompt_keys: the keys of the prompt's leading full blocks, from its plan, which are not hashed again
        """
        if self._index is not None:
            num_known_tokens = len(list_prompt_keys) * self._index.block_tokens
            self._index.record(
                list_keys=self._index.keys_after(
                    list_prompt_keys,
                    list(list_prompt_ids[num_known_tokens:]) + list(list_output_ids),
                ),
                rank=None,
            )
