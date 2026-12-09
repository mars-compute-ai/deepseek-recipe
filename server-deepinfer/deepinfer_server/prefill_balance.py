import hashlib
from collections import OrderedDict
from collections.abc import Sequence
import numpy as np


class PrefixIndex:
    """The leading prompt tokens a new request likely finds in the shared prefix cache.

    The service sees every prompt it sends and every answer it writes back, so it can tell, before any rank looks up
    the cache, how much of a new prompt continues one of them. Prompts are cut into blocks, each keyed by the hash of
    everything up to its end; a new prompt hits as many leading blocks as the index holds. The index keeps the most
    recently used blocks only, so it forgets what the cache has likely evicted too.
    """

    BLOCK_TOKENS_DEFAULT = 1024
    MAX_BLOCKS_DEFAULT = 262144
    DIGEST_BYTES = 16

    def __init__(
        self,
        block_tokens: int = BLOCK_TOKENS_DEFAULT,
        max_blocks: int = MAX_BLOCKS_DEFAULT,
    ) -> None:
        if block_tokens <= 0 or max_blocks <= 0:
            raise ValueError(f"a prefix index needs positive sizes, got block_tokens {block_tokens}, max_blocks {max_blocks}")
        self._block_tokens = block_tokens
        self._max_blocks = max_blocks
        self._map_blocks: OrderedDict[bytes, None] = OrderedDict()

    def __len__(self) -> int:
        return len(self._map_blocks)

    def estimate_hit(self, list_token_ids: Sequence[int]) -> int:
        """The prompt tokens of the leading blocks the index holds.

        Args:
            list_token_ids: the prompt

        Returns:
            a multiple of the block size, at most the prompt's length
        """
        num_hit_blocks = 0
        for key in self._keys(list_token_ids):
            if key not in self._map_blocks:
                break
            self._map_blocks.move_to_end(key)
            num_hit_blocks += 1
        return num_hit_blocks * self._block_tokens

    def record(self, list_token_ids: Sequence[int]) -> None:
        """Remember every full block of a sequence the cache will hold: a prompt, or a prompt with its kept answer.

        Args:
            list_token_ids: the sequence
        """
        for key in self._keys(list_token_ids):
            self._map_blocks[key] = None
            self._map_blocks.move_to_end(key)
        while len(self._map_blocks) > self._max_blocks:
            self._map_blocks.popitem(last=False)

    def _keys(self, list_token_ids: Sequence[int]) -> list[bytes]:
        """The chained hash of every full block, in order."""
        num_blocks = len(list_token_ids) // self._block_tokens
        if num_blocks == 0:
            return []
        data = np.asarray(list_token_ids[: num_blocks * self._block_tokens], dtype=np.int32).tobytes()
        block_bytes = self._block_tokens * 4
        list_keys = []
        key = b""
        for block_index in range(num_blocks):
            hasher = hashlib.blake2b(key, digest_size=self.DIGEST_BYTES)
            hasher.update(data[block_index * block_bytes : (block_index + 1) * block_bytes])
            key = hasher.digest()
            list_keys.append(key)
        return list_keys


class PrefillBalancer:
    """Chooses the prompt rank of each request, by the prompt tokens every rank still has to compute or by its prefills.

    The prompt ranks step together as one EP group, so the rank with the most tokens to prefill sets every rank's
    step. A request's tokens to compute are estimated from the prefix index when it is dispatched, corrected to the
    engine's own count once the rank has looked up the cache, and released when its prefill ends. Without an index
    the rank with the fewest prefills in flight is chosen, as the service did before it counted tokens.
    """

    def __init__(
        self,
        num_ranks: int,
        index: PrefixIndex | None,
    ) -> None:
        self._index = index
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

    def estimate(self, list_token_ids: Sequence[int], prompt_tokens: int) -> int:
        """The prompt tokens a request will likely compute after its cache hit, and remember its prompt.

        Args:
            list_token_ids: the prompt as the model reads it
            prompt_tokens: the prompt length counted for usage, image tokens included

        Returns:
            the estimate, at least 1; the whole prompt without an index
        """
        if self._index is None:
            return prompt_tokens
        tokens = max(1, prompt_tokens - self._index.estimate_hit(list_token_ids))
        self._index.record(list_token_ids)
        return tokens

    def assign(self, tokens: int) -> int:
        """Choose a request's prompt rank and charge it the request's tokens to compute.

        Args:
            tokens: the request's estimate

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
        self._list_tokens[rank] += tokens
        self._list_requests[rank] += 1
        return rank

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

    def record_answer(self, list_token_ids: Sequence[int]) -> None:
        """Remember a prompt with the answer the cache writes back, which the next turn's prompt starts with.

        Args:
            list_token_ids: the prompt followed by the answer's tokens
        """
        if self._index is not None:
            self._index.record(list_token_ids)
