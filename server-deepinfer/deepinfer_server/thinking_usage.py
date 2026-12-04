"""Messages usage in thinking mode with `output_tokens_details.thinking_tokens`, as DeepSeek's API reports it.

The recipe's Messages usage has no thinking count. It is counted as the recipe counts Chat `reasoning_tokens`: each
thinking block's text encoded without special tokens, summed over the blocks. A streamed answer and the same answer
in one body therefore report the same count. DeepSeek's API puts it last in the usage of a body and of the final
`message_delta` event; `message_start` has none.
"""

import json
from deepseek_recipe import Tokenizer


class ThinkingTokens:
    """Counts one Messages answer's thinking tokens and writes them into its usage."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer
        self._map_texts: dict[int, list[str]] = {}

    def count(self) -> int:
        """The thinking tokens of the blocks seen so far."""
        return sum(len(self._tokenizer.encode("".join(list_parts))) for list_parts in self._map_texts.values())

    def body(self, text: str) -> str:
        """A whole Messages body with the count in its usage."""
        map_body = json.loads(text)
        for index, block in enumerate(map_body.get("content") or []):
            if block.get("type") == "thinking":
                self._map_texts[index] = [block["thinking"]]
        map_body["usage"]["output_tokens_details"] = {"thinking_tokens": self.count()}
        return self._dump(map_body)

    def event(self, text: str) -> str:
        """One streamed event: a thinking delta is counted, and `message_delta` gets the count in its usage."""
        if '"thinking_delta"' in text:
            map_event = json.loads(text)
            delta = map_event.get("delta") or {}
            if map_event.get("type") == "content_block_delta" and delta.get("type") == "thinking_delta":
                self._map_texts.setdefault(map_event["index"], []).append(delta["thinking"])
            return text
        if '"message_delta"' in text:
            map_event = json.loads(text)
            if map_event.get("type") == "message_delta" and isinstance(map_event.get("usage"), dict):
                map_event["usage"]["output_tokens_details"] = {"thinking_tokens": self.count()}
                return self._dump(map_event)
        return text

    @staticmethod
    def _dump(map_body: dict) -> str:
        return json.dumps(map_body, ensure_ascii=False, separators=(",", ":"))
