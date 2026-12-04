"""Where a string value sits in a JSON request body, to name it as DeepSeek's API does in a rejection."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class StringValue:
    """One string value of a JSON body.

    Attributes:
        path: the path serde_path_to_error prints, such as "thinking.type" or "messages[0].role"
        value: the decoded string
        line: the 1-based line of the byte after the closing quote, as serde_json reports it
        column: the bytes read on that line up to and including the closing quote, as serde_json reports it
        start: the index of the opening quote in the decoded body
        end: the index just after the closing quote in the decoded body
    """

    path: str
    value: str
    line: int
    column: int
    start: int
    end: int


class BodyLocator:
    """Walks a JSON body and yields every string value with its path and serde_json position."""

    DECODER = json.JSONDecoder()
    SET_WHITESPACE = {" ", "\t", "\n", "\r"}

    def __init__(self, body: bytes) -> None:
        self._body = body
        self._text = ""

    def find(self, value: str) -> list[StringValue]:
        """Every string value equal to `value`; an empty list when the body is not UTF-8 JSON or nests too deep."""
        try:
            self._text = self._body.decode()
            return [item for item in self._walk_value(0, "")[1] if item.value == value]
        except (ValueError, IndexError, RecursionError):
            return []

    def replace(self, found: StringValue, value: str) -> bytes:
        """The body with the string `found` replaced by `value`."""
        return (self._text[: found.start] + json.dumps(value, ensure_ascii=False) + self._text[found.end :]).encode()

    def _skip(self, index: int) -> int:
        while self._text[index] in self.SET_WHITESPACE:
            index += 1
        return index

    def _walk_value(self, index: int, path: str) -> tuple[int, list[StringValue]]:
        index = self._skip(index)
        char = self._text[index]
        if char == "{":
            return self._walk_object(index + 1, path)
        if char == "[":
            return self._walk_array(index + 1, path)
        if char == '"':
            value, end = json.decoder.scanstring(self._text, index + 1)
            return end, [self._string_value(path, value, index, end)]
        _, end = self.DECODER.raw_decode(self._text, index)
        return end, []

    def _walk_object(self, index: int, path: str) -> tuple[int, list[StringValue]]:
        list_values = []
        index = self._skip(index)
        if self._text[index] == "}":
            return index + 1, list_values
        while True:
            index = self._skip(index)
            key, index = json.decoder.scanstring(self._text, index + 1)
            index = self._skip(index)
            if self._text[index] != ":":
                raise ValueError("expected a colon")
            index, list_child = self._walk_value(index + 1, f"{path}.{key}" if path else key)
            list_values.extend(list_child)
            index = self._skip(index)
            if self._text[index] == "}":
                return index + 1, list_values
            if self._text[index] != ",":
                raise ValueError("expected a comma")
            index += 1

    def _walk_array(self, index: int, path: str) -> tuple[int, list[StringValue]]:
        list_values = []
        index = self._skip(index)
        if self._text[index] == "]":
            return index + 1, list_values
        position = 0
        while True:
            index, list_child = self._walk_value(index, f"{path}[{position}]")
            list_values.extend(list_child)
            index = self._skip(index)
            if self._text[index] == "]":
                return index + 1, list_values
            if self._text[index] != ",":
                raise ValueError("expected a comma")
            index += 1
            position += 1

    def _string_value(self, path: str, value: str, start: int, end: int) -> StringValue:
        consumed = self._text[:end]
        line_start = consumed.rfind("\n") + 1
        return StringValue(
            path=path or ".",
            value=value,
            line=consumed.count("\n") + 1,
            column=len(consumed[line_start:].encode()),
            start=start,
            end=end,
        )
