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
    """Walks a JSON body once and returns the string values equal to one value, with their paths and positions.

    Only a match has its line and column computed, so a walk is linear in the body's length. Nesting past serde_json's
    own limit of 128 levels ends the walk with no match, as the recipe's parser would refuse such a body anyway.
    """

    DECODER = json.JSONDecoder()
    SET_WHITESPACE = {" ", "\t", "\n", "\r"}
    MAX_DEPTH = 128

    def __init__(self, body: bytes) -> None:
        self._body = body
        self._text = ""
        self._value = ""
        self._list_found: list[StringValue] = []

    def find(self, value: str) -> list[StringValue]:
        """Every string value equal to `value`; an empty list when the body is not UTF-8 JSON or nests too deep."""
        self._value = value
        self._list_found = []
        try:
            self._text = self._body.decode()
            self._walk_value(0, "", 0)
        except (ValueError, IndexError, RecursionError):
            return []
        return self._list_found

    def replace(self, found: StringValue, value: str) -> bytes:
        """The body with the string `found` replaced by `value`."""
        return (self._text[: found.start] + json.dumps(value) + self._text[found.end :]).encode()

    def _skip(self, index: int) -> int:
        while self._text[index] in self.SET_WHITESPACE:
            index += 1
        return index

    def _walk_value(self, index: int, path: str, depth: int) -> int:
        index = self._skip(index)
        char = self._text[index]
        if char in "{[":
            if depth >= self.MAX_DEPTH:
                raise ValueError("nested too deep")
            if char == "{":
                return self._walk_object(index + 1, path, depth + 1)
            return self._walk_array(index + 1, path, depth + 1)
        if char == '"':
            value, end = json.decoder.scanstring(self._text, index + 1)
            if value == self._value:
                self._list_found.append(self._string_value(path, value, index, end))
            return end
        _, end = self.DECODER.raw_decode(self._text, index)
        return end

    def _walk_object(self, index: int, path: str, depth: int) -> int:
        index = self._skip(index)
        if self._text[index] == "}":
            return index + 1
        while True:
            index = self._skip(index)
            key, index = json.decoder.scanstring(self._text, index + 1)
            index = self._skip(index)
            if self._text[index] != ":":
                raise ValueError("expected a colon")
            index = self._walk_value(index + 1, f"{path}.{key}" if path else key, depth)
            index = self._skip(index)
            if self._text[index] == "}":
                return index + 1
            if self._text[index] != ",":
                raise ValueError("expected a comma")
            index += 1

    def _walk_array(self, index: int, path: str, depth: int) -> int:
        index = self._skip(index)
        if self._text[index] == "]":
            return index + 1
        position = 0
        while True:
            index = self._walk_value(index, f"{path}[{position}]", depth)
            index = self._skip(index)
            if self._text[index] == "]":
                return index + 1
            if self._text[index] != ",":
                raise ValueError("expected a comma")
            index += 1
            position += 1

    def _string_value(self, path: str, value: str, start: int, end: int) -> StringValue:
        line_start = self._text.rfind("\n", 0, end) + 1
        return StringValue(
            path=path or ".",
            value=value,
            line=self._text.count("\n", 0, end) + 1,
            column=len(self._text[line_start:end].encode()),
            start=start,
            end=end,
        )
