"""Where a string value sits in a JSON request body, to name it as DeepSeek's API does in a rejection."""

import json
from collections.abc import Callable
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


class _DuplicateFound(Exception):
    """Ends a walk at the first key given twice in one object."""

    def __init__(self, list_path: list, key: str, end: int) -> None:
        super().__init__(key)
        self.list_path = list_path
        self.key = key
        self.end = end


class _EnoughFound(Exception):
    """Ends a walk that has found as many matches as were asked for."""


class BodyLocator:
    """Walks a JSON body once and returns the string values equal to one value, with their paths and positions.

    Only a match has its line and column computed, and the walk stops at the most matches the caller wants, so a call
    costs the body's length times at most that many. Nesting past serde_json's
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
        self._max_count = 0

    def find(self, value: str, max_count: int) -> list[StringValue]:
        """The string values equal to `value`, in body order, at most `max_count` of them; an empty list when the body
        is not UTF-8 JSON or nests too deep before the walk ends."""
        self._value = value
        self._list_found = []
        self._max_count = max_count
        try:
            self._text = self._body.decode()
            self._walk_value(0, "", 0)
        except _EnoughFound:
            pass
        except (ValueError, IndexError, RecursionError):
            return []
        return self._list_found

    def value_start(self, list_path: list) -> tuple[int, int]:
        """The line and column serde_json reports for an invalid type at `list_path` (object keys and array indexes):
        the bytes read before the value. The body must be JSON that holds the path."""
        start, _ = self.span(list_path)
        return self.line_column(start)

    def span(self, list_path: list) -> tuple[int, int]:
        """The decoded body's indexes where the value at `list_path` starts and just past where it ends."""
        self._text = self._body.decode()
        index = self._skip(0)
        for step in list_path:
            if isinstance(step, int):
                if self._text[index] != "[":
                    raise ValueError("expected an array")
                index = self._skip(index + 1)
                for _ in range(step):
                    _, index = self.DECODER.raw_decode(self._text, index)
                    index = self._skip(self._skip(index) + 1)
            else:
                if self._text[index] != "{":
                    raise ValueError("expected an object")
                index = self._skip(index + 1)
                while True:
                    key, index = json.decoder.scanstring(self._text, index + 1)
                    index = self._skip(self._skip(index) + 1)
                    if key == step:
                        break
                    _, index = self.DECODER.raw_decode(self._text, index)
                    index = self._skip(self._skip(index) + 1)
        _, end = self.DECODER.raw_decode(self._text, index)
        return index, end

    def after_separator(self, index: int) -> int:
        """The index past the whitespace, then a "," or a closing bracket and the whitespace after a ",", from `index`."""
        index = self._skip(index)
        if self._text[index] == ",":
            return self._skip(index + 1)
        return index + 1 if self._text[index] in "]}" else index

    def first_duplicate(self, is_counted: Callable[[list, str], bool]) -> tuple[list, str, int] | None:
        """The first key given twice in one object, in body order, that `is_counted(object path, key)` accepts: the
        object's path, the key, and the index just after the second key's closing quote, where serde_json reports
        `duplicate field`. None when there is none, or when the body is not UTF-8 JSON or nests deeper than serde_json's
        limit."""
        self._is_counted = is_counted
        try:
            self._text = self._body.decode()
            self._walk_for_duplicate(self._skip(0), [], 0)
        except _DuplicateFound as found:
            return found.list_path, found.key, found.end
        except (ValueError, IndexError, RecursionError):
            return None
        return None

    def _walk_for_duplicate(self, index: int, list_path: list, depth: int) -> int:
        index = self._skip(index)
        char = self._text[index]
        if char not in "{[":
            _, end = self.DECODER.raw_decode(self._text, index)
            return end
        if depth >= self.MAX_DEPTH:
            raise ValueError("nested too deep")
        index = self._skip(index + 1)
        if char == "[":
            position = 0
            if self._text[index] == "]":
                return index + 1
            while True:
                index = self._skip(self._walk_for_duplicate(index, [*list_path, position], depth + 1))
                if self._text[index] == "]":
                    return index + 1
                index += 1
                position += 1
        set_keys: set[str] = set()
        if self._text[index] == "}":
            return index + 1
        while True:
            key, end_key = json.decoder.scanstring(self._text, self._skip(index) + 1)
            if key in set_keys and self._is_counted(list_path, key):
                raise _DuplicateFound(list_path, key, end_key)
            set_keys.add(key)
            index = self._skip(end_key) + 1
            index = self._skip(self._walk_for_duplicate(index, [*list_path, key], depth + 1))
            if self._text[index] == "}":
                return index + 1
            index += 1

    def after_field(self, index: int) -> int:
        """Where serde stands after a field it read whole: past the value, and past the object's `}` when the field
        was the object's last; a `,` after the value is not read yet."""
        following = self._skip(index)
        return following + 1 if following < len(self._text) and self._text[following] == "}" else index

    def line_column(self, index: int) -> tuple[int, int]:
        """serde_json's line and column of the decoded body's `index`: the bytes read on that line before it."""
        consumed = self._text[:index]
        return consumed.count("\n") + 1, len(consumed[consumed.rfind("\n") + 1 :].encode())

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
                if len(self._list_found) >= self._max_count:
                    raise _EnoughFound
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
