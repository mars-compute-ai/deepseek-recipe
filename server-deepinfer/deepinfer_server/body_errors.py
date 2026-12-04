"""A body the recipe cannot read, answered as DeepSeek's API answers it (vendor scan of 12-04, 76 requests).

DeepSeek's API reads a body with serde_path_to_error, so a body that is JSON but does not fit the request type gets a
422 whose message names the value's path and serde_json's position:
`Failed to deserialize the JSON body into the target type: <path>: <serde text> at line L column C`.
The recipe's error has the same serde text but neither path nor position, so the value is found here: by removing
parts of the body and seeing which removal changes the recipe's error.

The path and the position follow what serde prints for the vendor's request types. Where the fault lies inside a
value serde reads as a whole first (an enum, a field of several forms), the path stops at that value and the position
is where serde finished reading it.
"""

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass
from deepinfer_server.body_location import BodyLocator


class _DuplicateKey(Exception):
    """Ends a parse at the first object that gives a key twice."""


@dataclass(frozen=True)
class BodyError:
    """The vendor's answer to a body the recipe could not read.

    Attributes:
        status: 422, or 400 for the cases the vendor answers as a JSON syntax error
        message: the error message without the request id
        yields_on_tie: whether an error placed at the same position comes first: a duplicate inside a Chat message,
            which serde meets after a fault of a value before the second key, both placed at the message's end
    """

    status: int
    message: str
    yields_on_tie: bool = False


class BodyErrors:
    """Turn the recipe's `invalid request body: <serde text>` into DeepSeek's answer, for one protocol."""

    PREFIX_RECIPE = "invalid request body: "
    PREFIX_DATA = "Failed to deserialize the JSON body into the target type: "
    PREFIX_SYNTAX = "Failed to parse the request body as JSON: "
    STATUS_DATA = 422
    STATUS_SYNTAX = 400
    # a tag given a number: the vendor's tag reader takes a string or a map and reports a syntax error
    TEXT_TAG_NOT_STRING = "expected string or map"
    # a Chat role given a number
    TEXT_ROLE_NOT_STRING = "expected variant identifier"
    # the recipe's type names where the vendor's differ
    MAP_TYPE_NAMES = {
        "struct ChatCompletionThinking": "struct ThinkingOptions",
        "struct MessagesThinking": "struct ThinkingOptions",
        "enum ChatCompletionResponseFormat": "enum ResponseFormat",
        "struct ChatCompletionStreamOptions": "struct StreamOptions",
        "struct ChatCompletionFunctionDefinition": "struct RequestFunctionObject",
        "enum MessagesMessage": "enum MessageParam",
        "enum MessagesToolChoice": "enum AnthropicToolChoice",
        "struct MessagesMetadata": "struct Metadata",
        "struct ResponsesReasoningConfig": "struct ResponsesApiReasoningConfig",
        "struct ResponsesTextConfig": "struct ResponsesApiTextConfig",
    }
    # fields of several forms the vendor reads as a whole: a fault anywhere in one is reported at the end of the
    # object that holds it
    MAP_WHOLE_FIELDS = {"chat_completions": {"stop", "tool_choice"}, "messages": {"system"}, "responses": set()}
    MAX_PARSES = 64
    # a search costs about a second of a worker per MB, the GIL held for part of it; a larger body keeps the 400
    MAX_SEARCH_BYTES = 1 << 20

    def __init__(self, protocol_name: str, parse: Callable[[bytes], object]) -> None:
        """
        Args:
            protocol_name: "chat_completions", "messages" or "responses"
            parse: the recipe's reading of a body, raising ValueError with its message as for the request
        """
        self._protocol_name = protocol_name
        self._parse = parse
        self._num_parses = 0

    def answer(self, message: str, body: bytes, body_sent: bytes) -> BodyError | None:
        """The vendor's answer to the recipe's `message` for `body`, or None when the fault cannot be placed.

        Args:
            message: the recipe's error, `invalid request body: <serde text>`
            body: the body the recipe read, which `parse` reads again with parts removed
            body_sent: the body as the client sent it, for the position; the same JSON structure as `body`
        """
        if not message.startswith(self.PREFIX_RECIPE):
            return None
        text = message[len(self.PREFIX_RECIPE) :]
        try:
            root = json.loads(body)
        except (ValueError, RecursionError):
            return None
        locator = BodyLocator(body_sent)
        try:
            if text.startswith("missing field "):
                return self._missing_field(root, message, text, locator)
            if len(body) > self.MAX_SEARCH_BYTES:
                return None
            list_path = self._locate(root, message)
            if list_path is None:
                return None
            return self._error(list_path, text, root, locator)
        except (ValueError, IndexError, KeyError, RecursionError):
            return None

    @staticmethod
    def has_duplicate_key(body: bytes) -> bool:
        """Whether some object of the body gives a key twice: a cheap check, by the C parser, before the walk that
        places it."""

        def check(list_pairs: list) -> dict:
            map_object = dict(list_pairs)
            if len(map_object) != len(list_pairs):
                raise _DuplicateKey
            return map_object

        try:
            json.loads(body, object_pairs_hook=check)
        except _DuplicateKey:
            return True
        except (ValueError, RecursionError):
            return False
        return False

    def duplicate(self, body_sent: bytes) -> BodyError | None:
        """The vendor's 422 for the first key the body gives twice in one object, or None when there is none.

        serde rejects a field of a struct given twice, `duplicate field`, just after the second key. A key the struct
        does not know is ignored, given twice or not, and a free-form object (a schema, `logit_bias`, a tool call's
        input) is a map that keeps the last value; neither counts. Where serde reads the object whole (a message, a
        field of several forms, Responses `input`), the fault is reported as any other there.
        """
        if len(body_sent) > self.MAX_SEARCH_BYTES:
            return None
        try:
            # serde stops at the duplicate, so a key given twice above it holds its first value, the one the walk
            # goes through: the tree it probes keeps first values, where json.loads keeps last ones
            root = json.loads(body_sent, object_pairs_hook=self.first_values)
        except (ValueError, RecursionError):
            return None
        baseline = self._outcome(root)
        locator = BodyLocator(body_sent)
        found = locator.first_duplicate(lambda list_path, key: self._is_field(root, list_path, key, baseline))
        if found is None:
            return None
        list_path, key, end = found
        text = f"duplicate field `{key}`"
        try:
            region = next(
                (list_path[:length] for length in range(1, len(list_path) + 1) if self._is_whole(list_path[:length])),
                None,
            )
            if region is None:
                return self._data_error(self._path_text(list_path), text, locator, end)
            if self._is_message(region):
                start_message, end_message = locator.span(region)
                if self._protocol_name == "chat_completions":
                    if list_path == region and key == "role":
                        # the tag is looked for before the message is read, so its duplicate is met at the second key
                        return self._data_error(self._path_text(region), text, locator, end)
                    error = self._data_error(self._path_text(region), text, locator, locator.after_separator(end_message))
                    if list_path != region:
                        return error
                    message_text = body_sent.decode()[start_message:end_message]
                    is_yielding = self._has_fault_before(root, region, key, message_text)
                    return BodyError(error.status, error.message, yields_on_tie=is_yielding)
                # a Messages message is checked as an object of its own, like the body: just after the second key
                return self._data_error(self._path_text(region), text, locator, end)
            _, end_field = locator.span(region[:1])
            return self._data_error(self._path_text(region[:1]), text, locator, locator.after_field(end_field))
        except (ValueError, IndexError, KeyError):
            return None

    def _has_fault_before(self, root, region: list, key: str, message_text: str) -> bool:
        """Whether the Chat message at `region` has a fault the recipe reports, other than a missing field, among its
        fields before the second `key`: serde reads the buffered message's fields in order and meets that fault before
        the duplicate. A message without a role fails on its tag before any field is read."""
        list_captured: list = []

        def capture(list_pairs: list) -> dict:
            list_captured.append(list_pairs)
            return self.first_values(list_pairs)

        json.loads(message_text, object_pairs_hook=capture)
        list_pairs = list_captured[-1]
        if all(name != "role" for name, _ in list_pairs):
            return True
        list_keys = [name for name, _ in list_pairs]
        index_second = list_keys.index(key, list_keys.index(key) + 1)
        variant = copy.deepcopy(root)
        self._value(variant, region[:-1])[region[-1]] = self.first_values(list_pairs[:index_second])
        outcome = self._outcome(variant)
        if not outcome or "missing field" in outcome:
            return False
        # the fault is this message's when a plain message in its place clears it
        self._value(variant, region[:-1])[region[-1]] = {"role": "user", "content": ""}
        return self._outcome(variant) != outcome

    @staticmethod
    def first_values(list_pairs: list) -> dict:
        """An object with the first value of each key."""
        map_object: dict = {}
        for key, value in list_pairs:
            map_object.setdefault(key, value)
        return map_object

    # the objects DeepSeek's API was seen to refuse a duplicate field in (1b02675b's probe of 25 bodies, review of
    # #28): their shapes, an int standing for any array index. Elsewhere it serves the body, through a value serde
    # reads whole or untagged (a content or system block, a Responses input item, Chat's tool_choice object) or a
    # free-form map (a schema, logit_bias, a tool call's input), so a duplicate there is let through.
    MAP_DUPLICATE_OBJECTS = {
        "chat_completions": [[], ["thinking"], ["stream_options"], ["tools", 0], ["tools", 0, "function"], ["messages", 0],
                             ["messages", 0, "tool_calls", 0]],
        "messages": [[], ["thinking"], ["metadata"], ["messages", 0]],
        "responses": [[], ["reasoning"]],
    }

    def _is_duplicate_object(self, list_path: list) -> bool:
        """Whether the object at `list_path` is one whose duplicate fields the vendor refuses."""
        for list_shape in self.MAP_DUPLICATE_OBJECTS[self._protocol_name]:
            if len(list_shape) == len(list_path) and all(
                isinstance(step, int) if isinstance(shape, int) else step == shape
                for shape, step in zip(list_shape, list_path)
            ):
                return True
        return False

    def _is_field(self, root, list_path: list, key: str, baseline: str) -> bool:
        """Whether `key` of the object at `list_path` is a field whose duplicate the vendor refuses: the object is one
        it was seen to check, and the key a field the request type knows there, which a value it could never take
        shows by changing the recipe's answer. An unknown key is ignored, given twice or not."""
        if not self._is_duplicate_object(list_path):
            return False
        if self._num_parses >= self.MAX_PARSES:
            return False
        self._num_parses += 1
        variant = copy.deepcopy(root)
        try:
            holder = self._value(variant, list_path)
        except (KeyError, IndexError, TypeError):
            # inside the later copy of a key given twice where it is not counted, which the first-value tree lacks
            return False
        if not isinstance(holder, dict):
            return False
        holder[key] = [[[]]]
        return self._outcome(variant) != baseline

    def _missing_field(self, root, message: str, text: str, locator: BodyLocator) -> BodyError | None:
        """serde's missing field, at the end of the object that lacks it, with no path for the body itself.

        The object is the first item of an array, in body order, that lacks the field and whose removal changes the
        recipe's error; with none, it is the body. Inside a message the vendor names the message, at the end of its
        reading (fourth probe: 4a, 4b, 4e).
        """
        if not isinstance(root, dict):
            return None
        key = text[len("missing field `") :].split("`", 1)[0]
        for list_path in self._items_without(root, key, []):
            variant = copy.deepcopy(root)
            del self._value(variant, list_path[:-1])[list_path[-1]]
            if self._num_parses >= self.MAX_PARSES:
                break
            self._num_parses += 1
            if self._outcome(variant) == message:
                continue
            if self._is_message(list_path[:2]):
                _, end = locator.span(list_path[:2])
                if self._protocol_name == "chat_completions":
                    return self._data_error(self._path_text(list_path[:2]), text, locator, locator.after_separator(end))
                shown = list_path[:3] if list_path[2:3] == ["content"] else list_path[:2]
                return self._data_error(self._path_text(shown), text, locator, end)
            list_shown, index = self._shown([*list_path, "*"], root, locator) if self._is_inside_whole(list_path) else (
                list_path,
                locator.span(list_path)[1],
            )
            return self._data_error(self._path_text(list_shown), text, locator, index)
        _, end = locator.span([])
        return self._data_error("", text, locator, end)

    def _outcome(self, value) -> str:
        """The recipe's answer to a body: its error, or the empty string when it reads the body."""
        try:
            self._parse(json.dumps(value).encode())
        except ValueError as error:
            return str(error)
        return ""


    def _items_without(self, node, key: str, list_path: list):
        """The paths of the array items, in body order, that are objects without `key`."""
        if isinstance(node, dict):
            for name, value in node.items():
                yield from self._items_without(value, key, [*list_path, name])
        elif isinstance(node, list):
            for index, value in enumerate(node):
                if isinstance(value, dict) and key not in value:
                    yield [*list_path, index]
                yield from self._items_without(value, key, [*list_path, index])

    def _is_inside_whole(self, list_path: list) -> bool:
        return any(self._is_whole(list_path[:length]) for length in range(1, len(list_path) + 1))

    def _error(self, list_path: list, text: str, root, locator: BodyLocator) -> BodyError:
        text = self._vendor_text(text)
        if self._is_message(list_path) and isinstance(self._value(root, list_path), dict):
            # a message is read whole (Chat: tagged by role; Messages: adjacently tagged): the text tells whether the
            # role is at fault, the only field whose fault the vendor names apart
            text_role = self.TEXT_ROLE_NOT_STRING if self._protocol_name == "chat_completions" else self.TEXT_TAG_NOT_STRING
            is_role = text.endswith(text_role)
            if is_role and "role" in self._value(root, list_path):
                list_path = [*list_path, "role"]
            elif self._protocol_name == "messages":
                list_path = [*list_path, "content", "*"]
            else:
                list_path = [*list_path, "*"]
        elif self._protocol_name == "responses" and list_path == ["input"] and isinstance(self._value(root, list_path), list):
            list_path = ["input", "*"]
        is_in_input = self._protocol_name == "responses" and list_path[:1] == ["input"]
        if text.startswith("invalid type: ") and text.endswith(self.TEXT_TAG_NOT_STRING) and not is_in_input:
            _, end = locator.span(list_path)
            line, column = locator.line_column(end)
            return BodyError(
                self.STATUS_SYNTAX,
                f"{self.PREFIX_SYNTAX}{self._path_text(list_path)}: expected value at line {line} column {column}",
            )
        list_shown, index = self._shown(list_path, root, locator)
        return self._data_error(self._path_text(list_shown), text, locator, index)

    def _shown(self, list_path: list, root, locator: BodyLocator) -> tuple[list, int]:
        """The path the vendor prints and the index its position is at, for a fault at `list_path`."""
        protocol = self._protocol_name
        if list_path and list_path[0] in self.MAP_WHOLE_FIELDS[protocol]:
            _, end = locator.span(list_path[:1])
            return list_path[:1], locator.after_field(end)
        is_message = len(list_path) >= 2 and list_path[0] == "messages" and isinstance(list_path[1], int)
        if protocol == "chat_completions" and is_message and list_path[2:] != ["role"] and len(list_path) > 2:
            # a Chat message is an enum tagged by its role, read whole: list_path ends in "*", somewhere inside it
            _, end = locator.span(list_path[:2])
            return list_path[:2], locator.after_separator(end)
        if protocol == "messages" and is_message and list_path[2:3] == ["content"]:
            # a Messages message is an adjacently tagged enum, read whole
            _, end = locator.span(list_path[:2])
            return list_path[:3], end
        if protocol == "responses" and list_path[:1] == ["input"] and len(list_path) > 1:
            # input is a string or a list of items, read whole
            _, end = locator.span(["input"])
            return ["input"], locator.after_field(end)
        start, end = locator.span(list_path)
        value = self._value(root, list_path)
        # serde reports a map or a sequence where something else was expected before reading it, a scalar after
        return list_path, start if isinstance(value, (dict, list)) else end

    def _data_error(self, path: str, text: str, locator: BodyLocator, index: int) -> BodyError:
        line, column = locator.line_column(index)
        shown = f"{path}: " if path else ""
        return BodyError(self.STATUS_DATA, f"{self.PREFIX_DATA}{shown}{text} at line {line} column {column}")

    def _vendor_text(self, text: str) -> str:
        for name, vendor_name in self.MAP_TYPE_NAMES.items():
            if text.endswith(name):
                return text[: -len(name)] + vendor_name
        return text

    def _locate(self, root, message: str) -> list | None:
        """The path of the value the recipe's error is about, as serde meets it first in body order.

        At each level the keys or items of the current value are searched for the shortest prefix that, with
        everything after it removed, still draws the same error: serde reads in body order, so that prefix ends at the
        first part at fault, even when the same fault occurs again later. A value whose parts can all go without
        changing the error is the fault itself.
        """
        list_path: list = []
        node = root
        while isinstance(node, (dict, list)) and not self._is_whole(list_path):
            list_keys = list(node) if isinstance(node, dict) else list(range(len(node)))
            if not list_keys or not self._is_changed(root, list_path, list_keys, message):
                break
            # the error is unchanged with all the keys kept and changed with none: find the shortest prefix kept
            low, high = 0, len(list_keys)
            while high - low > 1:
                middle = (low + high) // 2
                if self._is_changed(root, list_path, list_keys[middle:], message):
                    low = middle
                else:
                    high = middle
            list_path.append(list_keys[high - 1])
            node = node[list_keys[high - 1]]
        return list_path

    def _is_whole(self, list_path: list) -> bool:
        """Whether the vendor reads the value at `list_path` whole, so a fault inside it is reported there."""
        if list_path[:1] and list_path[0] in self.MAP_WHOLE_FIELDS[self._protocol_name]:
            return True
        if self._is_message(list_path):
            return True
        return self._protocol_name == "responses" and list_path == ["input"]

    def _is_message(self, list_path: list) -> bool:
        """Whether `list_path` is one Chat or Messages message, which serde reads whole."""
        is_message = len(list_path) == 2 and list_path[0] == "messages" and isinstance(list_path[1], int)
        return is_message and self._protocol_name in ("chat_completions", "messages")

    def _is_changed(self, root, list_path: list, list_keys: list, message: str) -> bool:
        """Whether removing `list_keys` from the value at `list_path` changes the recipe's error."""
        if self._num_parses >= self.MAX_PARSES:
            raise ValueError("too many parses to place the error")
        self._num_parses += 1
        variant = copy.deepcopy(root)
        holder = self._value(variant, list_path)
        if isinstance(holder, dict):
            for key in list_keys:
                del holder[key]
        else:
            for index in sorted(list_keys, reverse=True):
                del holder[index]
        try:
            self._parse(json.dumps(variant).encode())
        except ValueError as error:
            return str(error) != message
        return True

    @staticmethod
    def _value(root, list_path: list):
        node = root
        for step in list_path:
            node = node[step]
        return node

    @staticmethod
    def _path_text(list_path: list) -> str:
        """The path as serde_path_to_error prints it: `a.b[0].c`."""
        text = ""
        for step in list_path:
            text += f"[{step}]" if isinstance(step, int) else (f".{step}" if text else step)
        return text
