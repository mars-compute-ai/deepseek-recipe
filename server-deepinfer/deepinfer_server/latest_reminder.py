"""`latest_reminder` messages, checked and rendered as DeepSeek's API does (vendor probe of 12-04).

A reminder carries `<date>,<weekday>,<location>,<platform>,<language>`: the first two fields are the date and the
weekday, the last two the platform and the language, and everything between is the location, which may hold commas
or be empty. It must be immediately followed by a user message. The recipe's Chat request renders reminders but checks
none of this; its Messages request knows no such role, so a Messages reminder is carried through conversion as a
marked user message and put back for rendering.
"""

import datetime
import json
import re
import uuid
from dataclasses import dataclass
from deepseek_recipe import Conversation
from deepseek_recipe import LatestReminderMessage
from deepseek_recipe import Message
from deepinfer_server.body_location import BodyLocator


@dataclass(frozen=True)
class ReminderError:
    """A request the reminder rules refuse.

    Attributes:
        message: the error message, as DeepSeek's API words it
        is_body_error: whether it is a deserialization error (422, line and column) rather than a 400
    """

    message: str
    is_body_error: bool = False


class LatestReminders:
    """The reminder rules of one protocol, and the carrying of Messages reminders through the recipe's conversion."""

    ROLE = "latest_reminder"
    MIN_FIELDS = 5
    SET_PLATFORMS = {"App", "Web"}
    # the languages DeepSeek's API knows (vendor probes of 12-04: these 9, by these exact names) and their weekday
    # names, Monday first, compared case-sensitively; the vendor confirmed each language's Friday, the other days are
    # the languages' standard names
    MAP_WEEKDAYS = {
        "English": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "中文": ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"],
        "日本語": ["月曜日", "火曜日", "水曜日", "木曜日", "金曜日", "土曜日", "日曜日"],
        "한국어": ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"],
        "Deutsch": ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"],
        "العربية": ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"],
        "हिन्दी": ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"],
        "ไทย": ["วันจันทร์", "วันอังคาร", "วันพุธ", "วันพฤหัสบดี", "วันศุกร์", "วันเสาร์", "วันอาทิตย์"],
        "Türkçe": ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"],
    }
    RE_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
    FORMAT_TAIL = (
        " Expected '<date>,<weekday>,<location>,<platform>,<language>' (e.g. '2026-11-09,Monday,Singapore,Web,English'):"
        " date in YYYY-MM-DD, weekday of that date in the reminder language, location may be empty, platform 'App' or"
        " 'Web', language a supported native language name."
    )
    MARKER = "\x00deepinfer-latest-reminder-"
    BODY_ERROR_PREFIX = "Failed to deserialize the JSON body into the target type: "

    def __init__(self, is_anthropic: bool) -> None:
        self._is_anthropic = is_anthropic

    def check(self, list_messages: list, body: bytes) -> ReminderError | None:
        """The first error of the reminders in `list_messages`, or None.

        Args:
            list_messages: the request's `messages`, parsed
            body: the request body as sent, for the position of a deserialization error
        """
        error = self.type_error(list_messages, body)
        if error is not None:
            return error
        # the first reminder at fault wins, and within one its fields are checked before its placement (third probe)
        for index, message in enumerate(list_messages):
            if not isinstance(message, dict) or message.get("role") != self.ROLE:
                continue
            detail = self.field_error(message["content"])
            if detail is not None:
                path = f"messages.{index}.content" if self._is_anthropic else f"messages[{index}].content"
                return ReminderError(f"Invalid '{path}': {detail}{self.FORMAT_TAIL}")
            following = list_messages[index + 1] if index + 1 < len(list_messages) else None
            if not isinstance(following, dict) or following.get("role") != "user":
                return ReminderError(self._placement_message(index))
        return None

    @classmethod
    def field_error(cls, content: str) -> str | None:
        """What is wrong with a reminder's fields, in DeepSeek's words, or None. The checks run in the order the vendor
        was seen to apply them: field count, date, platform, language, weekday."""
        list_fields = content.split(",")
        if len(list_fields) < cls.MIN_FIELDS:
            return f"latest_reminder must have at least {cls.MIN_FIELDS} comma-separated fields, got {len(list_fields)}."
        text_date, weekday, platform, language = list_fields[0], list_fields[1], list_fields[-2], list_fields[-1]
        date = None
        if cls.RE_DATE.fullmatch(text_date):
            try:
                date = datetime.date.fromisoformat(text_date)
            except ValueError:
                date = None
        if date is None:
            return f"invalid date '{text_date}'."
        if platform not in cls.SET_PLATFORMS:
            return f"unknown platform '{platform}'."
        if language not in cls.MAP_WEEKDAYS:
            return f"unknown language '{language}'."
        expected = cls.MAP_WEEKDAYS[language][date.weekday()]
        if weekday != expected:
            return (
                f"weekday '{weekday}' does not match date {text_date} in language '{language}', expected '{expected}'."
            )
        return None

    def type_error(self, list_messages: list, body: bytes) -> ReminderError | None:
        """The 422 of the first Messages reminder whose content is not text, or None. Chat's request type refuses such a
        reminder in the recipe's own deserialization; Messages', which has no reminder, cannot."""
        if not self._is_anthropic:
            return None
        for index, message in enumerate(list_messages):
            if isinstance(message, dict) and message.get("role") == self.ROLE:
                if "content" not in message:
                    return self._missing_content(index, body)
                content = message["content"]
                if not isinstance(content, str):
                    return self._type_error(index, content, body)
        return None

    def _missing_content(self, index: int, body: bytes) -> ReminderError:
        """The 422 of a Messages reminder without content: serde's missing field, at the end of the message."""
        message = f"{self.BODY_ERROR_PREFIX}messages[{index}]: missing field `content`"
        try:
            locator = BodyLocator(body)
            _, end = locator.span(["messages", index])
            line, column = locator.line_column(end)
        except (ValueError, IndexError):
            return ReminderError(message, is_body_error=True)
        return ReminderError(f"{message} at line {line} column {column}", is_body_error=True)

    def _placement_message(self, index: int) -> str:
        if self._is_anthropic:
            return f"messages.{index}: a `latest_reminder` message must be immediately followed by a `user` message"
        return (
            f"Invalid 'messages[{index}]': a message with role 'latest_reminder' must be immediately followed by a "
            "message with role 'user'."
        )

    def _type_error(self, index: int, content, body: bytes) -> ReminderError:
        """The 422 of a Messages reminder whose content is not a string, positioned where serde_json reports an invalid
        type: the bytes read before the value."""
        message = f"{self.BODY_ERROR_PREFIX}messages[{index}].content: invalid type: {self._serde_type(content)}, expected a string"
        try:
            locator = BodyLocator(body)
            start, end = locator.span(["messages", index, "content"])
            # serde reports a map or a sequence before reading it, a scalar after (fourth probe: 3g, 4c)
            line, column = locator.line_column(start if isinstance(content, (dict, list)) else end)
        except (ValueError, IndexError):
            # a body the walk reads otherwise than json.loads did, such as one with a key given twice: no position
            return ReminderError(message, is_body_error=True)
        return ReminderError(f"{message} at line {line} column {column}", is_body_error=True)

    @staticmethod
    def _serde_type(value) -> str:
        """The value's type as serde names it in an invalid-type error."""
        if isinstance(value, list):
            return "sequence"
        if isinstance(value, dict):
            return "map"
        if isinstance(value, bool):
            return f"boolean `{json.dumps(value)}`"
        if isinstance(value, int):
            return f"integer `{value}`"
        if isinstance(value, float):
            return f"floating point `{value}`"
        return "null"

    @classmethod
    def mark(cls, map_body: dict) -> dict[str, str]:
        """Replace each reminder of a Messages body with a user message carrying a marker; return each marker's content.

        The recipe's Messages request has no reminder role, and its conversion keeps each user message on its own, so
        the marker comes out as one user message that `restore` turns back into the reminder. Every request draws its
        own random markers, and only an exact marker is restored, so no text a client sends can pass for one.
        """
        map_contents = {}
        prefix = f"{cls.MARKER}{uuid.uuid4().hex}-"
        for message in map_body.get("messages") or []:
            if isinstance(message, dict) and message.get("role") == cls.ROLE:
                marker = f"{prefix}{len(map_contents)}"
                map_contents[marker] = message.get("content")
                message["role"] = "user"
                message["content"] = marker
        return map_contents

    @classmethod
    def restore(cls, conversation: Conversation, map_contents: dict[str, str]) -> Conversation:
        """The conversation with each marked user message turned back into its reminder."""
        list_messages: list[Message] = []
        for message in conversation.messages:
            content = message.content if message.role == "user" else None
            if content in map_contents:
                list_messages.append(LatestReminderMessage(map_contents[content]))
            else:
                list_messages.append(message)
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
