"""latest_reminder on Chat and Messages, as DeepSeek's API answers it (vendor probe of 12-04, 27 requests)."""

import json
import pytest
from deepinfer_server.body_location import BodyLocator
from deepinfer_server.latest_reminder import LatestReminders
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import TOKENIZER
from test_guards import make_client
from test_vendor_parity import ThinkingBackend

REMINDER = "2026-12-04,Friday,Singapore,Web,English"
QUESTION = "What is today's date? Answer with the date only."
TAIL = LatestReminders.FORMAT_TAIL


@pytest.fixture
def backend() -> ThinkingBackend:
    return ThinkingBackend()


def post(backend, protocol: str, list_messages: list, **map_extra):
    body = {"model": MODEL, "max_tokens": 20, "thinking": {"type": "disabled"}, "messages": list_messages, **map_extra}
    return make_client(backend).post(MAP_PATHS[protocol], json=body)


def error_of(response) -> dict:
    return response.json()["error"]


@pytest.mark.parametrize("protocol", ["chat_completions", "messages"])
def test_a_reminder_followed_by_a_user_message_is_rendered_alike(backend, protocol: str) -> None:
    """Messages serves the role as Chat does, with the same prompt (vendor: 31 input tokens on both)."""
    response = post(backend, protocol, [{"role": "latest_reminder", "content": REMINDER}, {"role": "user", "content": QUESTION}])
    assert response.status_code == 200, response.text
    usage = response.json()["usage"]
    assert usage.get("prompt_tokens", usage.get("input_tokens")) == 31


def test_messages_renders_the_reminder_where_chat_does(backend) -> None:
    list_messages = [
        {"role": "latest_reminder", "content": REMINDER},
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": "2026-12-04"},
        {"role": "latest_reminder", "content": "2026-12-05,Saturday,Singapore,Web,English"},
        {"role": "user", "content": QUESTION},
    ]
    list_token_ids = []
    for protocol, map_extra in [("chat_completions", {}), ("messages", {})]:
        list_chat = [{"role": "system", "content": "Be terse."}, *list_messages] if protocol == "chat_completions" else list_messages
        map_system = {"system": "Be terse."} if protocol == "messages" else {}
        response = post(backend, protocol, list_chat, **map_system, **map_extra)
        assert response.status_code == 200, response.text
        list_token_ids.append(backend.list_requests[-1].list_token_ids)
    assert list_token_ids[0] == list_token_ids[1]


@pytest.mark.parametrize(
    ("list_messages", "index"),
    [
        ([{"role": "user", "content": QUESTION}, {"role": "latest_reminder", "content": REMINDER}], 1),
        ([{"role": "latest_reminder", "content": REMINDER}, {"role": "assistant", "content": "OK."}], 0),
    ],
    ids=["last", "then_assistant"],
)
def test_a_reminder_must_be_followed_by_a_user_message(backend, list_messages: list, index: int) -> None:
    chat = post(backend, "chat_completions", list_messages)
    assert chat.status_code == 400
    assert error_of(chat) == {
        "message": f"Invalid 'messages[{index}]': a message with role 'latest_reminder' must be immediately followed by "
        "a message with role 'user'.",
        "type": "invalid_request_error",
        "param": None,
        "code": "invalid_request_error",
    }
    messages = post(backend, "messages", list_messages)
    assert messages.status_code == 400
    assert messages.json() == {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": f"messages.{index}: a `latest_reminder` message must be immediately followed by a `user` message",
        },
    }


@pytest.mark.parametrize(
    ("content", "detail"),
    [
        ("2026-12-04", "latest_reminder must have at least 5 comma-separated fields, got 1."),
        ("2026-12-04,Friday,Web,English", "latest_reminder must have at least 5 comma-separated fields, got 4."),
        ("2026-12-04,Friday,Singapore,Web,English,Extra", "unknown platform 'English'."),
        ("2026-13-04,Friday,Singapore,Web,English", "invalid date '2026-13-04'."),
        ("2026-12-04,Friday,Singapore,Mobile,English", "unknown platform 'Mobile'."),
        ("2026-12-04,Friday,Singapore,Web,Klingon", "unknown language 'Klingon'."),
        (
            "2026-12-04,Monday,Singapore,Web,English",
            "weekday 'Monday' does not match date 2026-12-04 in language 'English', expected 'Friday'.",
        ),
        (
            "2026-12-04,friday,Singapore,Web,English",
            "weekday 'friday' does not match date 2026-12-04 in language 'English', expected 'Friday'.",
        ),
        (
            "2026-12-04,,Singapore,Web,English",
            "weekday '' does not match date 2026-12-04 in language 'English', expected 'Friday'.",
        ),
    ],
    ids=["one_field", "four_fields", "six_fields", "bad_date", "bad_platform", "unknown_language", "wrong_weekday",
         "lowercase_weekday", "empty_weekday"],
)
def test_reminder_fields_are_checked(backend, content: str, detail: str) -> None:
    list_messages = [{"role": "latest_reminder", "content": content}, {"role": "user", "content": QUESTION}]
    chat = post(backend, "chat_completions", list_messages)
    assert chat.status_code == 400
    assert error_of(chat)["message"] == f"Invalid 'messages[0].content': {detail}{TAIL}"
    assert error_of(chat)["code"] == "invalid_request_error"
    messages = post(backend, "messages", list_messages)
    assert messages.status_code == 400
    assert error_of(messages)["message"] == f"Invalid 'messages.0.content': {detail}{TAIL}"


@pytest.mark.parametrize(
    "content",
    ["2026-12-04,Friday,,Web,English", "2026-12-04,Friday,Singapore, SG,Web,English", "2026-12-04,星期五,北京,App,中文"],
    ids=["empty_location", "location_with_comma", "chinese"],
)
def test_reminders_the_vendor_accepts(backend, content: str) -> None:
    list_messages = [{"role": "latest_reminder", "content": content}, {"role": "user", "content": QUESTION}]
    for protocol in ("chat_completions", "messages"):
        response = post(backend, protocol, list_messages)
        assert response.status_code == 200, (protocol, response.text)


def test_a_messages_reminder_that_is_not_text_is_a_422(backend) -> None:
    """The vendor's own body (compact, model deepseek-flash) puts the error at column 121, where the value starts."""
    list_messages = [
        {"role": "latest_reminder", "content": [{"type": "text", "text": REMINDER}]},
        {"role": "user", "content": QUESTION},
    ]
    vendor_body = {"model": "deepseek-flash", "max_tokens": 20, "thinking": {"type": "disabled"}, "messages": list_messages}
    assert BodyLocator(json.dumps(vendor_body, separators=(",", ":")).encode()).value_start(["messages", 0, "content"]) == (1, 121)
    response = post(backend, "messages", list_messages)
    assert response.status_code == 422
    message = error_of(response)["message"]
    assert message.startswith(
        "Failed to deserialize the JSON body into the target type: messages[0].content: invalid type: sequence, "
        "expected a string at line 1 column "
    )


def test_a_system_message_before_the_reminder(backend) -> None:
    list_messages = [{"role": "latest_reminder", "content": REMINDER}, {"role": "user", "content": QUESTION}]
    chat = post(backend, "chat_completions", [{"role": "system", "content": "Be terse."}, *list_messages])
    messages = post(backend, "messages", list_messages, system="Be terse.")
    assert chat.status_code == messages.status_code == 200
    assert chat.json()["usage"]["prompt_tokens"] == messages.json()["usage"]["input_tokens"]


@pytest.mark.parametrize(
    ("language", "friday"),
    [("English", "Friday"), ("中文", "星期五"), ("日本語", "金曜日"), ("한국어", "금요일"), ("Deutsch", "Freitag"),
     ("العربية", "الجمعة"), ("हिन्दी", "शुक्रवार"), ("ไทย", "วันศุกร์"), ("Türkçe", "Cuma")],
)
def test_the_languages_the_vendor_knows(backend, language: str, friday: str) -> None:
    """The nine languages of the vendor's second probe, each with its Friday as the vendor spells it."""
    content = f"2026-12-04,{friday},X,Web,{language}"
    response = post(backend, "chat_completions", [{"role": "latest_reminder", "content": content}, {"role": "user", "content": QUESTION}])
    assert response.status_code == 200, response.text
    wrong = post(backend, "chat_completions", [{"role": "latest_reminder", "content": f"2026-12-04,Xday,X,Web,{language}"}, {"role": "user", "content": QUESTION}])
    assert f"expected '{friday}'." in error_of(wrong)["message"]


@pytest.mark.parametrize("language", ["Español", "Français", "Русский", "繁體中文", "简体中文", "Chinese", "english"])
def test_languages_the_vendor_does_not_know(backend, language: str) -> None:
    content = f"2026-12-04,Friday,X,Web,{language}"
    response = post(backend, "chat_completions", [{"role": "latest_reminder", "content": content}, {"role": "user", "content": QUESTION}])
    assert response.status_code == 400
    assert error_of(response)["message"].startswith(f"Invalid 'messages[0].content': unknown language '{language}'.")


@pytest.mark.parametrize(
    ("content", "detail"),
    [
        ("2026-13-04,Friday,X,Mobile,English", "invalid date '2026-13-04'."),
        ("2026-13-04,Friday,X,Web,Klingon", "invalid date '2026-13-04'."),
        ("2026-12-04,Monday,X,Mobile,English", "unknown platform 'Mobile'."),
        ("2026-12-04,Monday,X,Web,Klingon", "unknown language 'Klingon'."),
        ("2026-13-04,Friday,Web,English", "latest_reminder must have at least 5 comma-separated fields, got 4."),
    ],
    ids=["date_before_platform", "date_before_language", "platform_before_weekday", "language_before_weekday",
         "count_before_date"],
)
def test_the_order_of_the_checks(backend, content: str, detail: str) -> None:
    """The vendor's order, from its second probe: field count, date, platform, language, weekday."""
    response = post(backend, "chat_completions", [{"role": "latest_reminder", "content": content}, {"role": "user", "content": QUESTION}])
    assert error_of(response)["message"] == f"Invalid 'messages[0].content': {detail}{TAIL}"


@pytest.mark.parametrize(
    "content",
    [LatestReminders.MARKER + "7", LatestReminders.MARKER + "x", LatestReminders.MARKER + "0",
     [{"type": "text", "text": LatestReminders.MARKER + "9"}]],
    ids=["unknown_index", "not_a_number", "index_zero", "text_block"],
)
def test_a_user_message_that_looks_like_a_marker_stays_a_user_message(backend, content) -> None:
    """A client cannot pass text for the marker that carries a Messages reminder through conversion: each request draws
    its own, and only an exact one is turned back (1b02675b's review of #26: these gave 500s, or a second reminder)."""
    list_messages = [
        {"role": "latest_reminder", "content": REMINDER},
        {"role": "user", "content": content},
    ]
    response = post(backend, "messages", list_messages)
    assert response.status_code == 200, response.text
    list_reminder_ids = TOKENIZER.encode("<｜latest_reminder｜>")
    list_token_ids = backend.list_requests[-1].list_token_ids
    num_reminders = sum(
        list_token_ids[index : index + len(list_reminder_ids)] == list_reminder_ids for index in range(len(list_token_ids))
    )
    assert num_reminders == 1


def test_a_body_with_messages_given_twice_is_no_500(backend) -> None:
    """json.loads keeps the last `messages`, a walk of the body meets the first: no 500 (f6a73b47's review of #26), and
    since the duplicate field is found, the vendor's own answer to it."""
    body = (
        b'{"model": "' + MODEL.encode() + b'", "max_tokens": 8, "messages": [], '
        b'"messages": [{"role": "latest_reminder", "content": 5}, {"role": "user", "content": "hi"}]}'
    )
    response = make_client(backend).post(MAP_PATHS["messages"], content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422, response.text
    column = body.rindex(b'"messages"') + len(b'"messages"')
    assert error_of(response)["message"] == (
        f"Failed to deserialize the JSON body into the target type: duplicate field `messages` at line 1 column {column}"
    )


def test_the_fields_of_a_reminder_come_before_its_placement(backend) -> None:
    """One reminder with bad fields and no user message after it: the fields are reported (third probe, 3i and 3l)."""
    list_messages = [{"role": "user", "content": QUESTION}, {"role": "latest_reminder", "content": "2026-12-04"}]
    for protocol, path in [("chat_completions", "messages[1].content"), ("messages", "messages.1.content")]:
        response = post(backend, protocol, list_messages)
        assert response.status_code == 400
        assert error_of(response)["message"].startswith(f"Invalid '{path}': latest_reminder must have at least 5")


def test_a_typed_responses_item_of_an_unknown_role_is_dropped(backend) -> None:
    """DeepSeek's Responses drops a `"type": "message"` item whose role it does not know, latest_reminder included:
    the prompt is that of the request without it (third probe, 1d and 1h)."""
    user = {"type": "message", "role": "user", "content": QUESTION}
    list_token_ids = []
    for list_input in ([user], [{"type": "message", "role": "latest_reminder", "content": REMINDER}, user],
                       [{"type": "message", "role": "narrator", "content": REMINDER}, user]):
        body = {"model": MODEL, "max_output_tokens": 20, "reasoning": {"effort": "none"}, "input": list_input}
        response = make_client(backend).post(MAP_PATHS["responses"], json=body)
        assert response.status_code == 200, response.text
        list_token_ids.append(backend.list_requests[-1].list_token_ids)
    assert list_token_ids[0] == list_token_ids[1] == list_token_ids[2]


def test_a_messages_reminder_without_content_is_a_422(backend) -> None:
    """serde's missing field at the end of the message, rather than a 500 (f6a73b47's review of 78cdd15, B1)."""
    body = (
        b'{"model": "' + MODEL.encode() + b'", "max_tokens": 8, "messages": [{"role": "latest_reminder"}, '
        b'{"role": "user", "content": "hi"}]}'
    )
    response = make_client(backend).post(MAP_PATHS["messages"], content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422, response.text
    column = body.index(b'"latest_reminder"}') + len(b'"latest_reminder"}')
    assert error_of(response)["message"] == (
        f"Failed to deserialize the JSON body into the target type: messages[0]: missing field `content` at line 1 column {column}"
    )


@pytest.mark.parametrize("order", ["before", "after"])
def test_a_reminder_error_without_a_place_beside_another_body_error_is_no_500(backend, order: str) -> None:
    """A duplicated `messages`, a non-text reminder and a bad temperature: a 4xx, not a 500 (B2)."""
    messages = (
        b'"messages": [], "messages": [{"role": "latest_reminder", "content": 5}, {"role": "user", "content": "hi"}]'
    )
    temperature = b'"temperature": "hot"'
    fields = b", ".join([temperature, messages] if order == "before" else [messages, temperature])
    body = b'{"model": "' + MODEL.encode() + b'", "max_tokens": 8, ' + fields + b"}"
    response = make_client(backend).post(MAP_PATHS["messages"], content=body, headers={"content-type": "application/json"})
    assert 400 <= response.status_code < 500, response.text


@pytest.mark.parametrize(
    ("map_extra", "prompt_tokens"), [({}, 3), ({"instructions": "Be brief."}, 7)], ids=["empty_prompt", "instructions"]
)
def test_a_responses_input_of_dropped_items_only_is_served(backend, map_extra: dict, prompt_tokens: int) -> None:
    """The vendor checks the input is not empty before it drops unknown-role items, so an input of those only is served:
    an empty prompt of 3 tokens, or the instructions alone, 7 (fourth probe: 2a, 2d, 2b)."""
    body = {"model": MODEL, "max_output_tokens": 20, "reasoning": {"effort": "none"},
            "input": [{"type": "message", "role": "latest_reminder", "content": REMINDER}], **map_extra}
    response = make_client(backend).post(MAP_PATHS["responses"], json=body)
    assert response.status_code == 200, response.text
    assert response.json()["usage"]["input_tokens"] == prompt_tokens


def test_an_input_that_looks_like_the_empty_marker_stays(backend) -> None:
    """The empty input's marker is drawn for each request: a client's input of the marker's fixed part is its own."""
    from deepinfer_server.service import Service  # noqa: PLC0415

    body = {"model": MODEL, "max_output_tokens": 20, "reasoning": {"effort": "none"}, "input": Service.EMPTY_INPUT_MARKER}
    response = make_client(backend).post(MAP_PATHS["responses"], json=body)
    assert response.status_code == 200, response.text
    assert response.json()["usage"]["input_tokens"] > 3
