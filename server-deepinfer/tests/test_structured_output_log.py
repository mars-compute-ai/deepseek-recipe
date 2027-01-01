"""The access line names what a request's answer is held to, and each new shape is logged once, without the schema."""

import json
import logging
from types import SimpleNamespace

import pytest
from deepinfer_server.service import Service
from deepinfer_server.structured_output_log import StructuredOutputLog
from test_guards import MAP_PATHS
from test_guards import make_client
from test_guards import mock_backend
from test_guards import text_body

SCHEMA = {
    "type": "object",
    "properties": {
        "secret_name": {"type": "string", "pattern": "^SECRET_VALUE$", "maxLength": 4000, "format": "uri"},
        "kind": {"enum": ["alpha_choice", "beta_choice", "gamma_choice"]},
        "items": {"type": "array", "items": {"type": "string", "format": "x-private-format"}, "maxItems": 3},
        "pattern": {"type": "string"},
    },
    "required": ["secret_name"],
    "additionalProperties": False,
}


def _request(tool_grammar=None, kind=None, schema=None, enforced=None):
    constraint = None if kind is None else SimpleNamespace(kind=kind, schema=schema)
    return SimpleNamespace(
        tool_call_grammar=tool_grammar, enforced_schema=enforced, resolve_output_constraint=lambda: constraint
    )


def _shape_lines(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.getMessage().startswith("structured output ")]


def test_kinds_follow_the_backend() -> None:
    kind_and_text = StructuredOutputLog.kind_and_text
    assert kind_and_text(_request()) is None
    assert kind_and_text(_request(kind="other", schema="x")) is None
    assert kind_and_text(_request(tool_grammar="root ::= x", kind="json", schema="{}")) == ("tool_grammar", "root ::= x")
    assert kind_and_text(_request(kind="json", schema='{"a": 1}', enforced='{"b": 2}')) == ("json_schema", '{"b": 2}')
    assert kind_and_text(_request(kind="json", schema='{"a": 1}')) == ("json_schema", '{"a": 1}')
    assert kind_and_text(_request(kind="json")) == ("json_object", "{}")
    assert kind_and_text(_request(kind="regex", schema="[a-z]+")) == ("regex", "[a-z]+")


def test_a_shape_is_logged_once_per_fingerprint_and_names_nothing_of_the_schema(caplog) -> None:
    caplog.set_level(logging.WARNING, logger=StructuredOutputLog.LOGGER_NAME)
    original = json.dumps(SCHEMA)
    enforced = original.replace('"pattern": "^SECRET_VALUE$", ', "")
    log = StructuredOutputLog()
    lines_a, lines_b = {}, {}
    log.add(lines_a, _request(kind="json", schema=original, enforced=enforced))
    log.add(lines_b, _request(kind="json", schema=original, enforced=enforced))
    assert lines_a == lines_b
    assert lines_a["so"] == "json_schema" and len(lines_a["so_fingerprint"]) == 16
    (line,) = _shape_lines(caplog)
    shape = json.loads(line.split(", ", 1)[1])
    assert shape["properties"] == 4 and shape["enum_values"] == 3 and shape["largest_enum"] == 3
    assert shape["maxLength_over_128"] == 1 and shape["additionalProperties_false"] == 1
    assert shape["formats"] == {"uri": 1, "other": 1}
    assert shape["patterns_not_enforced"] == 1 and "pattern" not in shape
    for text in ("secret_name", "SECRET_VALUE", "alpha_choice", "x-private-format", "kind"):
        assert text not in line


def test_a_tool_grammar_shape_counts_rules_and_repetitions(caplog) -> None:
    caplog.set_level(logging.WARNING, logger=StructuredOutputLog.LOGGER_NAME)
    grammar = 'root ::= "a" x\nx ::= [a-z]{1,200} y\ny ::= [0-9]{3}'
    map_line: dict = {}
    StructuredOutputLog().add(map_line, _request(tool_grammar=grammar))
    assert map_line["so"] == "tool_grammar"
    (line,) = _shape_lines(caplog)
    shape = json.loads(line.split(", ", 1)[1])
    assert shape == {"chars": len(grammar), "rules": 3, "repetitions": 2, "repetitions_over_128": 1, "largest_repetition": 200}


def test_an_unreadable_schema_is_said_so() -> None:
    assert StructuredOutputLog.shape("json_schema", "{not json") == {"chars": 9, "unreadable": True}


def test_an_unconstrained_request_adds_no_field() -> None:
    map_line: dict = {}
    StructuredOutputLog().add(map_line, _request())
    assert map_line == {}


def _access(caplog, request_id: str) -> dict:
    return next(
        json.loads(record.getMessage()) for record in caplog.records
        if record.name == Service.LOGGER_NAME and json.loads(record.getMessage()).get("request_id") == request_id
    )


@pytest.mark.parametrize("constrained", [True, False], ids=["json_schema", "plain"])
def test_the_access_line_carries_the_fields(caplog, constrained: bool) -> None:
    caplog.set_level(logging.INFO, logger=Service.LOGGER_NAME)
    body = text_body("chat_completions")
    if constrained:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}
    request_id = f"req-so-{constrained}"
    response = make_client(mock_backend()).post(MAP_PATHS["chat_completions"], json=body, headers={"x-request-id": request_id})
    assert response.status_code == 200, response.text
    line = _access(caplog, request_id)
    if constrained:
        assert line["so"] == "json_schema" and len(line["so_fingerprint"]) == 16
    else:
        assert "so" not in line and "so_fingerprint" not in line
