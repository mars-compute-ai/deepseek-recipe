"""Every protocol answer says where the service's own time went before its headers.

A gateway in front of the engine reads `x-engine-timing` (Server-Timing syntax, milliseconds) to split a request's
time into the upload of its body, the service's preparation and the wait for the engine, which its own clock cannot
tell apart (7 December 2026: a request from Singapore spent 1.2 ms per KB in what the access log called preparation,
0.42 of it actual preparation and the rest the body still arriving)."""

import json
import logging
import re
import pytest
from deepinfer_server.service import Service
from test_guards import MAP_PATHS
from test_guards import make_client
from test_guards import mock_backend
from test_guards import text_body

TIMING = re.compile(r"^([a-z]+);dur=(\d+\.\d)$")


def stages(response) -> dict[str, float]:
    """The timing header's stages, in order, as name -> milliseconds."""
    header = response.headers[Service.HEADER_TIMING]
    map_stages = {}
    for part in header.split(", "):
        match = TIMING.match(part)
        assert match, header
        map_stages[match.group(1)] = float(match.group(2))
    return map_stages


def access_lines(caplog: pytest.LogCaptureFixture) -> list[dict]:
    return [json.loads(record.getMessage()) for record in caplog.records if record.name == Service.LOGGER_NAME]


@pytest.mark.parametrize("protocol", list(MAP_PATHS))
@pytest.mark.parametrize("is_stream", [True, False], ids=["stream", "body"])
def test_answer_carries_body_prepare_and_first(protocol: str, is_stream: bool) -> None:
    response = make_client(mock_backend()).post(MAP_PATHS[protocol], json=text_body(protocol, stream=is_stream))
    assert response.status_code == 200, response.text
    map_stages = stages(response)
    assert list(map_stages) == ["body", "prepare", "first"]
    assert all(value >= 0 for value in map_stages.values())


def test_refusal_carries_the_stages_it_reached() -> None:
    body = {**text_body("chat_completions"), "max_tokens": 0}
    response = make_client(mock_backend()).post(MAP_PATHS["chat_completions"], json=body)
    assert response.status_code == 400, response.text
    assert list(stages(response)) == ["body", "prepare"]


def test_access_log_keeps_prepare_seconds_and_adds_body_seconds(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=Service.LOGGER_NAME)
    response = make_client(mock_backend()).post(
        MAP_PATHS["chat_completions"],
        json=text_body("chat_completions"),
        headers={"x-request-id": "req-timing"},
    )
    assert response.status_code == 200, response.text
    line = next(line for line in access_lines(caplog) if line["request_id"] == "req-timing")
    assert 0 <= line["body_seconds"] <= line["prepare_seconds"] <= line["seconds"]
