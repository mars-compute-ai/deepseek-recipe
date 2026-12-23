"""A request body may arrive gzip-compressed (`Content-Encoding: gzip`), and is served as the same body sent plain.

A gateway far from the engine compresses a long prompt to shorten its upload (7 December 2026: from Singapore through
Cloudflare to Canada, a 700 KB body took about a second to arrive). The decoded body is capped, so a small compressed
body cannot expand without limit."""

import gzip
import json
import logging
import pytest
from deepinfer_server.service import Service
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import error_of
from test_guards import make_client
from test_guards import mock_backend
from test_guards import text_body

HEADERS_GZIP = {"content-type": "application/json", "content-encoding": "gzip"}


def encoded(body: dict) -> bytes:
    return gzip.compress(json.dumps(body).encode())


def access_lines(caplog: pytest.LogCaptureFixture) -> list[dict]:
    return [json.loads(record.getMessage()) for record in caplog.records if record.name == Service.LOGGER_NAME]


@pytest.mark.parametrize("protocol", list(MAP_PATHS))
def test_gzip_body_is_served_as_the_plain_body(protocol: str) -> None:
    client = make_client(mock_backend())
    body = text_body(protocol)
    plain = client.post(MAP_PATHS[protocol], json=body)
    compressed = client.post(MAP_PATHS[protocol], content=encoded(body), headers=HEADERS_GZIP)
    assert compressed.status_code == 200, compressed.text
    assert compressed.json()["usage"] == plain.json()["usage"]


def test_gzip_count_tokens_counts_as_plain() -> None:
    client = make_client(mock_backend())
    body = {"model": MODEL, "messages": text_body("messages")["messages"]}
    plain = client.post("/v1/messages/count_tokens", json=body)
    compressed = client.post("/v1/messages/count_tokens", content=encoded(body), headers=HEADERS_GZIP)
    assert compressed.status_code == 200, compressed.text
    assert compressed.json() == plain.json()


@pytest.mark.parametrize("encoding", ["identity", " GZIP "])
def test_encoding_names_are_read_as_http_reads_them(encoding: str) -> None:
    body = text_body("chat_completions")
    content = encoded(body) if encoding.strip().lower() == "gzip" else json.dumps(body).encode()
    response = make_client(mock_backend()).post(
        MAP_PATHS["chat_completions"],
        content=content,
        headers={"content-type": "application/json", "content-encoding": encoding},
    )
    assert response.status_code == 200, response.text


def test_access_log_records_the_decoded_body_and_the_wire_bytes(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=Service.LOGGER_NAME)
    body = text_body("chat_completions")
    content = encoded(body)
    response = make_client(mock_backend()).post(
        MAP_PATHS["chat_completions"], content=content, headers={**HEADERS_GZIP, "x-request-id": "req-gzip"}
    )
    assert response.status_code == 200, response.text
    line = next(line for line in access_lines(caplog) if line["request_id"] == "req-gzip")
    assert line["request_bytes"] == len(json.dumps(body).encode())
    assert line["wire_bytes"] == len(content)


@pytest.mark.parametrize("protocol", list(MAP_PATHS))
def test_other_encodings_are_refused_in_the_protocols_envelope(protocol: str) -> None:
    response = make_client(mock_backend()).post(
        MAP_PATHS[protocol],
        content=json.dumps(text_body(protocol)).encode(),
        headers={"content-type": "application/json", "content-encoding": "br"},
    )
    assert response.status_code == 415, response.text
    assert error_of(protocol, response)["type"] == "invalid_request_error"


@pytest.mark.parametrize(
    "content",
    [b"not gzip", encoded(text_body("chat_completions"))[:-6], encoded(text_body("chat_completions")) + b"trailing"],
    ids=["not-gzip", "truncated", "trailing-bytes"],
)
def test_a_body_that_is_not_one_whole_gzip_member_is_refused(content: bytes) -> None:
    response = make_client(mock_backend()).post(MAP_PATHS["chat_completions"], content=content, headers=HEADERS_GZIP)
    assert response.status_code == 400, response.text
    assert error_of("chat_completions", response)["type"] == "invalid_request_error"


def test_a_body_that_decodes_past_the_cap_is_refused_without_decoding_it_all() -> None:
    bomb = gzip.compress(b" " * (Service.MAX_DECODED_BODY_BYTES + 1))
    assert len(bomb) < 64 * 1024
    response = make_client(mock_backend()).post(MAP_PATHS["chat_completions"], content=bomb, headers=HEADERS_GZIP)
    assert response.status_code == 413, response.text
    assert error_of("chat_completions", response)["type"] == "invalid_request_error"
    assert response.headers[Service.HEADER_TIMING].startswith("body;dur=")
