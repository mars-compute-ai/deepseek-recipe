"""A request sent with `x-hold-id` is read and prepared, then held, with no generation, until its admission decision.

A relay near the caller sends the body to the engine while the gateway's admission runs far away (7 December 2026:
the body crossing the Pacific and admission in Tokyo took turns, each several hundred milliseconds). The decision comes
from the admitting gateway, with a key of its own: `go` starts the generation, `cancel` ends the request. A decision
may arrive before its body."""

import asyncio
import json
import logging
import threading
import time
import pytest
from fastapi.testclient import TestClient
from deepinfer_server.service import Service
from deepinfer_server.service import _Holds
from deepinfer_server.service import ServiceConfig
from test_guards import CONTEXT_LIMIT
from test_guards import MAP_PATHS
from test_guards import MODEL
from test_guards import TOKENIZER
from test_guards import error_of
from test_guards import mock_backend
from test_guards import text_body

DECISION_KEY = "decision-key-" + "d" * 32
ENGINE_KEY = "engine-key-" + "e" * 32
HOLD_ID = "hold_0123456789abcdef"


def held_service(**map_config) -> Service:
    map_settings = {"hold_decision_key": DECISION_KEY, "hold_seconds": 5.0, "api_key": ENGINE_KEY, **map_config}
    return Service(
        config=ServiceConfig(
            served_model_name=MODEL,
            list_model_aliases=[],
            context_limit=CONTEXT_LIMIT,
            heartbeat_seconds=15.0,
            deployment="test",
            map_info={},
            **map_settings,
        ),
        backend=mock_backend(),
        tokenizer=TOKENIZER,
    )


def held(client: TestClient, hold_id: str = HOLD_ID, protocol: str = "chat_completions", stream: bool = False):
    return client.post(
        MAP_PATHS[protocol],
        json=text_body(protocol, stream=stream),
        headers={"authorization": f"Bearer {ENGINE_KEY}", "x-hold-id": hold_id, "x-request-id": f"req-{hold_id}"},
    )


def decide(client: TestClient, decision, hold_id: str = HOLD_ID, key: str = DECISION_KEY):
    return client.post(f"/v1/holds/{hold_id}", json={"decision": decision}, headers={"authorization": f"Bearer {key}"})


@pytest.fixture
def generations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The request ids whose generation started."""
    list_started: list[str] = []
    original = Service._protocol_body

    def spy(self, prepared, *args, **kwargs):
        list_started.append(prepared.generation.request_id)
        return original(self, prepared, *args, **kwargs)

    monkeypatch.setattr(Service, "_protocol_body", spy)
    return list_started


def wait_until_held(service: Service, hold_id: str = HOLD_ID) -> None:
    deadline = time.monotonic() + 5
    while not service._holds.is_waiting(hold_id):
        assert time.monotonic() < deadline, "the request was never held"
        time.sleep(0.01)


def stages(response) -> list[str]:
    return [part.split(";")[0] for part in response.headers[Service.HEADER_TIMING].split(", ")]


@pytest.mark.parametrize("protocol", list(MAP_PATHS))
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "body"])
def test_a_held_request_starts_nothing_until_go(protocol: str, stream: bool, generations: list[str]) -> None:
    service = held_service()
    with TestClient(service.build_app()) as client:
        map_result = {}
        thread = threading.Thread(target=lambda: map_result.update(response=held(client, protocol=protocol, stream=stream)))
        thread.start()
        wait_until_held(service)
        time.sleep(0.1)
        assert generations == []
        answer = decide(client, "go")
        assert answer.status_code == 200, answer.text
        assert answer.json() == {"status": "applied"}
        thread.join(10)
        response = map_result["response"]
        assert response.status_code == 200, response.text
        assert generations == [f"req-{HOLD_ID}"]
        assert stages(response) == ["body", "prepare", "hold", "first"]


def test_a_decision_that_comes_first_lets_its_request_run_at_once(generations: list[str]) -> None:
    with TestClient(held_service().build_app()) as client:
        answer = decide(client, "go")
        assert answer.status_code == 200, answer.text
        assert answer.json() == {"status": "recorded"}
        started = time.monotonic()
        response = held(client)
        assert response.status_code == 200, response.text
        assert time.monotonic() - started < 2
        assert len(generations) == 1


@pytest.mark.parametrize("protocol", list(MAP_PATHS))
def test_cancel_ends_the_request_without_generating(protocol: str, generations: list[str]) -> None:
    with TestClient(held_service().build_app()) as client:
        decide(client, "cancel")
        response = held(client, protocol=protocol)
        assert response.status_code == 409, response.text
        assert error_of(protocol, response)["type"] == "invalid_request_error"
        assert generations == []
        assert stages(response) == ["body", "prepare", "hold"]


def test_no_decision_in_time_is_a_504(generations: list[str]) -> None:
    with TestClient(held_service(hold_seconds=0.2).build_app()) as client:
        response = held(client)
        assert response.status_code == 504, response.text
        assert generations == []


def test_a_recorded_decision_expires(generations: list[str]) -> None:
    with TestClient(held_service(hold_seconds=0.2).build_app()) as client:
        decide(client, "go")
        time.sleep(0.4)
        response = held(client)
        assert response.status_code == 504, response.text
        assert generations == []


def test_holding_is_off_without_a_decision_key(generations: list[str]) -> None:
    with TestClient(held_service(hold_decision_key=None).build_app()) as client:
        response = held(client)
        assert response.status_code == 400, response.text
        assert decide(client, "go").status_code == 404
        assert generations == []
        # a request without the header is served as always
        plain = client.post(
            MAP_PATHS["chat_completions"],
            json=text_body("chat_completions"),
            headers={"authorization": f"Bearer {ENGINE_KEY}"},
        )
        assert plain.status_code == 200, plain.text


def test_only_the_decision_key_decides() -> None:
    with TestClient(held_service().build_app()) as client:
        assert decide(client, "go", key=ENGINE_KEY).status_code == 401
        assert client.post(f"/v1/holds/{HOLD_ID}", json={"decision": "go"}).status_code == 401
        assert decide(client, "go").status_code == 200


@pytest.mark.parametrize("hold_id", ["short", "x" * 65, "has space in it 0123", "semi;colon_0123456789"])
def test_a_bad_hold_id_is_refused_before_the_body_is_read(hold_id: str, generations: list[str]) -> None:
    with TestClient(held_service().build_app()) as client:
        response = held(client, hold_id=hold_id)
        assert response.status_code == 400, response.text
        assert generations == []


def test_a_bad_decision_is_a_400() -> None:
    with TestClient(held_service().build_app()) as client:
        assert decide(client, "maybe").status_code == 400
        assert decide(client, None).status_code == 400
        assert decide(client, "go", hold_id="short").status_code == 400
        not_json = client.post(
            f"/v1/holds/{HOLD_ID}", content=b"go", headers={"authorization": f"Bearer {DECISION_KEY}"}
        )
        assert not_json.status_code == 400


def test_the_same_decision_again_is_accepted_and_the_other_is_a_409() -> None:
    with TestClient(held_service().build_app()) as client:
        assert decide(client, "cancel").status_code == 200
        assert decide(client, "cancel").json() == {"status": "recorded"}
        assert decide(client, "go").status_code == 409


def test_holds_past_the_bound_are_a_503(monkeypatch: pytest.MonkeyPatch, generations: list[str]) -> None:
    monkeypatch.setattr(Service, "MAX_HOLDS", 2)
    with TestClient(held_service().build_app()) as client:
        assert decide(client, "go", hold_id="first_0123456789ab").status_code == 200
        assert decide(client, "go", hold_id="second_0123456789a").status_code == 200
        assert decide(client, "go", hold_id="third_0123456789ab").status_code == 503
        response = held(client, hold_id="fourth_0123456789a")
        assert response.status_code == 503, response.text
        assert error_of("chat_completions", response)["type"] == "overloaded_error"
        # a recorded decision's own request still runs
        assert held(client, hold_id="first_0123456789ab").status_code == 200
        assert len(generations) == 1


def test_the_access_log_records_the_hold(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=Service.LOGGER_NAME)
    with TestClient(held_service().build_app()) as client:
        decide(client, "go")
        assert held(client).status_code == 200
    line = next(
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == Service.LOGGER_NAME and json.loads(record.getMessage()).get("request_id") == f"req-{HOLD_ID}"
    )
    assert line["hold_id"] == HOLD_ID
    assert line["hold_outcome"] == "go"
    assert 0 <= line["hold_seconds"] <= line["seconds"]


def test_a_second_request_on_a_waiting_hold_id_is_a_409(generations: list[str]) -> None:
    service = held_service()
    with TestClient(service.build_app()) as client:
        map_result = {}
        thread = threading.Thread(target=lambda: map_result.update(response=held(client)))
        thread.start()
        wait_until_held(service)
        second = held(client)
        assert second.status_code == 409, second.text
        assert generations == []
        assert decide(client, "go").json() == {"status": "applied"}
        thread.join(10)
        assert map_result["response"].status_code == 200
        assert generations == [f"req-{HOLD_ID}"]


def test_a_client_that_leaves_while_held_frees_its_hold() -> None:
    async def scenario() -> tuple[str, bool]:
        holds = _Holds(4)
        gone = asyncio.Event()
        waiting = asyncio.ensure_future(holds.wait(HOLD_ID, time.monotonic(), 5.0, gone.wait))
        await asyncio.sleep(0)
        assert holds.is_waiting(HOLD_ID)
        gone.set()
        outcome = await waiting
        return outcome, holds.is_waiting(HOLD_ID)

    outcome, still_waiting = asyncio.run(scenario())
    assert outcome == "gone"
    assert not still_waiting


def test_a_decision_after_its_request_left_is_only_recorded() -> None:
    async def scenario() -> str:
        holds = _Holds(4)
        outcome = await holds.wait(HOLD_ID, time.monotonic(), 0.05, asyncio.Event().wait)
        assert outcome == "expired"
        return holds.decide(HOLD_ID, "go", time.monotonic(), 0.05)

    assert asyncio.run(scenario()) == "recorded"
