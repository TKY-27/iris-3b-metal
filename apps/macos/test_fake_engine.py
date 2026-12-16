"""The stand-in engine answers like a 1.0 engine by default and like an older one with
`--no-unload`. Run from the repository root: `python -m pytest apps/macos/test_fake_engine.py`."""

import http.client
import json
import threading

import pytest
from fake_engine import make_server


@pytest.fixture
def engine(request):
    server = make_server(["--port", "0", *request.param])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def call(server, method, path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    answer = response.status, json.loads(response.read())
    connection.close()
    return answer


@pytest.mark.parametrize("engine", [[]], indirect=True)
def test_default_offers_unload(engine):
    status, health = call(engine, "GET", "/v1/health")
    assert status == 200
    assert health["supports_unload"] is True
    assert "idle_unload_seconds" in health
    assert call(engine, "POST", "/v1/unload", b"{}") == (200, {"resident": None, "loaded_model": None})


@pytest.mark.parametrize("engine", [["--no-unload"]], indirect=True)
def test_no_unload_answers_like_an_engine_before_1_0(engine):
    status, health = call(engine, "GET", "/v1/health")
    assert status == 200
    assert "supports_unload" not in health
    assert "idle_unload_seconds" not in health
    assert health["api_version"] == 1  # the rest of the answer is untouched
    assert call(engine, "POST", "/v1/unload", b"{}") == (404, {"error": "unknown endpoint"})
