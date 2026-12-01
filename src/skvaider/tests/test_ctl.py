import http.server
import json
import threading
from collections.abc import Generator
from typing import Any

import pytest

from skvaider.ctl import EXIT_FAILURE, EXIT_OK, main

BACKEND = "http://backend-1"


class State:
    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, Any]]] = []
        self.status = {
            "backend": BACKEND,
            "up": "up",
            "in": "in",
            "maintenance": "none",
            "maintenance_operator": False,
            "maintenance_since": None,
            "placement_eligible": True,
            "loaded_models": ["m1"],
        }


class Server:
    def __init__(self) -> None:
        self.state = State()
        handler = type("Handler", (_Handler,), {"mock": self})
        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        self.httpd.shutdown()
        self.thread.join()


class _Handler(http.server.BaseHTTPRequestHandler):
    mock: Server

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, code: int, body: Any) -> None:
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        self.mock.state.requests.append(("GET", self.path, {}))
        if self.path != "/admin/backends":
            self._send(404, {"detail": "not found"})
            return
        self._send(200, [self.mock.state.status])

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        self.mock.state.requests.append(("POST", self.path, body))
        if body.get("backend") != BACKEND:
            self._send(404, {"detail": "unknown backend"})
            return
        action = self.path.rsplit("/", 1)[-1]
        if action == "maintenance-enter":
            self.mock.state.status.update(
                {"in": "out", "maintenance": "requested"}
            )
        elif action == "maintenance-exit":
            self.mock.state.status.update({"in": "in", "maintenance": "none"})
        elif action in ("in", "out"):
            self.mock.state.status["in"] = action
        elif action in ("up", "down"):
            self.mock.state.status["up"] = action
        else:
            self._send(404, {"detail": "not found"})
            return
        self._send(200, self.mock.state.status)


@pytest.fixture
def server() -> Generator[Server, None, None]:
    mock = Server()
    try:
        yield mock
    finally:
        mock.stop()


def test_status(server: Server, capsys: pytest.CaptureFixture[str]):
    assert (
        main(["--proxy", server.base_url, "--token", "t", "status"]) == EXIT_OK
    )
    out = capsys.readouterr().out
    assert "BACKEND" in out
    assert BACKEND in out
    assert "m1" in out


def test_out_sends_operator_command(server: Server):
    assert (
        main(["--proxy", server.base_url, "--token", "t", "out", BACKEND])
        == EXIT_OK
    )
    method, path, body = server.state.requests[-1]
    assert (method, path) == ("POST", "/admin/backends/out")
    assert body == {"backend": BACKEND}


def test_maintenance_enter_and_exit(server: Server):
    assert (
        main(
            [
                "--proxy",
                server.base_url,
                "--token",
                "t",
                "maintenance",
                "enter",
                BACKEND,
                "--wait",
                "0",
                "--reason",
                "reboot",
            ]
        )
        == EXIT_OK
    )
    _, path, body = server.state.requests[-1]
    assert path == "/admin/backends/maintenance-enter"
    assert body == {"backend": BACKEND, "reason": "reboot"}

    assert (
        main(
            [
                "--proxy",
                server.base_url,
                "--token",
                "t",
                "maintenance",
                "exit",
                BACKEND,
            ]
        )
        == EXIT_OK
    )
    _, path, _ = server.state.requests[-1]
    assert path == "/admin/backends/maintenance-exit"


def test_unknown_backend_fails(server: Server):
    assert (
        main(["--proxy", server.base_url, "--token", "t", "in", "http://nope"])
        == EXIT_FAILURE
    )


def test_proxy_is_required(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SKVAIDER_PROXY_URL", raising=False)
    assert main(["status"]) == EXIT_FAILURE


def test_token_is_required(server: Server, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SKVAIDER_ADMIN_TOKEN", raising=False)
    assert (
        main(["--proxy", server.base_url, "--token", "", "status"])
        == EXIT_FAILURE
    )
