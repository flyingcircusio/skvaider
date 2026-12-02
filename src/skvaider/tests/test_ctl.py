from types import SimpleNamespace
from typing import Any, Self

import httpx
import pytest

from skvaider import ctl
from skvaider.ctl import EXIT_FAILURE, EXIT_OK, main

BACKEND = "http://backend-1"


class FakeResponse:
    def __init__(self, status_code: int, payload: Any):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("GET", "http://proxy/admin/backends")
            raise httpx.HTTPStatusError(
                "error",
                request=request,
                response=httpx.Response(self.status_code),
            )

    def json(self) -> Any:
        return self._payload


class FakeClient:
    def __init__(self, args: Any, statuses: list[dict[str, Any]] | None = None):
        assert args.proxy
        assert args.token
        self.statuses = statuses or []
        self.requests: list[tuple[str, str, dict[str, Any]]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def request(self, method: str, path: str, **kwargs: Any) -> FakeResponse:
        self.requests.append((method, path, kwargs.get("json", {})))
        if path == "/admin/backends":
            return FakeResponse(200, self.statuses)
        backend = kwargs.get("json", {}).get("backend")
        if backend != BACKEND:
            return FakeResponse(404, {"detail": "unknown backend"})
        return FakeResponse(200, self.statuses[0])

    def count(self, path: str) -> int:
        return sum(1 for _, p, _ in self.requests if p == path)


STATUS = {
    "backend": BACKEND,
    "up": "up",
    "in": "in",
    "maintenance": "none",
    "maintenance_operator": False,
    "maintenance_since": None,
    "placement_eligible": True,
    "loaded_models": ["m1"],
}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    instance = FakeClient(
        SimpleNamespace(proxy="http://proxy", token="t"), [STATUS]
    )

    def client_for(args: Any) -> FakeClient:
        return instance

    monkeypatch.setattr(ctl, "client", client_for)
    return instance


def run(fake: FakeClient, *args: str) -> int:
    return main(["--proxy", "http://proxy", "--token", "t", *args])


def test_status(fake: FakeClient, capsys: pytest.CaptureFixture[str]):
    assert run(fake, "status") == EXIT_OK
    out = capsys.readouterr().out
    assert "BACKEND" in out
    assert BACKEND in out
    assert "m1" in out


@pytest.mark.parametrize("action", ["in", "out", "up", "down"])
def test_flag_commands(fake: FakeClient, action: str):
    assert run(fake, action, BACKEND) == EXIT_OK
    assert fake.requests[-1] == (
        "POST",
        f"/admin/backends/{action}",
        {"backend": BACKEND},
    )


def test_maintenance_enter_and_exit(fake: FakeClient):
    assert (
        run(
            fake,
            "maintenance",
            "enter",
            BACKEND,
            "--wait",
            "0",
            "--reason",
            "reboot",
        )
        == EXIT_OK
    )
    assert fake.requests[-1] == (
        "POST",
        "/admin/backends/maintenance-enter",
        {"backend": BACKEND, "reason": "reboot"},
    )

    assert run(fake, "maintenance", "exit", BACKEND) == EXIT_OK
    assert fake.requests[-1] == (
        "POST",
        "/admin/backends/maintenance-exit",
        {"backend": BACKEND},
    )


def test_unknown_backend_fails(fake: FakeClient):
    assert run(fake, "in", "http://nope") == EXIT_FAILURE


def test_proxy_is_required(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SKVAIDER_PROXY_URL", raising=False)
    assert main(["status"]) == EXIT_FAILURE


def test_token_is_required(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SKVAIDER_ADMIN_TOKEN", raising=False)
    assert (
        main(["--proxy", "http://proxy", "--token", "", "status"])
        == EXIT_FAILURE
    )
