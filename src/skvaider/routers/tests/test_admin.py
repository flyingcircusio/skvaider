from collections.abc import AsyncGenerator, Generator
from contextlib import contextmanager

import svcs
import svcs.fastapi
from fastapi import FastAPI, Security
from fastapi.testclient import TestClient

from skvaider.auth import AdminTokens, verify_admin_token
from skvaider.proxy.backends import DummyBackend
from skvaider.proxy.pool import Pool
from skvaider.routers.admin import router


@contextmanager
def admin_client(
    pool: Pool, token: str = "asdf"
) -> Generator[TestClient, None, None]:
    @svcs.fastapi.lifespan
    async def lifespan(
        app: FastAPI, registry: svcs.Registry
    ) -> AsyncGenerator[None, None]:
        registry.register_value(Pool, pool)  # pyright: ignore[reportUnknownMemberType]
        registry.register_value(  # pyright: ignore[reportUnknownMemberType]
            AdminTokens, AdminTokens([token])
        )
        yield

    app = FastAPI(lifespan=lifespan)
    app.include_router(
        router, prefix="/admin", dependencies=[Security(verify_admin_token)]
    )
    with TestClient(
        app, headers={"Authorization": f"Bearer {token}"}
    ) as client:
        yield client


def make_pool() -> Pool:
    return Pool([], [DummyBackend("http://backend-1")])


async def test_list_backends():
    pool = make_pool()
    try:
        with admin_client(pool) as client:
            response = client.get("/admin/backends")
            assert response.status_code == 200
            assert response.json() == [
                {
                    "backend": "http://backend-1",
                    "up": "down",
                    "in": "in",
                    "maintenance": "none",
                    "maintenance_operator": False,
                    "maintenance_since": None,
                    "placement_eligible": True,
                    "loaded_models": [],
                }
            ]
    finally:
        pool.close()


async def test_in_out_up_down():
    pool = make_pool()
    try:
        with admin_client(pool) as client:
            response = client.post(
                "/admin/backends/in", json={"backend": "http://backend-1"}
            )
            assert response.status_code == 200
            assert response.json()["in"] == "in"
            assert response.json()["placement_eligible"]

            response = client.post(
                "/admin/backends/up", json={"backend": "http://backend-1"}
            )
            assert response.json()["up"] == "up"
            assert response.json()["placement_eligible"]

            response = client.post(
                "/admin/backends/out", json={"backend": "http://backend-1"}
            )
            assert response.json()["in"] == "out"
            assert not response.json()["placement_eligible"]

            response = client.post(
                "/admin/backends/down", json={"backend": "http://backend-1"}
            )
            assert response.json()["up"] == "down"
    finally:
        pool.close()


async def test_operator_maintenance_uses_in_and_ignores_inference():
    pool = make_pool()
    backend = pool.backends[0]
    try:
        with admin_client(pool) as client:
            client.post(
                "/admin/backends/up", json={"backend": "http://backend-1"}
            )
            response = client.post(
                "/admin/backends/maintenance-enter",
                json={"backend": "http://backend-1", "reason": "reboot"},
            )
            assert response.status_code == 200
            assert response.json()["in"] == "in"
            assert not response.json()["placement_eligible"]
            assert response.json()["maintenance"] == "requested"
            assert response.json()["maintenance_operator"]

            # The local inference server knows nothing about an operator
            # maintenance and must not end it.
            backend.map.observe_maintenance("none")
            assert backend.map.in_maintenance

            response = client.post(
                "/admin/backends/maintenance-exit",
                json={"backend": "http://backend-1"},
            )
            assert response.json()["in"] == "in"
            assert response.json()["maintenance"] == "none"
            assert not response.json()["maintenance_operator"]
    finally:
        pool.close()


async def test_unknown_backend_is_rejected():
    pool = make_pool()
    try:
        with admin_client(pool) as client:
            response = client.post(
                "/admin/backends/in", json={"backend": "http://nope"}
            )
            assert response.status_code == 404
    finally:
        pool.close()


async def test_invalid_action_is_rejected():
    pool = make_pool()
    try:
        with admin_client(pool) as client:
            response = client.post(
                "/admin/backends/explode",
                json={"backend": "http://backend-1"},
            )
            assert response.status_code == 422
    finally:
        pool.close()


async def test_admin_token_is_required():
    pool = make_pool()
    try:
        with admin_client(pool, token="asdf") as client:
            response = client.get(
                "/admin/backends",
                headers={"Authorization": "Bearer wrong"},
            )
            assert response.status_code == 401
    finally:
        pool.close()
