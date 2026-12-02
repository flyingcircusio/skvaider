"""Admin endpoints — accessible only via admin tokens.

Includes the Ceph-like placement controls: ``in``/``out`` for persistent
placement intent, ``up``/``down`` for reachability, and maintenance enter/exit
which takes a backend out of placement and puts it back when it is done.
"""

from typing import Literal

import structlog
import svcs
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from skvaider.manifest import MaintenancePhase
from skvaider.proxy.backends import Backend
from skvaider.proxy.map import In, Up
from skvaider.proxy.models import CheckResult
from skvaider.proxy.pool import Pool

log = structlog.get_logger()

router = APIRouter()

FlagAction = Literal[
    "in", "out", "up", "down", "maintenance-enter", "maintenance-exit"
]


class HealthResponse(BaseModel):
    status: Literal["ok", "warning", "critical"]
    checks: dict[str, CheckResult]


class BackendRef(BaseModel):
    backend: str
    reason: str | None = None


class BackendStatus(BaseModel):
    backend: str
    up: Up
    in_: In = Field(serialization_alias="in")
    maintenance: MaintenancePhase
    maintenance_operator: bool
    maintenance_since: str | None = None
    placement_eligible: bool
    loaded_models: list[str]


@router.get("/health")
async def health(
    services: svcs.fastapi.DepContainer,
) -> HealthResponse:
    pool = services.get(Pool)
    checks: dict[str, CheckResult] = {}

    for backend in pool.backends:
        for model in backend.models.values():
            for check_name, result in model.checks.items():
                checks[f"{check_name}[{model.id}@{backend.url}]"] = result

    # Pool-level: each configured model must have at least one loaded instance.
    for model_id in pool.model_configs:
        loaded = any(
            model.is_loaded
            for backend in pool.backends
            for model in backend.models.values()
            if model.id == model_id
        )
        checks[f"loaded[{model_id}]"] = CheckResult(
            status="ok" if loaded else "critical",
            message="ok" if loaded else "no loaded instance",
        )

    if any(c.status == "critical" for c in checks.values()):
        overall = "critical"
    elif any(c.status == "warning" for c in checks.values()):
        overall = "warning"
    else:
        overall = "ok"

    return HealthResponse(status=overall, checks=checks)


def _status(backend: Backend) -> BackendStatus:
    since = (
        backend.map.maintenance.last_change.isoformat()
        if backend.map.in_maintenance
        else None
    )
    return BackendStatus(
        backend=backend.url,
        up=backend.map.up.state,
        in_=backend.map.in_.state,
        maintenance=backend.map.maintenance.state,
        maintenance_operator=backend.map.maintenance_operator,
        maintenance_since=since,
        placement_eligible=backend.map.placement_eligible,
        loaded_models=sorted(
            model.id for model in backend.models.values() if model.is_loaded
        ),
    )


def _find(pool: Pool, url: str) -> Backend:
    for backend in pool.backends:
        if backend.url == url:
            return backend
    raise HTTPException(status_code=404, detail=f"unknown backend {url!r}")


@router.get("/backends")
async def list_backends(
    services: svcs.fastapi.DepContainer,
) -> list[BackendStatus]:
    """Report the placement flags and loaded models of every backend."""
    return [_status(backend) for backend in services.get(Pool).backends]


@router.post("/backends/{action}")
async def set_backend_flag(
    action: FlagAction,
    body: BackendRef,
    services: svcs.fastapi.DepContainer,
) -> BackendStatus:
    """Change one placement flag, like ``ceph osd in|out|down``."""
    backend = _find(services.get(Pool), body.backend)
    match action:
        case "in":
            backend.map.set_in("in")
        case "out":
            backend.map.set_in("out")
        case "up":
            backend.map.up.mark("up")
        case "down":
            backend.map.up.mark("down")
        case "maintenance-enter":
            backend.map.enter_maintenance("requested", operator=True)
        case "maintenance-exit":
            backend.map.exit_maintenance(operator=True)
    log.info(
        "backend flag changed by operator",
        backend=backend.url,
        action=action,
        reason=body.reason,
    )
    return _status(backend)
