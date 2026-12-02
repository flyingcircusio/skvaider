import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)

import httpx
import httpx_sse
import structlog
from fastapi import HTTPException
from pydantic import BaseModel

from skvaider.utils import ModelAPI, RequestMethod, RequestModel, ResponseModel

from ..typing import ConfigDict, ConfigValue, JSONObject

if TYPE_CHECKING:
    # Avoid circular imports
    from .models import AIModel
    from .pool import Pool

from skvaider.manifest import (
    MaintenancePhase,
    MaintenanceStatusRequest,
    ManifestRequest,
    Serial,
)

from .map import BackendMap, Up


class ModelConfig:
    """Configuration for model-specific options"""

    # map model names (including or excluding tags) to dicts containing model-specific settings
    config: ConfigDict

    def __init__(self, config: ConfigDict):
        self.config = config

    def get(self, model_id: str) -> ConfigValue:
        """Get custom options for a specific model"""
        for candidate in [model_id, model_id.split(":")[0], "__default__"]:
            if candidate in self.config:
                return self.config[candidate]
        return {}


class Backend(ABC):
    """Connection to a single backend."""

    url: str
    pool: "Pool"

    current_serial = Serial.floor()

    health_interval: int = 1
    down_reason: str = ""
    models: dict[str, "AIModel"]

    memory: dict[str, dict[str, int]]

    # Up/down, in/out and maintenance live in BackendMap. The probe owns
    # up/down; in/out changes only through explicit commands and maintenance.
    map: BackendMap

    def __init__(self, url: str):
        self.url = url
        self.models = {}
        self.memory = {}
        self.log = structlog.stdlib.get_logger().bind(backend=self.url)
        self.request_health_update = asyncio.Event()

        self.map = BackendMap()
        self.map.subscribe(self._map_changed)
        self.map.maintenance.subscribe(self._log_maintenance)

    def _map_changed(self) -> None:
        self.pool.tasks.create(self.pool.map_changed)

    def _log_maintenance(self, phase: MaintenancePhase) -> None:
        if phase == "none":
            self.log.info("backend left maintenance mode")
        else:
            self.log.warning("backend entered maintenance mode", phase=phase)

    @abstractmethod
    async def post(
        self, path: str, data: dict[str, Any], request_id: str = ""
    ) -> Any: ...

    @abstractmethod
    def post_stream(
        self, path: str, data: JSONObject, request_id: str = ""
    ) -> AsyncGenerator[str, None]: ...

    @abstractmethod
    async def update_manifest(self) -> None: ...

    @abstractmethod
    async def monitor_health_and_update_models(self): ...


class DummyBackend(Backend):
    """In-memory backend for tests.

    Simulates model loading with memory accounting and optional
    request failures via ``fail_count``.
    """

    def __init__(self, url: str, fail_count: int = 0):
        super().__init__(url)
        self.fail_count = fail_count
        self.call_count = 0
        self.last_request_id: str = ""

    async def post(
        self, path: str, data: dict[str, Any], request_id: str = ""
    ) -> Any:
        self.call_count += 1
        self.last_request_id = request_id
        if self.call_count <= self.fail_count:
            raise HTTPException(status_code=540, detail="Backend unavailable")
        return {"id": "cmpl-1", "choices": []}

    async def post_stream(
        self, path: str, data: dict[str, Any], request_id: str = ""
    ) -> AsyncGenerator[str, None]:
        self.call_count += 1
        self.last_request_id = request_id
        if self.call_count <= self.fail_count:
            raise HTTPException(status_code=540, detail="Backend unavailable")
        yield f"data: chunk from {self.url}\n\n"

    async def update_manifest(self) -> None:
        if not self.map.is_up:
            return
        self.current_serial = self.pool.map_serial
        model_ids = self.pool.last_map[self.url]
        for model_id, model in self.models.items():
            if model.is_loaded and model_id not in model_ids:
                for kind, usage in model.configured_memory.items():
                    if kind in self.memory:
                        self.memory[kind]["free"] += usage
                model.is_loaded = False
        for model_id in model_ids:
            if model_id not in self.models:
                continue
            model = self.models[model_id]
            if model.is_loaded:
                continue
            configured = model.configured_memory
            if not set(configured.keys()).issubset(self.memory.keys()):
                continue
            if any(self.memory[k]["free"] < v for k, v in configured.items()):
                continue
            for kind, usage in configured.items():
                self.memory[kind]["free"] -= usage
            model.is_loaded = True

    async def monitor_health_and_update_models(self) -> None:
        # No-op: looping here leaks an asyncio task that outlives the test.
        pass


class SkvaiderBackend(Backend):
    def __init__(self, url: str):
        super().__init__(url)
        self.backend_api = ModelAPI(url)

    async def post(
        self, path: str, data: dict[str, Any], request_id: str = ""
    ) -> Any:
        model_id = data.get("model")
        if not model_id:
            raise HTTPException(status_code=400, detail="Model not specified")

        url = f"{self.url}/models/{model_id}/proxy{path}"
        headers = {"X-Skvaider-Request-ID": request_id} if request_id else {}

        async with httpx.AsyncClient(follow_redirects=True) as client:
            try:
                r = await client.post(
                    url, json=data, headers=headers, timeout=120
                )
            except httpx.TimeoutException as e:
                raise HTTPException(
                    status_code=504, detail="Backend timeout"
                ) from e
            except httpx.ConnectError as e:
                raise HTTPException(
                    status_code=540, detail="Backend unavailable"
                ) from e
            if r.status_code == 540:
                raise HTTPException(
                    status_code=540, detail="Backend unavailable"
                )
            return r.json()

    async def post_stream(
        self, path: str, data: JSONObject, request_id: str = ""
    ) -> AsyncGenerator[str, None]:
        model_id = data.get("model")

        stream_options = data.get("stream_options", {})
        assert isinstance(stream_options, dict)
        stream_options["include_usage"] = True
        data["stream_options"] = stream_options

        if not model_id:
            raise HTTPException(status_code=400, detail="Model not specified")

        url = f"{self.url}/models/{model_id}/proxy{path}"
        headers = {"X-Skvaider-Request-ID": request_id} if request_id else {}

        try:
            async with (
                httpx.AsyncClient(follow_redirects=True) as client,
                client.stream(
                    "POST", url, json=data, headers=headers, timeout=120
                ) as response,
            ):
                if response.status_code == 540:
                    raise HTTPException(
                        status_code=540, detail="Backend unavailable"
                    )
                if response.status_code >= 400:
                    body = await response.aread()
                    raise HTTPException(
                        status_code=response.status_code,
                        detail=body.decode(errors="replace"),
                    )
                async for event in httpx_sse.EventSource(response).aiter_sse():
                    yield f"data: {event.data}\n\n"
        except httpx.TimeoutException as e:
            raise HTTPException(
                status_code=504, detail="Backend timeout"
            ) from e
        except httpx.ConnectError as e:
            raise HTTPException(
                status_code=540, detail="Backend unavailable"
            ) from e

    async def update_manifest(self) -> None:
        # This first part needs to be run atomically, so no async context
        # switches to ensure we have a consistent map and serial.
        if self.current_serial == self.pool.map_serial:
            # The backend is up to date.
            return
        if not self.map.is_up:
            return
        if self.url not in self.pool.last_map:
            # There is no data for this backend, yet. Leave it be
            # to avoid superfluously unloading models that we might
            # need in a second.
            return
        serial = self.pool.map_serial
        if self.map.in_maintenance and self.map.is_in:
            # Placement already stopped using us; keep the models running
            # until every one of them runs on another backend.
            pending = self.pool.not_yet_replaceable(self, set())
            if pending:
                self.log.info(
                    "deferring maintenance until replacements run",
                    models=sorted(pending),
                )
                return
            self.map.mark_out_for_maintenance()
            model_ids = {
                model.id for model in self.models.values() if model.is_loaded
            }
        else:
            model_ids = self.pool.last_map[self.url]
            pending = self.pool.not_yet_replaceable(self, model_ids)
            if pending:
                # Keep serving the last instance of a model until a
                # replacement runs somewhere else.
                self.log.info(
                    "deferring manifest until replacements run",
                    models=sorted(pending),
                )
                return
        self.log.info(
            "backend has stale manifest, reconciling",
            backend_serial=str(self.current_serial),
            pool_serial=str(self.pool.map_serial),
            in_placement=self.map.is_in,
        )
        await self.backend_api(
            ManifestRequest(
                models=model_ids,
                serial=serial,
                in_placement=self.map.is_in,
            )
        )

    async def poll_maintenance(self) -> None:
        """Poll maintenance state even while busy; health checks are skipped during in-flight requests."""
        status = await self.backend_api(MaintenanceStatusRequest())
        self.map.observe_maintenance(status.phase)

    async def monitor_health_and_update_models(self) -> None:
        self.log.debug("starting monitor")
        while True:
            try:
                await self._monitor_health_and_update_models()
            except Exception:
                self.log.exception(
                    "An error occured monitoring health and updating models - restarting monitor"
                )
            else:
                self.request_health_update.clear()
            try:
                # Will retry immediately if request_health_update did not clear.
                await asyncio.wait_for(
                    self.request_health_update.wait(),
                    timeout=self.health_interval,
                )
            except TimeoutError:
                pass

    async def _monitor_health_and_update_models(self):
        up: Up = "up"
        in_progress = sum([x.in_progress for x in self.models.values()])
        try:
            if in_progress:
                # Skip the expensive health check while busy: it may mark
                # backends as DOWN and unload healthy models. Maintenance
                # state is cheap to poll, and a busy server must drain too.
                try:
                    await self.poll_maintenance()
                except Exception:
                    self.log.debug("could not poll maintenance state")
            else:
                await self._update_health()
        except httpx.ConnectError as e:
            up = "down"
            self.down_reason = str(e)
        except Exception as e:
            up = "down"
            self.down_reason = repr(e)
        else:
            self.down_reason = ""

        if up == "down" and self.map.is_up:
            # Force a manifest resend when the backend comes back.
            self.current_serial = Serial.floor()
        if self.map.up.mark(up):
            if up == "up":
                self.log.info("backend became UP")
            else:
                self.log.warning("backend became DOWN", reason=self.down_reason)
        # Catch the grace expiry; a no-op when nothing changed.
        self.map.tick()

    async def _update_health(self) -> None:
        health = await self.backend_api(BackendHealthRequest())

        assert health.status == "ok"
        self.memory = health.usage
        await self.pool.save_state()
        self.current_serial = health.current_serial
        self.map.observe_maintenance(health.maintenance)

        from .models import AIModel

        current_models = self.models
        updated_models = {}
        for model in health.models:
            model_id = model.id
            if model_id not in self.pool.model_configs:
                # Ignore models that haven't been configured on the proxy.
                continue
            if model_id not in current_models:
                model_obj = AIModel(
                    id=model_id,
                    created=0,
                    owned_by="skvaider",
                    backend=self,
                )
            else:
                model_obj = current_models[model_id]

            updated_models[model_obj.id] = model_obj

            model_obj.is_loaded = "active" in model.status
            model_obj.limit = model.max_requests
            model_obj.memory_usage = model.memory_usage or {}

            from .models import CheckResult

            checks: dict[str, CheckResult] = {}

            exceeding = model_obj.check_memory_usage()
            if exceeding:
                over = ", ".join(
                    f"{r}: {actual} > {configured}"
                    for r, (actual, configured) in exceeding.items()
                )
                checks["memory"] = CheckResult(
                    status="warning",
                    message=f"exceeds configured memory: {over}",
                )
            else:
                checks["memory"] = CheckResult(status="ok", message="ok")

            if model_obj.is_loaded:
                for name, message in model.health_checks.items():
                    checks[name] = CheckResult(
                        status="ok" if not message else "critical",
                        message=message or "ok",
                    )
            model_obj.checks = checks
        self.models = updated_models
        # TODO Questionable on high frequency -- maybe only run when memory usage
        # changes beyond a threshold?
        self.pool.tasks.create(self.pool.rebalance)


class BackendModelInfo(BaseModel):
    id: str
    status: set[str]
    max_requests: int
    memory_usage: dict[str, int]
    health_checks: dict[str, str]  # name -> message, "" is OK


class BackendHealthResponse(ResponseModel):
    status: Literal["ok"]

    current_serial: Serial
    usage: dict[str, dict[str, int]]

    # Let the proxy react to maintenance without an out-of-band channel;
    # "none" keeps older inference servers compatible.
    maintenance: MaintenancePhase = "none"

    models: list[BackendModelInfo]


class BackendHealthRequest(RequestModel[BackendHealthResponse]):
    """Wire format for the manifest PATCH request sent from proxy to inference server."""

    request_method: RequestMethod = "get"
    request_path: str = "/manager/health"
    response_model: type[BackendHealthResponse] = BackendHealthResponse
