import asyncio
import contextlib
import datetime
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aiofiles
import structlog
from pydantic import BaseModel, ValidationError

from skvaider import utils
from skvaider.config import ModelInstanceConfig
from skvaider.manifest import Serial
from skvaider.utils import TaskManager

from . import placement
from .map import MapRecord
from .models import AIModel

if TYPE_CHECKING:
    from .backends import Backend

log = structlog.stdlib.get_logger()


class ModelStateRecord(BaseModel):
    id: str
    memory_usage: dict[str, int]


class BackendStateRecord(BaseModel):
    url: str
    memory: dict[str, dict[str, int]]
    map: MapRecord
    models: dict[str, ModelStateRecord]


class ClusterState(BaseModel):
    backends: dict[str, BackendStateRecord]


class ModelSemaphore:
    """Controls concurrent access to a model across all backends.

    Acts like a semaphore where the total capacity is the sum of
    each backend's per-model limit. Acquiring a slot selects the
    least-busy backend with available capacity.

    """

    model_id: str
    pool: "Pool"
    _condition: asyncio.Condition

    def __init__(self, model_id: str, pool: "Pool"):
        self.model_id = model_id
        self.pool = pool
        self.lock = asyncio.Lock()
        self.released = asyncio.Event()

    def _candidates(
        self, excluded_backends: Iterable[str] = ()
    ) -> list[AIModel]:
        return [
            b.models[self.model_id]
            for b in self.pool.backends
            if self.model_id in b.models
            and b.map.is_in
            and b.map.is_up
            and b.models[self.model_id].is_loaded
            and b.url not in excluded_backends
        ]

    async def acquire(
        self, excluded_backends: Iterable[str] = ()
    ) -> AIModel | None:
        deadline = utils.now() + datetime.timedelta(seconds=120)
        async with self.lock:
            # Ok, we got the lock - we're the next allowed to acquire a free slot.
            # This may take a while and we might not find one right now, but we're
            # still next, so that's why we keep the lock maybe longer.
            while candidates := self._candidates(excluded_backends):
                available = [m for m in candidates if m.in_progress < m.limit]
                if not available:
                    timeout = (deadline - utils.now()).total_seconds()
                    if timeout < 0:
                        return
                    try:
                        log.debug("waiting for limit to sink")
                        await asyncio.wait_for(
                            self.released.wait(), timeout=timeout
                        )
                        self.released.clear()
                        log.debug("request released, checking backends again")
                    except TimeoutError:
                        log.debug("timed out waiting for limit")
                        return
                    continue

                    # without this, min() gets the empty list
                    continue  # must re-evaluate available; see test_semaphore_waiter_woken_on_release

                best = min(available, key=lambda m: m.in_progress)
                best.in_progress += 1
                best.idle.clear()
                return best

    async def release(self, model: AIModel) -> None:
        """Release a used slot in a model."""
        model.in_progress -= 1
        if model.in_progress == 0:
            model.idle.set()
        self.released.set()

    @contextlib.asynccontextmanager
    async def use(self, excluded_backends: Iterable[str] = ()):
        model = await self.acquire(excluded_backends)
        try:
            yield model.backend if model else None
        finally:
            if model:
                await self.release(model)


type ModelMap = dict[str, set[str]]


class Pool:
    backends: list["Backend"]
    tasks: TaskManager
    semaphores: dict[str, ModelSemaphore]
    model_configs: dict[str, ModelInstanceConfig]

    # Protect against multiple operations performing larger scale
    # model management tasks like loading/unloading over multiple backends.
    # E.g. if multiple models want to be loaded then they should not start
    # loading/unloading models mixed throughout as this will cause confusion
    model_management_lock: asyncio.Lock

    last_map: ModelMap
    map_serial: Serial
    state_file: Path | None

    def __init__(
        self,
        model_configs: Iterable[ModelInstanceConfig] = (),
        backends: Iterable["Backend"] = (),
        data_dir: Path | None = None,
    ):
        self.tasks = TaskManager()
        self.semaphores = {}
        self.last_map = {}
        self.map_serial = Serial()
        self.state_file = data_dir / "cluster-state.json" if data_dir else None

        # Model configurations from config file
        self.model_configs = {m.id: m for m in model_configs}

        self.model_management_lock = asyncio.Lock()
        self.save_state_lock = asyncio.Lock()

        for model_id in self.model_configs:
            self.semaphores[model_id] = ModelSemaphore(model_id, self)

        self.backends = []
        for backend in backends:
            self.backends.append(backend)
            backend.pool = self

        self._load_state()

        for backend in self.backends:
            self.tasks.create(backend.monitor_health_and_update_models)

    def _load_state(self) -> None:
        if not self.state_file or not self.state_file.exists():
            return
        try:
            state = ClusterState.model_validate_json(
                self.state_file.read_text()
            )
        except ValidationError:
            log.exception(
                "Failed loading cluster state, starting with fresh cluster state."
            )
            self.state_file.rename(self.state_file.with_suffix(".bak"))
            return
        for backend in self.backends:
            record = state.backends.get(backend.url)
            if not record:
                continue
            backend.memory = record.memory
            backend.map.restore(record.map)
            for model_id, model_record in record.models.items():
                if model_id not in self.model_configs:
                    continue
                if model_id not in backend.models:
                    backend.models[model_id] = AIModel(
                        id=model_id,
                        created=0,
                        owned_by="skvaider",
                        backend=backend,
                    )
                model_obj = backend.models[model_id]
                model_obj.memory_usage = model_record.memory_usage

    async def save_state(self) -> None:
        if not self.state_file:
            return

        # Serialize concurrent saves: multiple backend health monitors call
        # this, and a shared temp file would race on the rename otherwise.
        async with self.save_state_lock:
            records = {
                backend.url: BackendStateRecord(
                    url=backend.url,
                    memory=backend.memory,
                    map=backend.map.to_record(),
                    models={
                        model_id: ModelStateRecord(
                            id=model_id,
                            memory_usage=model.memory_usage,
                        )
                        for model_id, model in backend.models.items()
                    },
                )
                for backend in self.backends
            }
            state = ClusterState(backends=records)
            data = state.model_dump_json(indent=2)

            tmp = self.state_file.with_suffix(".tmp")
            async with aiofiles.open(tmp, mode="w") as f:
                await f.write(data)
                await f.flush()
            tmp.rename(self.state_file)

    def _specs(self) -> list[placement.ModelSpec]:
        return [
            placement.ModelSpec(id=m.id, size=m.memory, instances=m.instances)
            for m in self.model_configs.values()
        ]

    def _slots(self) -> list[placement.BackendSlot]:
        return [
            placement.BackendSlot(
                id=b.url,
                capacity={r: p["total"] for r, p in b.memory.items()},
                map_in="in" if b.map.placement_eligible else "out",
            )
            for b in self.backends
        ]

    def placement_map(self) -> ModelMap:
        return placement.placement_map(
            self._slots(), self._specs(), self.last_map
        )

    def _running_elsewhere(self, backend: "Backend", model_id: str) -> bool:
        return any(
            other is not backend
            and other.map.is_up
            and (model := other.models.get(model_id)) is not None
            and model.is_loaded
            for other in self.backends
        )

    def not_yet_replaceable(
        self, backend: "Backend", keep: set[str]
    ) -> set[str]:
        """Loaded models to keep on a backend that is leaving the map.

        A model that still runs on another reachable backend may be unloaded
        here. The last running instance of a still-configured model keeps
        serving until a replacement runs elsewhere: maintenance may reduce
        redundancy below the configured instance count, but not to zero.
        """
        if backend.map.placement_eligible:
            return set()
        return {
            model_id
            for model_id, model in backend.models.items()
            if model_id not in keep
            and model.is_loaded
            and model_id in self.model_configs
            and self.model_configs[model_id].instances > 0
            and not self._running_elsewhere(backend, model_id)
        }

    async def map_changed(self) -> None:
        """Persist the map state and recompute placements after a change."""
        await self.save_state()
        await self.rebalance()

    async def rebalance(self) -> None:
        """Rebalance model instances across backends to match desired state."""
        if self.model_management_lock.locked():
            return
        async with self.model_management_lock:
            map = self.placement_map()
            map_changed = map != self.last_map
            if map_changed:
                self.last_map = map
                self.map_serial.update()
                lines = [f"  serial: {self.map_serial}"] + [
                    f"  {url}: {sorted(models)}"
                    for url, models in sorted(map.items())
                ]
                log.info("New model distribution map\n" + "\n".join(lines))

            # Rebalances also happen when backends lifecycle changes but without
            # affecting the map. This is the chance to see that backends have an
            # outdated manifest.
            for backend in self.backends:
                await backend.update_manifest()

    def count_loaded_instances(self, model_id: str) -> int:
        count = 0
        for backend in self.backends:
            if model_id not in backend.models:
                continue
            if backend.models[model_id].is_loaded:
                count += 1
        return count

    def report_map(self) -> dict[Any, Any]:
        """Return a report map of the status of known backends and models"""
        report: dict[Any, Any] = {}
        for backend in self.backends:
            br = report[backend.url] = {}
            br["models"] = {}
            br["memory"] = backend.memory
            for model in backend.models.values():
                br["models"][model.id] = {
                    "loaded": model.is_loaded,
                    "memory": model.memory_usage,
                }
        return report

    def close(self):
        self.tasks.terminate()
