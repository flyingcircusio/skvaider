"""Maintenance mode for an inference server.

The phase is derived from the maintenance request and the proxy's
``in_placement`` flag, so it cannot get stuck: if the proxy never moves us
out, the phase stays at ``requested`` and the caller's timeout aborts the
maintenance.

Phases: ``requested`` (proxy still places models here), ``out`` (proxy
removed us from the map; safe to stop the machine), ``none`` (not in
maintenance). Models may keep running after ``out`` and are only stopped by
the maintenance itself.
"""

from __future__ import annotations

import datetime
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from skvaider.manifest import (
    MaintenancePhase,
    MaintenanceStatus,
)

if TYPE_CHECKING:
    from skvaider.inference.model import Model


@dataclass
class Maintenance:
    """State of the maintenance request of an inference server."""

    requested: bool = False
    since: datetime.datetime | None = None
    reason: str | None = None

    def request(self, reason: str | None = None) -> None:
        """Idempotent; keeps the original start time."""
        if reason is not None:
            self.reason = reason
        if self.requested:
            return
        self.requested = True
        self.since = datetime.datetime.now(datetime.UTC)

    def leave(self) -> None:
        """Leave maintenance. Idempotent."""
        self.requested = False
        self.since = None
        self.reason = None

    @staticmethod
    def pending(models: Iterable[Model]) -> list[str]:
        """Models that are still running on this server."""
        return sorted(
            model.config.id
            for model in models
            if model.process_status != "stopped"
        )

    def phase(self, in_placement: bool) -> MaintenancePhase:
        if not self.requested:
            return "none"
        if in_placement:
            return "requested"
        return "out"

    def status(
        self,
        manifest: set[str],
        in_placement: bool,
        models: Iterable[Model],
    ) -> MaintenanceStatus:
        return MaintenanceStatus(
            phase=self.phase(in_placement),
            since=self.since,
            reason=self.reason,
            manifest=sorted(manifest),
            pending_models=self.pending(models),
        )
