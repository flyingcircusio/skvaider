"""Placement membership of a backend in the proxy's model map.

The flags follow Ceph's OSD flags:

* ``up``/``down`` is runtime reachability. The health probe owns this flag
  and repeatedly overwrites it.
* ``in``/``out`` is placement intent. It is never derived from ``up`` or
  from the maintenance phase; it changes only through explicit commands
  (admin API/CLI) and the maintenance workflow.
* ``maintenance`` is the drain state reported by the inference server, or a
  maintenance requested by an operator. It lives outside the ``in``/``up``
  mechanism: entering maintenance explicitly takes the backend ``out`` and
  leaving restores ``in`` if maintenance was what took it out.

A backend that is ``in`` but ``down`` keeps its placement intent and stays
placed for ``DOWN_OUT_GRACE`` (Ceph's ``mon_osd_down_out_interval``). After
that, placement policy stops using it without rewriting the ``in`` flag, so
a recovered backend is eligible again without operator intervention.
"""

from __future__ import annotations

import datetime
from collections.abc import Callable
from typing import Literal

import structlog
from pydantic import BaseModel

from skvaider.manifest import MaintenancePhase

log = structlog.stdlib.get_logger()

type Up = Literal["up", "down"]
type In = Literal["in", "out"]

DOWN_OUT_GRACE = datetime.timedelta(minutes=15)


class MapRecord(BaseModel):
    """Persisted map state of one backend."""

    up: Up
    up_last_change: datetime.datetime
    in_: In
    in_last_change: datetime.datetime
    maintenance: MaintenancePhase
    maintenance_last_change: datetime.datetime
    maintenance_operator: bool = False
    in_before_maintenance: In | None = None


class Flag[T]:
    """A typed state value that remembers when it changed.

    Subscribers are notified synchronously on every real transition, so they
    must not block and must not mark another flag: flag owners decide changes,
    observers only react.
    """

    def __init__(self, state: T) -> None:
        self.state: T = state
        self.last_change = datetime.datetime.now(datetime.UTC)
        self._subscribers: list[Callable[[T], None]] = []

    def mark(self, state: T) -> bool:
        """Set the state; notify subscribers iff it changed."""
        if state == self.state:
            return False
        self.state = state
        self.last_change = datetime.datetime.now(datetime.UTC)
        for subscriber in list(self._subscribers):
            try:
                subscriber(state)
            except Exception:
                log.exception("map subscriber failed")
        return True

    def restore(self, state: T, last_change: datetime.datetime) -> None:
        """Set the state without notifying (state file load)."""
        self.state = state
        self.last_change = last_change

    def subscribe(self, subscriber: Callable[[T], None]) -> None:
        self._subscribers.append(subscriber)

    @property
    def age(self) -> datetime.timedelta:
        return datetime.datetime.now(datetime.UTC) - self.last_change


class BackendMap:
    """Placement flags of a backend: ``up``, ``in``, and ``maintenance``.

    Placement uses ``placement_eligible``: ``in`` and either ``up`` or within
    the down grace period. The maintenance phase does not enter that
    computation; it only changes ``in`` on enter/exit.

    ``observe_maintenance`` applies the drain state reported by the inference
    server. While an operator owns maintenance (``enter_maintenance(...,
    operator=True)``), those observations are ignored until an operator exits,
    so a local server restart cannot silently take a host back into service.
    """

    up: Flag[Up]
    in_: Flag[In]
    maintenance: Flag[MaintenancePhase]

    def __init__(self) -> None:
        self.up = Flag[Up]("down")
        # A backend that has never reported up must not be placed even though
        # the down grace period has only just started.
        self.up.last_change -= DOWN_OUT_GRACE + datetime.timedelta(seconds=1)
        self.in_ = Flag[In]("in")
        self.maintenance = Flag[MaintenancePhase]("none")
        self._maintenance_operator = False
        self._in_before_maintenance: In | None = None
        self._suspend_notifications = 0
        self._placement_eligible = self.placement_eligible
        self._subscribers: list[Callable[[], None]] = []
        for flag in (self.up, self.in_, self.maintenance):
            flag.subscribe(lambda _: self._changed())

    @property
    def is_up(self) -> bool:
        return self.up.state == "up"

    @property
    def is_in(self) -> bool:
        return self.in_.state == "in"

    @property
    def in_maintenance(self) -> bool:
        return self.maintenance.state != "none"

    @property
    def maintenance_operator(self) -> bool:
        return self._maintenance_operator

    @property
    def placement_eligible(self) -> bool:
        """Whether the placement policy may put models on this backend.

        This is policy, not a flag: ``in`` stays ``in`` while the backend is
        down, exactly like a Ceph OSD stays ``in`` until marked ``out``.
        """
        if not self.is_in:
            return False
        return self.is_up or self.up.age <= DOWN_OUT_GRACE

    def set_in(self, state: In) -> None:
        """Set placement intent explicitly; an operator decision wins."""
        if self.in_maintenance:
            # Do not undo this when maintenance ends.
            self._in_before_maintenance = None
        self.in_.mark(state)

    def observe_maintenance(self, phase: MaintenancePhase) -> None:
        """Apply the maintenance phase reported by the inference server."""
        if self._maintenance_operator:
            log.debug(
                "ignoring inference maintenance state, operator owns it",
                phase=phase,
            )
            return
        if phase == self.maintenance.state:
            return
        if phase == "none":
            self.exit_maintenance()
        elif self.maintenance.state == "none":
            self.enter_maintenance(phase)
        else:
            self.maintenance.mark(phase)

    def enter_maintenance(
        self, phase: MaintenancePhase = "requested", *, operator: bool = False
    ) -> None:
        """Enter maintenance and take the backend out of placement."""
        if operator:
            self._maintenance_operator = True
        if phase == "none":
            raise ValueError("maintenance phase must not be 'none'")
        self._suspend_notifications += 1
        try:
            if not self.in_maintenance and self.in_.state == "in":
                self._in_before_maintenance = "in"
                self.in_.mark("out")
            self.maintenance.mark(phase)
        finally:
            self._suspend_notifications -= 1
        self._changed()

    def exit_maintenance(self, *, operator: bool = False) -> None:
        """Leave maintenance and restore the pre-maintenance ``in`` state."""
        if operator:
            self._maintenance_operator = False
        self._suspend_notifications += 1
        try:
            if self.in_maintenance:
                self.maintenance.mark("none")
            if self._in_before_maintenance == "in":
                self.in_.mark("in")
            self._in_before_maintenance = None
        finally:
            self._suspend_notifications -= 1
        self._changed()

    def tick(self) -> None:
        """Announce the end of the down grace period; harmless otherwise."""
        eligible = self.placement_eligible
        if eligible == self._placement_eligible:
            return
        self._placement_eligible = eligible
        self._notify()

    def subscribe(self, subscriber: Callable[[], None]) -> None:
        self._subscribers.append(subscriber)

    def restore(self, record: MapRecord) -> None:
        """Load persisted state without announcing transitions."""
        self.up.restore(record.up, record.up_last_change)
        self.in_.restore(record.in_, record.in_last_change)
        self.maintenance.restore(
            record.maintenance, record.maintenance_last_change
        )
        self._maintenance_operator = record.maintenance_operator
        self._in_before_maintenance = record.in_before_maintenance
        self._placement_eligible = self.placement_eligible

    def to_record(self) -> MapRecord:
        return MapRecord(
            up=self.up.state,
            up_last_change=self.up.last_change,
            in_=self.in_.state,
            in_last_change=self.in_.last_change,
            maintenance=self.maintenance.state,
            maintenance_last_change=self.maintenance.last_change,
            maintenance_operator=self._maintenance_operator,
            in_before_maintenance=self._in_before_maintenance,
        )

    def _changed(self) -> None:
        if self._suspend_notifications:
            return
        self._placement_eligible = self.placement_eligible
        self._notify()

    def _notify(self) -> None:
        for subscriber in list(self._subscribers):
            try:
                subscriber()
            except Exception:
                log.exception("map subscriber failed")
