import datetime

from skvaider.proxy.map import DOWN_OUT_GRACE, BackendMap, In


def test_flags_are_independent():
    m = BackendMap()
    assert m.up.state == "down"
    assert m.in_.state == "in"
    assert m.maintenance.state == "none"
    # A fresh backend is inside the down grace, like a Ceph OSD marked down.
    assert m.placement_eligible

    m.up.mark("up")
    assert m.is_up
    assert m.is_in
    assert m.placement_eligible


def test_down_grace_keeps_placement_without_rewriting_in():
    m = BackendMap()
    m.up.mark("up")

    m.up.mark("down")
    # A flapping probe must not churn placements, and the in flag stays in.
    assert m.is_in
    assert m.placement_eligible

    m.up.restore(
        "down", datetime.datetime.now(datetime.UTC) - 2 * DOWN_OUT_GRACE
    )
    m.tick()
    assert not m.placement_eligible
    assert m.is_in

    m.up.mark("up")
    assert m.placement_eligible


def test_down_grace_expiry_is_announced_once():
    m = BackendMap()
    m.up.mark("up")
    m.up.mark("down")
    m.up.restore(
        "down", datetime.datetime.now(datetime.UTC) - 2 * DOWN_OUT_GRACE
    )
    calls: list[int] = []
    m.subscribe(lambda: calls.append(1))

    m.tick()
    m.tick()
    assert calls == [1]


def test_maintenance_takes_the_backend_out_and_back_in():
    m = BackendMap()
    m.up.mark("up")
    placements: list[In] = []
    m.subscribe(lambda: placements.append(m.in_.state))

    m.enter_maintenance()
    assert m.is_in
    assert not m.placement_eligible
    assert m.in_maintenance
    assert m.maintenance.state == "requested"

    m.mark_out_for_maintenance()
    assert not m.is_in

    m.exit_maintenance()
    assert m.is_in
    assert m.maintenance.state == "none"
    assert placements[-1] == "in"


def test_operator_out_during_maintenance_survives_exit():
    m = BackendMap()
    m.up.mark("up")

    m.enter_maintenance()
    m.mark_out_for_maintenance()
    assert not m.is_in

    # The operator explicitly keeps it out after maintenance.
    m.set_in("out")
    m.exit_maintenance()
    assert not m.is_in


def test_operator_maintenance_ignores_inference_observations():
    m = BackendMap()
    m.up.mark("up")

    m.enter_maintenance(operator=True)
    assert m.maintenance_operator
    assert m.is_in
    assert not m.placement_eligible

    # A local inference restart must not put the host back in service.
    m.observe_maintenance("none")
    assert m.in_maintenance
    assert m.is_in

    m.exit_maintenance(operator=True)
    assert m.is_in
    assert not m.maintenance_operator


def test_inference_maintenance_lifecycle():
    m = BackendMap()
    m.up.mark("up")

    m.observe_maintenance("requested")
    assert m.in_maintenance
    assert m.is_in
    assert not m.placement_eligible

    m.mark_out_for_maintenance()
    m.observe_maintenance("out")
    assert m.maintenance.state == "out"
    assert not m.is_in

    m.observe_maintenance("none")
    assert m.maintenance.state == "none"
    assert m.is_in


def test_set_in_is_explicit():
    m = BackendMap()
    m.up.mark("up")

    m.set_in("out")
    assert not m.is_in
    m.set_in("in")
    assert m.is_in


def test_unchanged_marks_do_not_notify():
    m = BackendMap()
    m.up.mark("up")
    calls: list[int] = []
    m.subscribe(lambda: calls.append(1))

    assert not m.up.mark("up")
    assert not m.in_.mark("in")
    assert not m.maintenance.mark("none")
    assert calls == []


def test_restore_is_silent_and_roundtrips():
    m = BackendMap()
    m.up.mark("up")
    m.enter_maintenance()
    m.mark_out_for_maintenance()
    m.maintenance.mark("out")

    restored = BackendMap()
    calls: list[int] = []
    restored.subscribe(lambda: calls.append(1))
    restored.restore(m.to_record())

    assert calls == []
    assert restored.up.state == "up"
    assert restored.in_.state == "out"
    assert restored.maintenance.state == "out"
    assert restored.up.last_change == m.up.last_change
    assert not restored.is_in

    m.exit_maintenance()
    restored.restore(m.to_record())
    assert restored.is_in
