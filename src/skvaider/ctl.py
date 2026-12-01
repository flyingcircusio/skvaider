"""Operator CLI for the proxy's backend placement flags.

Ceph-like commands::

    skvaider-ctl status
    skvaider-ctl in <backend>
    skvaider-ctl out <backend>
    skvaider-ctl up <backend>
    skvaider-ctl down <backend>
    skvaider-ctl maintenance enter <backend> [--wait 300]
    skvaider-ctl maintenance exit <backend>

The proxy and admin token come from ``--proxy``/``--token`` or the
``SKVAIDER_PROXY_URL``/``SKVAIDER_ADMIN_TOKEN`` environment variables.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from typing import Any

import httpx

DEFAULT_TIMEOUT = 10.0
DEFAULT_MAINTENANCE_WAIT = 300.0
DEFAULT_POLL_INTERVAL = 2.0

EXIT_OK = 0
EXIT_FAILURE = 1


def client(args: argparse.Namespace) -> httpx.Client:
    return httpx.Client(
        base_url=args.proxy.rstrip("/"),
        headers={"Authorization": f"Bearer {args.token}"},
        timeout=DEFAULT_TIMEOUT,
    )


def backend_row(status: dict[str, Any]) -> str:
    maintenance = status["maintenance"]
    if status["maintenance_operator"]:
        maintenance += " (operator)"
    eligible = "yes" if status["placement_eligible"] else "no"
    loaded = ",".join(status["loaded_models"]) or "-"
    return (
        f"{status['backend']:<28} {status['up']:<4} {status['in']:<3} "
        f"{maintenance:<22} {eligible:<8} {loaded}"
    )


def print_status(statuses: list[dict[str, Any]]) -> None:
    print(
        f"{'BACKEND':<28} {'UP':<4} {'IN':<3} {'MAINTENANCE':<22} "
        f"{'ELIGIBLE':<8} LOADED"
    )
    for status in statuses:
        print(backend_row(status))


def request(client: httpx.Client, method: str, path: str, **kwargs: Any) -> Any:
    response = client.request(method, path, **kwargs)
    response.raise_for_status()
    return response.json()


def wait_for_drain(
    client: httpx.Client, backend: str, wait: float, poll_interval: float
) -> bool:
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        statuses = request(client, "GET", "/admin/backends")
        status = next((s for s in statuses if s["backend"] == backend), None)
        if status is None:
            print(f"unknown backend {backend!r}", file=sys.stderr)
            return False
        if not status["loaded_models"]:
            print(f"{backend} is drained")
            return True
        print(f"{backend} still runs: {', '.join(status['loaded_models'])}")
        time.sleep(poll_interval)
    print(f"{backend} is still draining after {wait:g}s", file=sys.stderr)
    return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skvaider-ctl",
        description="Control backend placement flags on a skvaider proxy.",
    )
    parser.add_argument(
        "--proxy",
        default=os.environ.get("SKVAIDER_PROXY_URL"),
        help="base URL of the proxy (default: $SKVAIDER_PROXY_URL)",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("SKVAIDER_ADMIN_TOKEN"),
        help="admin token (default: $SKVAIDER_ADMIN_TOKEN)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("status", help="show all backend flags")

    for command, help_text in (
        ("in", "put a backend into placement"),
        ("out", "take a backend out of placement"),
        ("up", "mark a backend reachable"),
        ("down", "mark a backend unreachable"),
    ):
        flag_parser = subparsers.add_parser(command, help=help_text)
        flag_parser.add_argument("backend", help="backend base URL")

    maintenance = subparsers.add_parser(
        "maintenance", help="enter or exit maintenance"
    )
    maintenance_sub = maintenance.add_subparsers(
        dest="maintenance_command", required=True
    )
    for command, help_text in (
        ("enter", "take a backend out of placement and wait for its models"),
        ("exit", "put the backend back into placement"),
    ):
        maintenance_parser = maintenance_sub.add_parser(command, help=help_text)
        maintenance_parser.add_argument("backend", help="backend base URL")
        if command == "enter":
            maintenance_parser.add_argument(
                "--wait",
                type=float,
                default=DEFAULT_MAINTENANCE_WAIT,
                help="seconds to wait for the backend to drain (0: do not wait)",
            )
            maintenance_parser.add_argument(
                "--poll-interval",
                type=float,
                default=DEFAULT_POLL_INTERVAL,
                help="seconds between drain polls",
            )
            maintenance_parser.add_argument(
                "--reason", default=None, help="reason recorded in the log"
            )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.proxy:
        print(
            "no proxy URL: pass --proxy or set SKVAIDER_PROXY_URL",
            file=sys.stderr,
        )
        return EXIT_FAILURE
    if not args.token:
        print(
            "no admin token: pass --token or set SKVAIDER_ADMIN_TOKEN",
            file=sys.stderr,
        )
        return EXIT_FAILURE

    try:
        with client(args) as http:
            if args.command == "status":
                print_status(request(http, "GET", "/admin/backends"))
                return EXIT_OK

            if args.command == "maintenance":
                action = f"maintenance-{args.maintenance_command}"
            else:
                action = args.command
            body: dict[str, Any] = {"backend": args.backend}
            if (
                args.command == "maintenance"
                and args.maintenance_command == "enter"
            ):
                body["reason"] = args.reason
            status = request(
                http, "POST", f"/admin/backends/{action}", json=body
            )
            print(backend_row(status))
            if (
                args.command == "maintenance"
                and args.maintenance_command == "enter"
                and args.wait > 0
            ):
                drained = wait_for_drain(
                    http, args.backend, args.wait, args.poll_interval
                )
                return EXIT_OK if drained else EXIT_FAILURE
            return EXIT_OK
    except httpx.HTTPStatusError as e:
        print(
            f"proxy returned {e.response.status_code}: {e.response.text}",
            file=sys.stderr,
        )
        return EXIT_FAILURE
    except httpx.HTTPError as e:
        print(f"could not reach proxy: {e}", file=sys.stderr)
        return EXIT_FAILURE


if __name__ == "__main__":
    sys.exit(main())
