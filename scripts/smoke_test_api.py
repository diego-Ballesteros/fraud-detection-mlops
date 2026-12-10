"""Smoke test of a live fraud detection API: local, in a container, or on Render.

**Standard library only.** The CD runner runs it without installing the project, so it cannot
import ``fraud_detection``; ``tests/test_smoke_script.py`` checks that every import is from the
standard library.

It checks, in this order, and stops with exit code 1 and a message at the first failure:

1. ``/health`` answers 200. It polls until then, for at most ``--wait-seconds``: a container
   that is starting, or a Render instance waking up, is not a failure yet.
2. ``/info`` reports the sha256 of ``app/model/fraud_detection_pipeline.pkl`` **in this
   checkout**, computed here with ``hashlib``. That proves the API serves the repository's
   artifact without writing the digest down a second time: it lives only in ``config.py``.
3. With ``--expect-git-sha``, ``/info`` reports that commit.
4. ``/predict`` scores the TRANSFER that empties the account as fraud, and the ordinary PAYMENT
   as legitimate (``docs/ROADMAP.md``, sections 3 and 5.2).
5. A field outside the contract is a 422, and so is an amount of NaN (ERR-028: it used to be
   a 500).
6. ``/metrics`` exposes ``prediction_requests_total`` and ``prediction_drift_total``.

When every check passes it prints the table of checks and exits with 0.

Run with ``python scripts/smoke_test_api.py --url http://localhost:8000``.
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

ROOT_DIR: Final[Path] = Path(__file__).resolve().parents[1]
ARTIFACT_PATH: Final[Path] = ROOT_DIR / "app" / "model" / "fraud_detection_pipeline.pkl"
"""The artifact of this checkout; a test checks it is ``settings.ARTIFACT_PATH``."""

REQUEST_TIMEOUT_SECONDS: Final[float] = 30.0
POLL_INTERVAL_SECONDS: Final[float] = 2.0
DEFAULT_WAIT_SECONDS: Final[float] = 120.0

FRAUD: Final[dict[str, Any]] = {
    "step": 450,
    "type": "TRANSFER",
    "amount": 181000.0,
    "oldbalanceOrg": 181000.0,
    "oldbalanceDest": 0.0,
}
"""The TRANSFER that empties the origin account: the simulator's fraud signature (ADR 0007)."""

LEGITIMATE: Final[dict[str, Any]] = {
    "step": 450,
    "type": "PAYMENT",
    "amount": 9839.64,
    "oldbalanceOrg": 170136.0,
    "oldbalanceDest": 0.0,
}
"""An ordinary PAYMENT, the same as ``tests/test_serving_app.py``."""

METRIC_NAMES: Final[tuple[str, ...]] = ("prediction_requests_total", "prediction_drift_total")


class SmokeCheckError(Exception):
    """A check failed; the message says which one and what came back."""


@dataclass(frozen=True)
class Reply:
    """An HTTP answer: its status code and its body."""

    status: int
    body: bytes

    def json(self) -> Any:
        """The body as JSON.

        Raises:
            SmokeCheckError: If the body is not JSON.
        """
        try:
            return json.loads(self.body)
        except ValueError as error:
            raise SmokeCheckError(f"the body is not JSON: {self.body[:200]!r}") from error


def call(url: str, *, method: str = "GET", body: bytes | None = None) -> Reply:
    """Send one request and return the answer, whatever its status code.

    Args:
        url: The full URL.
        method: The HTTP method.
        body: A JSON body, sent as ``application/json``; ``None`` for no body.

    Returns:
        The status code and the body, also for a 4xx or a 5xx.

    Raises:
        SmokeCheckError: If no answer arrived: refused connection, DNS failure or timeout.
    """
    headers = {"Content-Type": "application/json"} if body is not None else {}
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return Reply(status=response.status, body=response.read())
    except urllib.error.HTTPError as error:
        with error:
            return Reply(status=error.code, body=error.read())
    except (urllib.error.URLError, OSError) as error:
        raise SmokeCheckError(f"{method} {url}: no answer ({error})") from error


def post_json(url: str, payload: dict[str, Any]) -> Reply:
    """POST ``payload`` as JSON; NaN is written as the bare token ``NaN``, as a client could."""
    return call(url, method="POST", body=json.dumps(payload).encode("utf-8"))


def expect_status(reply: Reply, expected: int, what: str) -> None:
    """Fail unless ``reply`` has the ``expected`` status code."""
    if reply.status != expected:
        raise SmokeCheckError(
            f"{what}: expected {expected}, got {reply.status}: {reply.body[:300]!r}"
        )


def wait_for_health(base_url: str, wait_seconds: float) -> float:
    """Poll ``/health`` until it answers 200.

    Args:
        base_url: The API's root URL, without a trailing slash.
        wait_seconds: How long to keep trying.

    Returns:
        Seconds from the first attempt to the first 200.

    Raises:
        SmokeCheckError: If no 200 arrived within ``wait_seconds``.
    """
    started = time.monotonic()
    deadline = started + wait_seconds
    while True:
        try:
            reply = call(f"{base_url}/health")
            if reply.status == 200:
                return time.monotonic() - started
            last = f"status {reply.status}: {reply.body[:200]!r}"
        except SmokeCheckError as error:
            last = str(error)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SmokeCheckError(
                f"/health did not answer 200 within {wait_seconds:g} s; last: {last}"
            )
        time.sleep(min(POLL_INTERVAL_SECONDS, remaining))


def sha256_of(path: Path) -> str:
    """The sha256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_checks(
    base_url: str, wait_seconds: float, expect_git_sha: str | None, rows: list[tuple[str, str]]
) -> None:
    """Run every check in order, appending a ``(check, detail)`` row as each one passes.

    Args:
        base_url: The API's root URL, without a trailing slash.
        wait_seconds: How long ``/health`` may take to answer 200.
        expect_git_sha: The commit ``/info`` must report, or ``None`` to skip that check.
        rows: Where the passed checks go; on a failure it keeps the ones before it.

    Raises:
        SmokeCheckError: At the first check that fails.
    """
    seconds = wait_for_health(base_url, wait_seconds)
    rows.append(("GET /health -> 200", f"first 200 after {seconds:.1f} s of polling"))

    info_reply = call(f"{base_url}/info")
    expect_status(info_reply, 200, "GET /info")
    info = info_reply.json()
    local = sha256_of(ARTIFACT_PATH)
    served = info.get("model", {}).get("sha256")
    if served != local:
        raise SmokeCheckError(
            f"/info reports sha256 {served}, but {ARTIFACT_PATH.name} in this checkout has "
            f"{local}: the API is not serving the repository's artifact"
        )
    rows.append(("/info sha256 == checkout artifact", local[:12] + "..."))

    if expect_git_sha is not None:
        reported = info.get("git_sha")
        if reported != expect_git_sha:
            raise SmokeCheckError(
                f"/info reports git_sha {reported!r}, expected {expect_git_sha!r}: "
                "the API is not serving that commit"
            )
        rows.append(("/info git_sha", reported))

    for name, payload, expected in (("TRANSFER", FRAUD, True), ("PAYMENT", LEGITIMATE, False)):
        reply = post_json(f"{base_url}/predict", payload)
        expect_status(reply, 200, f"POST /predict ({name})")
        body = reply.json()
        if body.get("is_fraud") is not expected:
            raise SmokeCheckError(
                f"POST /predict ({name}): expected is_fraud {expected}, got "
                f"{body.get('is_fraud')!r} with probability {body.get('fraud_probability')!r}"
            )
        rows.append(
            (
                f"POST /predict {name} -> is_fraud {str(expected).lower()}",
                f"probability {body['fraud_probability']:.6f}",
            )
        )

    reply = post_json(f"{base_url}/predict", {**FRAUD, "newbalanceOrig": 0.0})
    expect_status(reply, 422, "POST /predict with the extra field newbalanceOrig")
    rows.append(("POST /predict extra field -> 422", "newbalanceOrig refused"))

    reply = post_json(f"{base_url}/predict", {**FRAUD, "amount": float("nan")})
    expect_status(reply, 422, "POST /predict with amount NaN (ERR-028)")
    rows.append(("POST /predict amount NaN -> 422", "refused, not a 500"))

    reply = call(f"{base_url}/metrics")
    expect_status(reply, 200, "GET /metrics")
    text = reply.body.decode("utf-8", errors="replace")
    missing = [name for name in METRIC_NAMES if name not in text]
    if missing:
        raise SmokeCheckError(f"/metrics does not expose {', '.join(missing)}")
    rows.append(("GET /metrics", ", ".join(METRIC_NAMES)))


def format_table(rows: Sequence[tuple[str, str]], status: str = "ok") -> str:
    """The checks as a plain-text table, one row per check."""
    width = max((len(check) for check, _ in rows), default=5)
    lines = [f"{'check':<{width}}  {'result':<6}  detail", f"{'-' * width}  ------  ------"]
    lines += [f"{check:<{width}}  {status:<6}  {detail}" for check, detail in rows]
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The command-line arguments."""
    parser = argparse.ArgumentParser(description="Smoke test of a live fraud detection API.")
    parser.add_argument(
        "--url", required=True, help="Root URL of the API, e.g. http://localhost:8000"
    )
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=DEFAULT_WAIT_SECONDS,
        help=f"How long /health may take to answer 200 (default {DEFAULT_WAIT_SECONDS:g})",
    )
    parser.add_argument(
        "--expect-git-sha", default=None, help="The commit /info must report, if given"
    )
    args = parser.parse_args(argv)
    if args.wait_seconds < 0:
        parser.error("--wait-seconds must be >= 0")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run the smoke test against ``--url``.

    Returns:
        0 when every check passes; 1 at the first failure.
    """
    args = parse_args(argv)
    base_url = args.url.rstrip("/")
    print(f"smoke test of {base_url}")
    rows: list[tuple[str, str]] = []
    try:
        run_checks(base_url, args.wait_seconds, args.expect_git_sha, rows)
    except SmokeCheckError as failure:
        if rows:
            print(format_table(rows))
        print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print(format_table(rows))
    print(f"all {len(rows)} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
