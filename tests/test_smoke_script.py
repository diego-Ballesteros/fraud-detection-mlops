"""Tests of ``scripts/smoke_test_api.py`` against the real app, served by uvicorn on loopback.

The app is the one ``app/main.py`` mounts (``create_app()`` on its default paths: the real
artifact and the committed baseline), on a free port of 127.0.0.1, in a thread. The script runs
as a subprocess, as the CD runs it. The fixture does not wait for the server: the script's own
polling of ``/health`` has to absorb the startup, as it will absorb a cold start.
"""

import ast
import importlib.util
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from types import ModuleType

import pytest
import uvicorn

from fraud_detection.config import settings
from fraud_detection.serving.app import GIT_SHA_ENV, IMAGE_TAG_ENV, create_app

SCRIPT = settings.ROOT_DIR / "scripts" / "smoke_test_api.py"
GIT_SHA = "abc1234"
SUBPROCESS_TIMEOUT_SECONDS = 180


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.fixture(scope="module")
def live_url() -> Iterator[str]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(GIT_SHA_ENV, GIT_SHA)  # create_app reads the build from the environment
        patch.setenv(IMAGE_TAG_ENV, "test")
        app = create_app()
    port = free_loopback_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=30)


def run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
        check=False,
    )


def test_the_smoke_test_passes_against_the_real_app(live_url: str) -> None:
    result = run_script("--url", live_url, "--wait-seconds", "60", "--expect-git-sha", GIT_SHA)
    assert result.returncode == 0, result.stdout + result.stderr
    for check in (
        "GET /health -> 200",
        "/info sha256 == checkout artifact",
        "/info git_sha",
        "POST /predict TRANSFER -> is_fraud true",
        "POST /predict PAYMENT -> is_fraud false",
        "POST /predict extra field -> 422",
        "POST /predict amount NaN -> 422",
        "GET /metrics",
    ):
        assert check in result.stdout, check
    assert "all 8 checks passed" in result.stdout


def test_a_wrong_git_sha_fails_at_that_check(live_url: str) -> None:
    """Control: the script can fail, and it fails where the defect is, not earlier."""
    result = run_script("--url", live_url, "--wait-seconds", "60", "--expect-git-sha", "deadbee")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAIL: /info reports git_sha 'abc1234', expected 'deadbee'" in result.stderr
    assert "/info sha256 == checkout artifact" in result.stdout  # the checks before it passed
    assert "POST /predict" not in result.stdout  # and none after it ran


def test_nothing_listening_fails_after_the_wait() -> None:
    result = run_script("--url", f"http://127.0.0.1:{free_loopback_port()}", "--wait-seconds", "1")
    assert result.returncode == 1
    assert "/health did not answer 200 within 1 s" in result.stderr


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("smoke_test_api", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_hashes_the_artifact_the_app_serves() -> None:
    """The script cannot import config, so it rebuilds the path; it must be the same file."""
    assert load_script().ARTIFACT_PATH == settings.ARTIFACT_PATH


def non_stdlib_imports(source: str) -> list[str]:
    tree = ast.parse(source)
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append(node.module)
    return sorted({name for name in names if name.split(".")[0] not in sys.stdlib_module_names})


def test_the_script_imports_only_the_standard_library() -> None:
    """It runs on the CD runner without the project installed."""
    # Control: the scan finds a third-party import, plain or from-style, and the project's own.
    probe = "import json\nimport requests\nfrom fraud_detection.config import settings\n"
    assert non_stdlib_imports(probe) == ["fraud_detection.config", "requests"]
    assert non_stdlib_imports(SCRIPT.read_text(encoding="utf-8")) == []
