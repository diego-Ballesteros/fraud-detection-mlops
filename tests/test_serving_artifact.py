"""Tests of the API's artifact loader, of what the app imports, and of where the artifact's
identity is defined."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.config import settings
from fraud_detection.models import registry
from fraud_detection.monitoring.performance import OPERATING_THRESHOLD
from fraud_detection.serving import artifact as artifact_module
from fraud_detection.serving.artifact import ArtifactIntegrityError, load_artifact

HEAVY_PACKAGES = ("mlflow", "shap", "optuna", "evidently", "matplotlib")
"""What the image does not install (ADR 0015): the app must not import any of them."""

FRAUD = {
    "step": 450,
    "type": "TRANSFER",
    "amount": 181000.0,
    "oldbalanceOrg": 181000.0,
    "oldbalanceDest": 0.0,
}
"""The TRANSFER that empties the account (ROADMAP section 3): p = 1.000000."""
LEGITIMATE = {
    "step": 450,
    "type": "PAYMENT",
    "amount": 9839.64,
    "oldbalanceOrg": 170136.0,
    "oldbalanceDest": 0.0,
}
"""The ordinary PAYMENT (ROADMAP section 3): p = 0.000055."""


def test_loads_the_artifact_and_checks_its_identity() -> None:
    loaded = load_artifact()
    assert loaded.sha256 == settings.ARTIFACT_SHA256
    assert loaded.size_bytes == settings.ARTIFACT_PATH.stat().st_size
    assert loaded.name == settings.REGISTERED_MODEL_NAME
    assert loaded.registry_version == settings.ARTIFACT_VERSION
    assert loaded.algorithm == "LGBMClassifier"
    rows = pd.DataFrame([FRAUD, LEGITIMATE], columns=list(settings.MODEL_INPUT_COLUMNS))
    fraud, legitimate = loaded.fraud_probability(rows)
    assert fraud >= OPERATING_THRESHOLD > legitimate


def test_an_intact_copy_elsewhere_loads(tmp_path: Path) -> None:
    copy = tmp_path / "copy.pkl"
    shutil.copyfile(settings.ARTIFACT_PATH, copy)
    assert load_artifact(copy).sha256 == settings.ARTIFACT_SHA256


def test_an_altered_copy_is_refused_before_it_is_unpickled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = bytearray(settings.ARTIFACT_PATH.read_bytes())
    data[-2] ^= 0xFF
    altered = tmp_path / "altered.pkl"
    altered.write_bytes(bytes(data))

    def must_not_unpickle(_: bytes) -> None:
        raise AssertionError("pickle.loads ran on bytes whose hash did not match")

    monkeypatch.setattr(artifact_module.pickle, "loads", must_not_unpickle)
    with pytest.raises(ArtifactIntegrityError, match=settings.ARTIFACT_SHA256):
        load_artifact(altered)


def heavy_packages_after(statements: str) -> list[str]:
    """Run statements in a fresh interpreter; return which heavy packages it then has loaded."""
    probe = (
        f"{statements}\n"
        "import json, sys\n"
        f"heavy = {HEAVY_PACKAGES!r}\n"
        "print(json.dumps(sorted({name.split('.')[0] for name in sys.modules} & set(heavy))))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False, timeout=300
    )
    assert result.returncode == 0, result.stderr
    return list(json.loads(result.stdout.strip().splitlines()[-1]))


def test_the_app_imports_and_loads_without_the_ml_group() -> None:
    """Importing the app, building it and loading the artifact and the baseline, as its startup
    does, leaves none of the packages the image lacks in ``sys.modules``."""
    loaded = heavy_packages_after(
        "import fraud_detection.serving.app as serving_app\n"
        "serving_app.create_app()\n"
        "from fraud_detection.serving.artifact import load_artifact\n"
        "from fraud_detection.serving.baseline import ReferenceBaseline\n"
        "load_artifact()\n"
        "ReferenceBaseline.load()\n"
    )
    assert loaded == []


def test_the_import_guard_can_fail() -> None:
    """Control: the same probe on a module known to import mlflow finds it."""
    assert "mlflow" in heavy_packages_after("import fraud_detection.models.registry")


def test_the_artifact_identity_has_one_definition(tmp_path: Path) -> None:
    """registry re-exports the very objects of config, and the sha256 is written only there."""
    assert registry.ARTIFACT_PATH is settings.ARTIFACT_PATH
    assert registry.REGISTERED_MODEL_NAME is settings.REGISTERED_MODEL_NAME
    assert registry.ARTIFACT_VERSION is settings.ARTIFACT_VERSION
    assert registry.MODEL_INPUT_COLUMNS is settings.MODEL_INPUT_COLUMNS

    literal = re.compile(re.escape(settings.ARTIFACT_SHA256))

    def files_with_literal(roots: list[Path]) -> list[Path]:
        return sorted(
            path
            for root in roots
            for path in root.rglob("*.py")
            if literal.search(path.read_text(encoding="utf-8"))
        )

    # Control: the scan finds the literal wherever it is written.
    for name in ("a.py", "b.py"):
        (tmp_path / name).write_text(f'SHA = "{settings.ARTIFACT_SHA256}"\n', encoding="utf-8")
    assert len(files_with_literal([tmp_path])) == 2

    roots = [settings.ROOT_DIR / name for name in ("src", "scripts", "app")]
    config_file = settings.ROOT_DIR / "src" / "fraud_detection" / "config.py"
    assert files_with_literal(roots) == [config_file]
