"""Tests of ``scripts/promote_model.py``: its deployment tags name the service the stack scrapes.

The promotion itself (alias, tags, idempotence, the sha256 guard) is tested in
``test_registry.py`` against a local store; this script only points it at the remote one.
"""

import importlib.util
from types import ModuleType
from urllib.parse import urlsplit

from fraud_detection.config import settings
from fraud_detection.models.registry import ARTIFACT_SHA256_TAG

SCRIPT = settings.ROOT_DIR / "scripts" / "promote_model.py"
RENDER_PROMETHEUS = settings.ROOT_DIR / "monitoring" / "prometheus" / "prometheus.render.yml"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("promote_model", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


promote = load_script()


def test_the_deployment_url_is_the_render_target_prometheus_scrapes() -> None:
    # Read as text: PyYAML is not a direct dependency of the project.
    config = RENDER_PROMETHEUS.read_text(encoding="utf-8")
    url = urlsplit(promote.DEPLOYMENT_TAGS["deployment.url"])
    assert url.scheme == "https"
    assert url.path in ("", "/")
    assert f'- targets: ["{url.netloc}"]' in config
    assert "scheme: https" in config


def test_the_deployment_tags_do_not_touch_the_identity_tag() -> None:
    assert ARTIFACT_SHA256_TAG not in promote.DEPLOYMENT_TAGS
    assert all(name.startswith("deployment.") for name in promote.DEPLOYMENT_TAGS)
    assert promote.DEPLOYMENT_TAGS["deployment.image"].startswith("docker.io/")
    assert promote.DEPLOYMENT_TAGS["deployment.image"].endswith("/fraud-detection-api")
