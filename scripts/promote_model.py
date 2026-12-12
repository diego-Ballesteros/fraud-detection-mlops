"""Mark the deployed model in the Model Registry: alias ``production`` on version 1, with its tags.

Run from the repository root, with the MLflow credentials in ``.env``::

    uv run python scripts/promote_model.py

Steps, in order:

1. **Identity, before any network call.** The local artifact's sha256 must be
   ``settings.ARTIFACT_SHA256`` (ADR 0010): the version promoted is the file the API serves.
2. **Remote only.** MLflow is pointed at the server in ``.env``. There is no fallback to the
   local store: an alias written there would mark nothing anyone can see.
3. **Promotion** (``registry.promote_version``): version ``settings.ARTIFACT_VERSION`` of
   ``fraud-detection-pipeline`` must carry that same sha256 in its ``artifact_sha256`` tag; then
   the alias ``production`` points at it and the deployment tags are written. Only what differs
   is written, so a second run changes nothing.
4. **Read back through the alias:** the version that comes back must be that version, with that
   sha256 and those tags. The script prints it.

If the registry refuses the alias (a server without aliases), the script stops with exit code 1
and prints the server's answer. It writes no tag in that case and tries nothing else: the
alternative is a decision for the human (ROADMAP, section 5.8). No credential is printed.
"""

import sys
from typing import Final

from mlflow.exceptions import MlflowException

from fraud_detection.config import settings
from fraud_detection.models.registry import (
    ARTIFACT_PATH,
    ARTIFACT_SHA256_TAG,
    ARTIFACT_VERSION,
    PRODUCTION_ALIAS,
    REGISTERED_MODEL_NAME,
    promote_version,
)
from fraud_detection.models.tracking import file_sha256
from fraud_detection.tracking.mlflow_setup import TrackingNotConfiguredError, configure_mlflow

DEPLOYMENT_TAGS: Final[dict[str, str]] = {
    "deployment.platform": "render",
    "deployment.url": "https://fraud-detection-api-tv2r.onrender.com",
    "deployment.image": "docker.io/diegoballesteros/fraud-detection-api",
}
"""Where version 1 is deployed: the Render service, its public URL and the Docker Hub image."""


def main() -> int:
    """Promote and verify; 0 when the alias reads back the right version."""
    sys.stdout.reconfigure(encoding="utf-8")
    digest = file_sha256(ARTIFACT_PATH)
    print(f"artifact {ARTIFACT_PATH.relative_to(settings.ROOT_DIR).as_posix()} sha256 {digest}")
    if digest != settings.ARTIFACT_SHA256:
        print(f"expected {settings.ARTIFACT_SHA256} (ADR 0010): another artifact; stopping.")
        return 1

    try:
        target = configure_mlflow()
    except TrackingNotConfiguredError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"tracking URI: {target.tracking_uri}")
    print(f"model: {REGISTERED_MODEL_NAME}, version {ARTIFACT_VERSION}, alias {PRODUCTION_ALIAS!r}")

    try:
        promotion = promote_version(
            target=target,
            version=ARTIFACT_VERSION,
            artifact_sha256=settings.ARTIFACT_SHA256,
            tags=DEPLOYMENT_TAGS,
        )
    except MlflowException as error:
        print(
            f"the registry refused: {error.error_code}: {error.message}\n"
            "stopping without trying anything else (ROADMAP, section 5.8).",
            file=sys.stderr,
        )
        return 1
    except (ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    before = promotion.alias_before or "not set"
    print(
        f"alias {promotion.alias!r}: before {before}; "
        f"{'written' if promotion.alias_written else 'already there, not written'}"
    )
    written = ", ".join(promotion.tags_written) if promotion.tags_written else "none (all matched)"
    print(f"tags written: {written}")
    print(f"\nread back through models:/{REGISTERED_MODEL_NAME}@{promotion.alias}:")
    print(f"  version {promotion.version}, run {promotion.run_id}")
    print(f"  {ARTIFACT_SHA256_TAG} {promotion.tags[ARTIFACT_SHA256_TAG]}")
    for name in DEPLOYMENT_TAGS:
        print(f"  {name} {promotion.tags[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
