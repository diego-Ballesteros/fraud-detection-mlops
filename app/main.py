"""Entry point of the API: ``uvicorn app.main:app``.

The logic lives in ``fraud_detection.serving`` (ADR 0014, D7); this module only mounts it.
"""

from fraud_detection.serving.app import create_app

app = create_app()
