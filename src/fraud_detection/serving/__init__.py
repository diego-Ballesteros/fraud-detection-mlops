"""The REST API that serves the artifact (ADR 0014).

Nothing in this package imports mlflow, shap, optuna, evidently or matplotlib: the image
installs only the base dependencies and the ``api`` group (ADR 0015), and a test imports the
app in a fresh interpreter and fails if any of them is loaded.
"""
