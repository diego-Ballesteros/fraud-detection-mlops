"""Static tests of the provisioned Grafana dashboard, without Grafana.

What they pin:

1. Every metric a panel queries exists: in the catalog of ``serving/metrics.py`` (read from a
   registry ``create_metrics`` builds, never from a copied list) or among the standard process
   metrics of ``prometheus_client``'s ``ProcessCollector``. A renamed metric would leave a panel
   empty with no error anywhere.
2. Every panel has a description and a unit (rows hold no data and are exempt).
3. Every datasource the dashboard names is the one provisioned, by uid.

Each check runs first against a deliberately broken copy of the dashboard, so a clean pass on
the real file means the check can fail (docs/METHODOLOGY.md: every harness has a run that fails).
"""

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest
from prometheus_client import CollectorRegistry, ProcessCollector

from fraud_detection.config import settings
from fraud_detection.serving.metrics import create_metrics

DASHBOARD = settings.ROOT_DIR / "monitoring" / "grafana" / "dashboards" / "fraud-api.json"
DATASOURCE = (
    settings.ROOT_DIR / "monitoring" / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
)

PROCESS_METRICS = frozenset(
    {
        "process_cpu_seconds_total",
        "process_resident_memory_bytes",
        "process_virtual_memory_bytes",
        "process_start_time_seconds",
        "process_open_fds",
        "process_max_fds",
    }
)
"""What ``ProcessCollector`` exposes on Linux. On Windows it exposes nothing (it reads /proc), so
the test that checks this list against the collector runs where /proc exists: in CI and in the
image, not on a Windows workstation."""

SAMPLE_SUFFIXES = {
    "counter": ("_total", "_created"),
    "gauge": ("",),
    "histogram": ("_bucket", "_count", "_sum", "_created"),
}

# PromQL words that are not metric names: functions are told apart because they are followed by
# "(", and grouping clauses are removed with their label lists before the scan.
PROMQL_WORDS = frozenset({"and", "or", "unless", "bool", "offset", "inf", "nan"})
GROUPING = re.compile(r"\b(?:by|without|on|ignoring|group_left|group_right)\s*\([^)]*\)")
SELECTOR = re.compile(r"\{[^}]*\}")
RANGE = re.compile(r"\[[^\]]*\]")
STRING = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'")
IDENTIFIER = re.compile(r"[A-Za-z_:][A-Za-z0-9_:]*")
NUMBER = re.compile(r"\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b")


def metric_names(expr: str) -> set[str]:
    """The metric names a PromQL expression reads: identifiers not followed by ``(``."""
    text = STRING.sub(" ", expr)
    text = SELECTOR.sub(" ", text)
    text = RANGE.sub(" ", text)
    text = GROUPING.sub(" ", text)
    text = NUMBER.sub(" ", text)
    names = set()
    for match in IDENTIFIER.finditer(text):
        word = match.group()
        rest = text[match.end() :].lstrip()
        if rest.startswith("(") or word.lower() in PROMQL_WORDS:
            continue
        names.add(word)
    return names


def catalog_samples() -> set[str]:
    """Every sample name the API's registry can expose, derived from each family's type."""
    registry = create_metrics().registry
    names = set()
    for family in registry.collect():
        if family.name.startswith("process_"):
            continue  # ProcessCollector: checked against PROCESS_METRICS
        suffixes = SAMPLE_SUFFIXES[family.type]
        names |= {family.name + suffix for suffix in suffixes}
    return names


def load_dashboard() -> dict[str, Any]:
    return json.loads(DASHBOARD.read_text(encoding="utf-8"))


def data_panels(dashboard: dict[str, Any]) -> list[dict[str, Any]]:
    return [panel for panel in dashboard["panels"] if panel["type"] != "row"]


def unknown_metrics(dashboard: dict[str, Any], known: set[str]) -> list[str]:
    return sorted(
        f"panel {panel['id']}: {name}"
        for panel in data_panels(dashboard)
        for target in panel.get("targets", [])
        for name in metric_names(target["expr"])
        if name not in known
    )


def undocumented_panels(dashboard: dict[str, Any]) -> list[str]:
    problems = []
    for panel in data_panels(dashboard):
        if not str(panel.get("description", "")).strip():
            problems.append(f"panel {panel['id']}: no description")
        if not str(panel.get("fieldConfig", {}).get("defaults", {}).get("unit", "")).strip():
            problems.append(f"panel {panel['id']}: no unit")
    return problems


def datasource_uids(dashboard: dict[str, Any]) -> set[str]:
    uids = set()
    for panel in data_panels(dashboard):
        uids.add(panel["datasource"]["uid"])
        uids |= {target["datasource"]["uid"] for target in panel.get("targets", [])}
    return uids


def provisioned_uid() -> str:
    """The uid of the provisioned Prometheus datasource, read from its YAML file."""
    found = re.findall(r"^\s+uid:\s*(\S+)\s*$", DATASOURCE.read_text(encoding="utf-8"), re.M)
    assert len(found) == 1, f"Expected one datasource uid in {DATASOURCE}, found {found}"
    return found[0]


def test_the_parser_finds_metric_names_and_skips_the_rest() -> None:
    expr = (
        "histogram_quantile(0.95, sum by (le, method, path) (rate(http_request_duration_seconds_"
        'bucket{job="$job",path!="/metrics"}[$__rate_interval]))) / ignoring(job) '
        'sum(increase(prediction_feedback_total{outcome=~"tp|fn"}[5m]) > 0) or vector(0)'
    )
    assert metric_names(expr) == {
        "http_request_duration_seconds_bucket",
        "prediction_feedback_total",
    }


def test_the_catalog_is_read_from_the_registry() -> None:
    catalog = catalog_samples()
    assert {
        "prediction_requests_total",
        "prediction_feedback_total",
        "prediction_score_bucket",
        "http_requests_total",
        "model_info",
        "prediction_drift_expected_ratio",
    } <= catalog
    assert "prediction_requests" not in catalog  # the family name is not a sample


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="ProcessCollector reads /proc")
def test_the_process_metrics_are_what_the_collector_exposes() -> None:
    registry = CollectorRegistry()
    ProcessCollector(registry=registry)
    exposed = {sample.name for family in registry.collect() for sample in family.samples}
    assert exposed == PROCESS_METRICS


def test_every_queried_metric_exists() -> None:
    dashboard = load_dashboard()
    known = catalog_samples() | PROCESS_METRICS
    # Control: a made-up metric in a copy of the dashboard is caught.
    broken = copy.deepcopy(dashboard)
    data_panels(broken)[0]["targets"][0]["expr"] = 'rate(prediction_made_up_total{job="$job"}[5m])'
    assert unknown_metrics(broken, known) == [
        f"panel {data_panels(broken)[0]['id']}: prediction_made_up_total"
    ]
    assert unknown_metrics(dashboard, known) == []
    # The scan reaches the feedback panels: it is not passing on an empty set of names.
    queried = {
        name
        for panel in data_panels(dashboard)
        for target in panel.get("targets", [])
        for name in metric_names(target["expr"])
    }
    assert "prediction_feedback_total" in queried
    assert len(queried) >= 10


def test_every_panel_has_a_description_and_a_unit() -> None:
    dashboard = load_dashboard()
    # Control: a panel without description, and one without unit, are caught.
    broken = copy.deepcopy(dashboard)
    first, second = data_panels(broken)[:2]
    del first["description"]
    second["fieldConfig"]["defaults"]["unit"] = ""
    assert undocumented_panels(broken) == [
        f"panel {first['id']}: no description",
        f"panel {second['id']}: no unit",
    ]
    assert undocumented_panels(dashboard) == []


def test_every_datasource_is_the_provisioned_one() -> None:
    dashboard = load_dashboard()
    uid = provisioned_uid()
    # Control: a panel pointing at another uid is caught.
    broken = copy.deepcopy(dashboard)
    data_panels(broken)[0]["datasource"]["uid"] = "another-prometheus"
    assert datasource_uids(broken) == {uid, "another-prometheus"}
    assert datasource_uids(dashboard) == {uid}
