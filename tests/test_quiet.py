import pytest

from perfhound import bench
from perfhound.bench import BusyMachineError, Plan, ensure_quiet

M5 = {"perf_cores": 4, "logical_cpus": 10}


def test_refuses_when_busy(monkeypatch):
    monkeypatch.setattr(bench.os, "getloadavg", lambda: (21.0, 20.0, 19.0))
    with pytest.raises(BusyMachineError, match="load average 21.0 is above 4"):
        ensure_quiet(Plan(base_url="x", experiment="e"), M5)


def test_allows_when_quiet(monkeypatch):
    monkeypatch.setattr(bench.os, "getloadavg", lambda: (2.3, 3.0, 3.1))
    ensure_quiet(Plan(base_url="x", experiment="e"), M5)  # no error


def test_allow_busy_and_custom_limit(monkeypatch):
    monkeypatch.setattr(bench.os, "getloadavg", lambda: (6.0, 6.0, 6.0))
    ensure_quiet(Plan(base_url="x", experiment="e", allow_busy=True), M5)
    ensure_quiet(Plan(base_url="x", experiment="e", max_load=8), M5)
    with pytest.raises(BusyMachineError):
        ensure_quiet(Plan(base_url="x", experiment="e"), M5)
