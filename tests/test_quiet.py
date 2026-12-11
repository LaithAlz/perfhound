import pytest

from perfhound import bench
from perfhound.bench import BusyMachineError, Plan, ensure_quiet

M5 = {"perf_cores": 4, "logical_cpus": 10}
PLUGGED_IN = {"power_source": "AC Power", "low_power_mode": False}


def test_refuses_when_busy(monkeypatch):
    monkeypatch.setattr(bench.os, "getloadavg", lambda: (21.0, 20.0, 19.0))
    with pytest.raises(BusyMachineError, match="load average 21.0 is above 4"):
        ensure_quiet(Plan(base_url="x", experiment="e"), M5, PLUGGED_IN)


def test_allows_when_quiet(monkeypatch):
    monkeypatch.setattr(bench.os, "getloadavg", lambda: (2.3, 3.0, 3.1))
    ensure_quiet(Plan(base_url="x", experiment="e"), M5, PLUGGED_IN)  # no error


def test_allow_busy_and_custom_limit(monkeypatch):
    monkeypatch.setattr(bench.os, "getloadavg", lambda: (6.0, 6.0, 6.0))
    ensure_quiet(Plan(base_url="x", experiment="e", allow_busy=True), M5, PLUGGED_IN)
    ensure_quiet(Plan(base_url="x", experiment="e", max_load=8), M5, PLUGGED_IN)
    with pytest.raises(BusyMachineError):
        ensure_quiet(Plan(base_url="x", experiment="e"), M5, PLUGGED_IN)


def test_refuses_on_battery_and_low_power(monkeypatch):
    monkeypatch.setattr(bench.os, "getloadavg", lambda: (2.0, 2.0, 2.0))
    on_battery = {"power_source": "Battery Power", "low_power_mode": True}
    with pytest.raises(BusyMachineError) as e:
        ensure_quiet(Plan(base_url="x", experiment="e"), M5, on_battery)
    assert "battery" in str(e.value) and "Low Power Mode" in str(e.value)  # both reported at once
    ensure_quiet(Plan(base_url="x", experiment="e", allow_battery=True, allow_low_power=True), M5, on_battery)
    with pytest.raises(BusyMachineError, match="Low Power Mode"):
        ensure_quiet(Plan(base_url="x", experiment="e", allow_battery=True), M5, on_battery)
