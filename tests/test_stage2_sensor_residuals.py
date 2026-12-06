"""Tests for Stage-2 self-relative sensor residual cutover (#79, #175)."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from anima_mcp.accessors import _sensor_residuals_for_sensing_from_shm
from anima_mcp.anima import (
    _SENSOR_RESIDUALS_UNSET,
    Anima,
    MoodMomentum,
    _extreme_diagnostic_bands,
    _reset_extreme_diagnostics,
    _sense_stability,
    _sense_warmth,
    apply_stage2_hardware_safety,
    sense_self,
    sense_self_with_memory,
)
from anima_mcp.config import NervousSystemCalibration
from anima_mcp.creature_runtime import CreatureRuntimeMixin
from anima_mcp.sensor_residuals import (
    AUTHORITY,
    SCHEMA_VERSION,
    STAGE2_AUTHORITY,
    STAGE2_MOVES_NO_GATE,
    SensorResidualTracker,
    _max_simultaneous_k_of_n,
    load_persisted_sensor_residuals,
)
from anima_mcp.sensors.base import SensorReadings


CAL = NervousSystemCalibration()


def _readings(**overrides) -> SensorReadings:
    defaults = dict(
        timestamp=datetime(2026, 11, 28, 12, 0, 0),
        cpu_temp_c=55.0,
        ambient_temp_c=27.0,
        humidity_pct=26.0,
        light_lux=120.0,
        pressure_hpa=822.0,
        cpu_percent=6.0,
        memory_percent=20.0,
        disk_percent=66.0,
        eeg_alpha_power=0.94,
        eeg_beta_power=0.06,
        eeg_gamma_power=0.20,
        eeg_delta_power=0.88,
        eeg_theta_power=0.02,
        throttled_now=False,
        undervoltage_now=False,
    )
    defaults.update(overrides)
    return SensorReadings(**defaults)


def _residual_snapshot(**channel_overrides) -> dict:
    base_channels = {
        "ambient_temp_c": {"status": "warm", "z": 0.0},
        "cpu_temp_c": {"status": "warm", "z": 0.0},
        "cpu_temp_above_ambient_c": {"status": "warm", "z": 0.0},
        "humidity_pct": {"status": "warm", "z": 0.0},
        "pressure_hpa": {"status": "warm", "z": 0.0},
        "external_light_lux": {"status": "warm", "z": 0.0},
        "memory_percent": {"status": "warm", "z": 0.0},
        "cpu_percent": {"status": "warm", "z": 0.0},
        "disk_percent": {"status": "warm", "z": 0.0},
        "eeg_delta_power": {"status": "warm", "z": 0.0},
        "eeg_theta_power": {"status": "warm", "z": 0.0},
    }
    base_channels.update(channel_overrides)
    return {
        "schema_version": SCHEMA_VERSION,
        "stage2_active": True,
        "authority": STAGE2_AUTHORITY,
        "moves_no_gate": STAGE2_MOVES_NO_GATE,
        "channels": base_channels,
        "composites": {},
    }


def test_max_simultaneous_k_of_n_exact_bounds():
    assert _max_simultaneous_k_of_n([302_400, 302_400, 302_400, 0, 0], 3) == 302_400
    assert _max_simultaneous_k_of_n([100, 100, 100, 50, 50], 3) == 133
    assert _max_simultaneous_k_of_n([306_800, 306_800, 300_000, 0, 0], 3) == 300_000
    assert _max_simultaneous_k_of_n([250_000, 250_000, 250_000, 250_000], 3) == 333_333


def test_default_shadow_mode_never_auto_latches_and_auto_mode_promotes_and_rolls_back(
    tmp_path: Path, monkeypatch
):
    # 1. Unset env defaults to "shadow": never latches even when numeric gates clear
    monkeypatch.delenv("ANIMA_SENSOR_RESIDUALS_MODE", raising=False)
    shadow_path = tmp_path / "sr_default_shadow.json"
    shadow_tracker = SensorResidualTracker(
        shadow_path, min_samples=5, window_samples=15, auto_load=False
    )
    for i in range(25):
        w = math.sin(i * 0.5)
        r = _readings(
            ambient_temp_c=26.0 + 2.0 * w,
            cpu_temp_c=54.0 + 1.0 * w,
            humidity_pct=25.0 + 4.0 * w,
            pressure_hpa=822.0 + 2.0 * math.cos(i * 0.4),
            memory_percent=20.0 + 1.5 * w,
            eeg_delta_power=None,  # even with delta absent, 3-of-4 Stage-2 stability channels warm
            eeg_theta_power=0.04 + 0.02 * abs(w),
        )
        snap = shadow_tracker.observe(r, external_light_lux=80.0, now=500.0 + i * 2.0)
        shadow_tracker.record_legacy_comparison(
            current_warmth=0.50 + 0.12 * w,
            current_stability=0.85 - 0.08 * abs(w),
            current_clarity=0.78,
        )
        assert shadow_tracker.stage2_active is False
        assert snap["stage2_latched"] is False
        assert snap["authority"] == AUTHORITY
        assert snap["moves_no_gate"] is True

    # 2. Explicit "auto" mode: stays shadow for ticks < 20, then latches on tick 20
    monkeypatch.setenv("ANIMA_SENSOR_RESIDUALS_MODE", "auto")
    path = tmp_path / "sr_stage2.json"
    tracker = SensorResidualTracker(
        path,
        min_samples=5,
        window_samples=15,
        auto_load=False,
    )

    for i in range(19):
        w = math.sin(i * 0.5)
        r = _readings(
            ambient_temp_c=26.0 + 2.0 * w,
            cpu_temp_c=54.0 + 1.0 * w,
            humidity_pct=25.0 + 4.0 * w,
            pressure_hpa=822.0 + 2.0 * math.cos(i * 0.4),
            memory_percent=20.0 + 1.5 * w,
            eeg_delta_power=None,  # proves 3-of-4 Stage-2 stability channels suffice without delta
            eeg_theta_power=0.04 + 0.02 * abs(w),
        )
        snap = tracker.observe(r, external_light_lux=80.0, now=1000.0 + i * 2.0)
        tracker.record_legacy_comparison(
            current_warmth=0.50 + 0.12 * w,
            current_stability=0.85 - 0.08 * abs(w),
            current_clarity=0.78,
        )
        assert tracker.stage2_active is False
        assert snap["stage2_active"] is False

    # Tick 20 clears observed_ticks >= 20 AND warm_ticks >= 15 with aligned correlations
    w = math.sin(19 * 0.5)
    r20 = _readings(
        ambient_temp_c=26.0 + 2.0 * w,
        cpu_temp_c=54.0 + 1.0 * w,
        humidity_pct=25.0 + 4.0 * w,
        pressure_hpa=822.0 + 2.0 * math.cos(19 * 0.4),
        memory_percent=20.0 + 1.5 * w,
        eeg_delta_power=None,
        eeg_theta_power=0.04 + 0.02 * abs(w),
    )
    tracker.observe(r20, external_light_lux=80.0, now=1040.0)
    tracker.record_legacy_comparison(
        current_warmth=0.50 + 0.12 * w,
        current_stability=0.85 - 0.08 * abs(w),
        current_clarity=0.78,
    )
    # Idempotency check: second record_legacy_comparison on same tick is ignored
    n_before = tracker.correlations["warmth_signed_z_vs_current_warmth"].n
    tracker.record_legacy_comparison(
        current_warmth=0.99,
        current_stability=0.01,
        current_clarity=0.10,
    )
    assert tracker.correlations["warmth_signed_z_vs_current_warmth"].n == n_before

    assert tracker.stage2_active is True
    # Promotion-tick SHM override reports legacy sensing used on tick 20 while exposing latch
    promo_shm = tracker.shm_snapshot(now=1040.0, active_override=False)
    assert promo_shm["stage2_latched"] is True
    assert promo_shm["stage2_active"] is False
    assert promo_shm["authority"] == AUTHORITY
    assert promo_shm["moves_no_gate"] is True

    # Next tick SHM snapshot publishes Stage-2 authority and 4-channel stability composite
    snap21 = tracker.shm_snapshot(now=1042.0)
    assert snap21["stage2_active"] is True
    assert snap21["authority"] == STAGE2_AUTHORITY
    assert snap21["moves_no_gate"] is False
    assert snap21["composites"]["stability"]["expected_contributors"] == 4
    assert snap21["composites"]["stability"]["excluded_channels"] == [
        "disk_percent",
        "eeg_delta_power",
    ]

    assert tracker.save(now=1042.0) is True
    detail = load_persisted_sensor_residuals(
        path, now=1044.0, min_samples=5, window_samples=15
    )
    assert detail["stage2_latched"] is True
    assert detail["stage2_active"] is True
    assert detail["mode"] == "auto"
    assert detail["authority"] == STAGE2_AUTHORITY

    # Broker rollback to "shadow": persisted snapshot reports inactive even if
    # the reading server process has ANIMA_SENSOR_RESIDUALS_MODE=auto
    monkeypatch.setenv("ANIMA_SENSOR_RESIDUALS_MODE", "shadow")
    assert tracker.stage2_active is False
    assert tracker.save(now=1046.0) is True

    monkeypatch.setenv("ANIMA_SENSOR_RESIDUALS_MODE", "auto")
    rolled_back_detail = load_persisted_sensor_residuals(
        path, now=1048.0, min_samples=5, window_samples=15
    )
    assert rolled_back_detail["mode"] == "shadow"
    assert rolled_back_detail["stage2_latched"] is True
    assert rolled_back_detail["stage2_active"] is False
    assert rolled_back_detail["authority"] == AUTHORITY
    assert rolled_back_detail["moves_no_gate"] is True


def test_stage2_warmth_tracks_ambient_not_cpu_and_enforces_safety_bounds():
    r = _readings()
    # Baseline z=0 -> centered at 0.500
    assert _sense_warmth(r, CAL, sensor_residuals=_residual_snapshot()) == 0.5

    # Warm room (+2.1σ ambient) with flat fan-regulated CPU (negative cpu_above_ambient z)
    # MUST read warm (~0.80), never canceling room temperature (#79)
    warm_room_flat_cpu = _residual_snapshot(
        ambient_temp_c={"status": "warm", "z": 2.1},
        cpu_temp_above_ambient_c={"status": "warm", "z": -1.5},
    )
    expected_warm_room = round(0.5 + 0.5 * math.tanh(2.1 / 3.0), 3)
    assert _sense_warmth(r, CAL, sensor_residuals=warm_room_flat_cpu) == expected_warm_room
    assert expected_warm_room >= 0.79

    # CPU-only load heat spike (ambient z=0, cpu_above_ambient z=+2.5) is de-aliased -> 0.500
    cpu_burst_only = _residual_snapshot(
        ambient_temp_c={"status": "warm", "z": 0.0},
        cpu_temp_above_ambient_c={"status": "warm", "z": 2.5},
    )
    assert _sense_warmth(r, CAL, sensor_residuals=cpu_burst_only) == 0.5

    # Missing/warming/None ambient residual fails toward neutral 0.5 (never CPU alias)
    assert _sense_warmth(r, CAL, sensor_residuals=None) == 0.5
    cold_start_snap = _residual_snapshot(
        ambient_temp_c={"status": "warming", "z": None},
    )
    assert _sense_warmth(r, CAL, sensor_residuals=cold_start_snap) == 0.5

    # Physical hardware safety bounds (#79 item 3) override adapted z=0 baselines
    hot_cpu = _readings(cpu_temp_c=82.0, ambient_temp_c=28.0)
    assert _sense_warmth(hot_cpu, CAL, sensor_residuals=_residual_snapshot()) >= 0.85

    hot_amb = _readings(cpu_temp_c=60.0, ambient_temp_c=46.0)
    assert _sense_warmth(hot_amb, CAL, sensor_residuals=_residual_snapshot()) >= 0.85

    freezing_amb = _readings(cpu_temp_c=35.0, ambient_temp_c=8.0)
    assert _sense_warmth(freezing_amb, CAL, sensor_residuals=_residual_snapshot()) <= 0.20


def test_stage2_stability_neutral_unknown_continuous_memory_ramp_and_no_delta():
    r = _readings()
    assert (
        _sense_stability(
            r, CAL, frozen_channel_count=0, sensor_residuals=_residual_snapshot()
        )
        == 1.0
    )

    # Huge eeg_delta_power z-spike does NOT move stability (#175)
    delta_spike = _residual_snapshot(eeg_delta_power={"status": "warm", "z": 12.0})
    assert (
        _sense_stability(
            r, CAL, frozen_channel_count=0, sensor_residuals=delta_spike
        )
        == 1.0
    )

    # I/O-wait eeg_theta_power z=3.0 moves the 0.10 neural slice to full instability -> 0.900
    theta_spike = _residual_snapshot(eeg_theta_power={"status": "warm", "z": 3.0})
    assert (
        _sense_stability(
            r, CAL, frozen_channel_count=0, sensor_residuals=theta_spike
        )
        == 0.9
    )

    # Non-warm / None residuals score 0.5 neutral uncertainty without double-counting missing_sensors
    assert (
        _sense_stability(r, CAL, frozen_channel_count=0, sensor_residuals=None)
        == 0.6
    )
    # One frozen physical channel (pressure_hpa) counts once in missing_sensors (0.04)
    # plus 0.5 neutral uncertainty on its 0.15 residual weight (0.075) -> 0.885
    one_frozen = _residual_snapshot(pressure_hpa={"status": "frozen", "z": None})
    assert (
        _sense_stability(r, CAL, frozen_channel_count=1, sensor_residuals=one_frozen)
        == 0.885
    )

    # Continuous memory safety ramp: 0.0 at 85%, 0.5 at 90%, 1.0 at >=95%
    assert (
        _sense_stability(
            _readings(memory_percent=85.0),
            CAL,
            frozen_channel_count=0,
            sensor_residuals=_residual_snapshot(),
        )
        == 1.0
    )
    assert (
        _sense_stability(
            _readings(memory_percent=90.0),
            CAL,
            frozen_channel_count=0,
            sensor_residuals=_residual_snapshot(),
        )
        == 0.85  # 0.30 * 0.5 = 0.15 instability
    )
    assert (
        _sense_stability(
            _readings(memory_percent=95.0),
            CAL,
            frozen_channel_count=0,
            sensor_residuals=_residual_snapshot(),
        )
        == 0.7  # 0.30 * 1.0 = 0.30 instability
    )

    # Active kernel undervoltage / throttling caps stability <= 0.25
    throttled = _readings(throttled_now=True)
    assert (
        _sense_stability(
            throttled, CAL, frozen_channel_count=0, sensor_residuals=_residual_snapshot()
        )
        == 0.25
    )


def test_broker_post_smoothing_enforces_acute_hardware_bounds_on_first_fault_tick():
    import time as _time

    class _Harness(CreatureRuntimeMixin):
        def consume_social_boost(self, _inner_life):
            return False

    harness = _Harness()
    mm = MoodMomentum()
    inner = SimpleNamespace(
        update=lambda raw_a, sm_a, elapsed_seconds=2.0: SimpleNamespace(to_dict=lambda: {}),
        get_pending_events=lambda: [],
        get_active_requests=lambda: [],
        ack_request=lambda dim, ts: None,
    )
    normal_r = _readings()
    # Seed smoother at calm baseline (warmth=0.50, stability=0.90)
    mm.smooth(Anima(0.50, 0.75, 0.90, 0.80, normal_r), elapsed_seconds=2.0)

    fault_r = _readings(cpu_temp_c=82.0, throttled_now=True)
    anima, _, _, body_proj, _ = harness.update_body_anima_and_inner_life(
        fault_r,
        None,
        50.0,
        mm,
        inner,
        _time.monotonic() - 2.0,
        sensor_residuals=_residual_snapshot(),
    )
    assert anima.warmth >= 0.85
    assert anima.stability <= 0.25
    assert body_proj.to_dict()["S"] >= 0.75

    # Helper is a no-op when no hardware bound is breached
    calm = Anima(0.50, 0.75, 0.90, 0.80, normal_r)
    assert apply_stage2_hardware_safety(calm, normal_r) is calm


def test_shm_sensing_forwarding_and_extreme_diagnostics_isolation():
    r = _readings(ambient_temp_c=31.0, cpu_temp_c=58.0, humidity_pct=45.0)
    snap = _residual_snapshot()
    assert _sensor_residuals_for_sensing_from_shm(None) is _SENSOR_RESIDUALS_UNSET
    assert (
        _sensor_residuals_for_sensing_from_shm(
            {"sensor_residuals": {"stage2_active": False, "authority": AUTHORITY, "moves_no_gate": True}}
        )
        is _SENSOR_RESIDUALS_UNSET
    )
    assert (
        _sensor_residuals_for_sensing_from_shm(
            {"sensor_residuals": {"stage2_active": True, "authority": "spoof", "moves_no_gate": False}}
        )
        is _SENSOR_RESIDUALS_UNSET
    )
    assert _sensor_residuals_for_sensing_from_shm({"sensor_residuals": snap}) is snap
    assert (
        _sensor_residuals_for_sensing_from_shm(
            {"sensor_residuals": None, "sensor_residuals_stage2_active": True}
        )
        is None
    )

    mem_stage2 = sense_self_with_memory(
        r,
        calibration=CAL,
        enable_exploration=False,
        prediction_accuracy=0.8,
        external_light_lux=50.0,
        sensor_residuals=snap,
    )
    assert mem_stage2.warmth == 0.5
    assert mem_stage2.stability == 1.0

    # Stage-2 extreme diagnostic edge state (>0.95 stability) is not cleared
    # when computing legacy _sense_warmth/_sense_stability for correlation tracking
    _reset_extreme_diagnostics()
    extreme_stage2 = sense_self(
        r,
        calibration=CAL,
        prediction_accuracy=0.8,
        external_light_lux=50.0,
        sensor_residuals=snap,
    )
    assert extreme_stage2.stability == 1.0
    assert _extreme_diagnostic_bands.get("stability") == "high"
    _ = _sense_warmth(r, CAL)
    _ = _sense_stability(r, CAL, frozen_channel_count=0)
    assert _extreme_diagnostic_bands.get("stability") == "high"
    _reset_extreme_diagnostics()


@pytest.mark.asyncio
async def test_diagnostics_accepts_genuine_stage2_and_rejects_spoof():
    from anima_mcp.handlers.display_ops import handle_diagnostics

    sensors = SimpleNamespace(is_pi=lambda: False, available_sensors=lambda: ["mock"])
    fresh_ts = datetime.now().isoformat()
    stage2_shm = SimpleNamespace(
        read=lambda: {
            "timestamp": fresh_ts,
            "sensor_residuals": {
                "schema_version": SCHEMA_VERSION,
                "stage2_active": True,
                "authority": STAGE2_AUTHORITY,
                "moves_no_gate": False,
                "observed_ticks": 350_000,
                "channels": {},
                "composites": {},
            },
        }
    )
    with patch("anima_mcp.accessors._get_leds", return_value=None), \
         patch("anima_mcp.accessors._get_display", return_value=None), \
         patch("anima_mcp.accessors._get_display_update_task", return_value=None), \
         patch("anima_mcp.accessors._get_sensors", return_value=sensors), \
         patch("anima_mcp.accessors._get_shm_client", return_value=stage2_shm):
        out = json.loads((await handle_diagnostics({}))[0].text)

    assert out["sensor_residuals"]["available"] is True
    assert out["sensor_residuals"]["stage2_active"] is True
    assert out["sensor_residuals"]["authority"] == STAGE2_AUTHORITY
    assert out["sensor_residuals"]["moves_no_gate"] is False

    # Spoofed authority or moves_no_gate=True must fall back to shadow_observation_only
    for bad_sr in (
        {"schema_version": SCHEMA_VERSION, "stage2_active": True, "authority": "spoofed", "moves_no_gate": False},
        {"schema_version": SCHEMA_VERSION, "stage2_active": True, "authority": STAGE2_AUTHORITY, "moves_no_gate": True},
    ):
        spoof_shm = SimpleNamespace(
            read=lambda payload=bad_sr: {"timestamp": fresh_ts, "sensor_residuals": payload}
        )
        with patch("anima_mcp.accessors._get_leds", return_value=None), \
             patch("anima_mcp.accessors._get_display", return_value=None), \
             patch("anima_mcp.accessors._get_display_update_task", return_value=None), \
             patch("anima_mcp.accessors._get_sensors", return_value=sensors), \
             patch("anima_mcp.accessors._get_shm_client", return_value=spoof_shm):
            spoof_out = json.loads((await handle_diagnostics({}))[0].text)
        assert spoof_out["sensor_residuals"]["stage2_active"] is False
        assert spoof_out["sensor_residuals"]["authority"] == AUTHORITY
        assert spoof_out["sensor_residuals"]["moves_no_gate"] is True
