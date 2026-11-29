"""Neural-band fallbacks in the sense functions (#175).

``get_computational_neural_state`` is a stateful singleton: every call appends
to its CPU/temperature history and advances its EMA and dt clock. The legacy
neural terms in warmth, clarity and presence carry weight 0.0 by default
(de-aliased from CPU%, #173/#175), yet each still called it whenever the
readings lacked the bands, so a term that contributed nothing could move the
next real delta/theta/gamma and could raise out of ``sense_self``. Stability's
neural term (weight 0.1) re-derived missing theta/delta from the same
singleton, which in the broker is the source whose failure left them None.

On the live path (bands always present; the residual tracker reports
valid_fraction 1.0 for theta/delta over 200k ticks) none of this runs, so no
live value moves. These tests pin the degraded path.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import anima_mcp.anima as anima_mod
from anima_mcp.anima import (
    _sense_clarity,
    _sense_presence,
    _sense_stability,
    _sense_warmth,
)
from anima_mcp.computational_neural import ComputationalNeuralState
from anima_mcp.config import NervousSystemCalibration
from anima_mcp.sensors.base import SensorReadings


CAL = NervousSystemCalibration()


def _physical(**bands) -> SensorReadings:
    return SensorReadings(
        timestamp=1_000_000.0,
        cpu_temp_c=55.0,
        ambient_temp_c=26.0,
        humidity_pct=30.0,
        light_lux=100.0,
        pressure_hpa=820.0,
        cpu_percent=10.0,
        memory_percent=20.0,
        disk_percent=60.0,
        **bands,
    )


@pytest.fixture
def singleton_forbidden(monkeypatch):
    calls = []

    def _boom(*args, **kwargs):
        calls.append((args, kwargs))
        raise RuntimeError("computational neural source unavailable")

    monkeypatch.setattr(anima_mod, "get_computational_neural_state", _boom)
    return calls


def _clarity(readings, cal=CAL, attribution=None):
    return _sense_clarity(
        readings,
        cal,
        0.8,
        frozen_channel_count=0,
        external_light_lux=100.0,
        attribution=attribution,
    )


def test_zero_weight_terms_do_not_sample_the_singleton(singleton_forbidden):
    """No bands, default weights: warmth/clarity/presence must not call the
    singleton (it would raise here) and must equal the banded values, since
    their neural terms carry weight 0.0."""
    bare = _physical()
    banded = _physical(
        eeg_alpha_power=0.9, eeg_beta_power=0.1, eeg_gamma_power=0.7,
        eeg_theta_power=0.02, eeg_delta_power=0.9,
    )
    assert _sense_warmth(bare, CAL) == _sense_warmth(banded, CAL)
    assert _clarity(bare) == _clarity(banded)
    assert _sense_presence(bare, CAL) == _sense_presence(banded, CAL)
    assert singleton_forbidden == []


def test_clarity_attribution_still_names_the_unsampled_alpha_term(
    singleton_forbidden,
):
    attribution: dict = {}
    value = _clarity(_physical(), attribution=attribution)
    alpha = attribution["components"]["computational_alpha"]
    assert alpha["available"] is False
    assert alpha["source"] == "zero_weight_not_sampled"
    assert alpha["contribution"] == 0.0
    total = sum(c["contribution"] for c in attribution["components"].values())
    assert total == pytest.approx(value, abs=0.002)


def test_stability_reads_absent_theta_delta_as_full_uncertainty(
    singleton_forbidden,
):
    """Absent theta/delta are unknown, not re-derived: the neural term reads
    at full instability (groundedness 0), the missing-sensors convention."""
    absent = _sense_stability(_physical(), CAL, frozen_channel_count=0)
    zero_grounded = _sense_stability(
        _physical(eeg_theta_power=0.0, eeg_delta_power=0.0), CAL, frozen_channel_count=0
    )
    live_like = _sense_stability(
        _physical(eeg_theta_power=0.02, eeg_delta_power=0.89), CAL, frozen_channel_count=0
    )
    assert singleton_forbidden == []
    assert absent == zero_grounded
    # Fails toward unknown, never toward healthy (CLAUDE.md invariant 2).
    assert absent < live_like


def test_stability_banded_path_is_unchanged():
    """The live formula: 1 - weighted mean instability, neural term
    (1 - (theta+delta)/2) at weight 0.1. Hand-computed for one reading."""
    r = _physical(eeg_theta_power=0.02, eeg_delta_power=0.89)
    w = CAL.stability_weights
    humidity = min(1, abs(30.0 - CAL.humidity_ideal) / max(1, CAL.humidity_ideal))
    pressure = min(1, abs(820.0 - CAL.pressure_ideal) / 20.0)
    instability = (
        humidity * w["humidity_dev"]
        + 0.20 * w["memory"]
        + 0.0 * w["missing_sensors"]
        + pressure * w["pressure_dev"]
        + (1 - (0.02 + 0.89) / 2) * w["neural"]
    )
    expected = round(1 - instability / sum(w.values()), 3)
    assert _sense_stability(r, CAL, frozen_channel_count=0) == expected


def test_nonzero_override_keeps_the_fallback(monkeypatch):
    """A calibration that deliberately re-weights the neural presence term
    still gets the old fallback; only zero-weight terms stop sampling."""
    stub = ComputationalNeuralState(
        delta=0.9, theta=0.0, alpha=0.9, beta=0.1, gamma=1.0
    )
    calls = []

    def _stub(*args, **kwargs):
        calls.append(kwargs)
        return stub

    monkeypatch.setattr(anima_mod, "get_computational_neural_state", _stub)
    weighted = NervousSystemCalibration(
        presence_weights={"disk": 0.3, "memory": 0.3, "cpu": 0.2, "neural": 0.2}
    )
    with_fallback = _sense_presence(_physical(), weighted)
    banded = _sense_presence(_physical(eeg_gamma_power=1.0), weighted)
    assert calls, "non-zero neural weight should still consult the fallback"
    assert with_fallback == banded


def test_stability_retains_present_half_when_only_one_band_is_missing(
    singleton_forbidden,
):
    """When only theta or only delta is missing, penalize the missing half at
    groundedness 0 while retaining the observed half without calling the singleton."""
    delta_only = _sense_stability(
        _physical(eeg_delta_power=1.0, eeg_theta_power=None),
        CAL,
        frozen_channel_count=0,
    )
    delta_with_zero_theta = _sense_stability(
        _physical(eeg_delta_power=1.0, eeg_theta_power=0.0),
        CAL,
        frozen_channel_count=0,
    )
    both_missing = _sense_stability(_physical(), CAL, frozen_channel_count=0)
    assert singleton_forbidden == []
    assert delta_only == delta_with_zero_theta
    assert delta_only > both_missing


def test_nonzero_override_without_cpu_percent_fails_toward_unknown(
    singleton_forbidden,
):
    """If both bands and cpu_percent are missing under a positive neural weight,
    do not fabricate idle cpu_percent=0 (which would report alpha=1.0 / gamma=0.0)."""
    no_cpu = SensorReadings(
        timestamp=1_000_000.0,
        cpu_temp_c=55.0,
        ambient_temp_c=26.0,
        humidity_pct=30.0,
        light_lux=100.0,
        pressure_hpa=820.0,
        cpu_percent=None,
        memory_percent=20.0,
        disk_percent=60.0,
    )
    clarity_cal = NervousSystemCalibration(
        clarity_weights={
            "prediction_accuracy": 0.0,
            "neural": 1.0,
            "sensor_coverage": 0.0,
            "world_light": 0.0,
        }
    )
    attribution: dict = {}
    val = _sense_clarity(
        no_cpu,
        clarity_cal,
        prediction_accuracy=None,
        frozen_channel_count=0,
        external_light_lux=None,
        attribution=attribution,
    )
    # Neutral 0.5 when no available components remain, never fabricated 1.0
    assert val == 0.5
    alpha = attribution["components"]["computational_alpha"]
    assert alpha["available"] is False
    assert alpha["source"] == "computational_alpha_unavailable"
    assert alpha["configured_weight"] == 1.0

    presence_cal = NervousSystemCalibration(
        presence_weights={"disk": 0.3, "memory": 0.3, "cpu": 0.2, "neural": 0.2}
    )
    pres_missing_cpu = _sense_presence(no_cpu, presence_cal)
    pres_idle_gamma = _sense_presence(
        SensorReadings(**{**no_cpu.__dict__, "eeg_gamma_power": 0.0}),
        presence_cal,
    )
    assert pres_missing_cpu < pres_idle_gamma
    assert singleton_forbidden == []


def test_negative_component_weights_rejected_and_clamped(singleton_forbidden):
    """Negative component weights fail calibration validation and clamp to 0.0
    so missing vs present bands cannot flip sign or denominator."""
    bad = NervousSystemCalibration(
        presence_weights={"disk": 0.4, "memory": 0.4, "cpu": 0.3, "neural": -0.1}
    )
    valid, err = bad.validate()
    assert valid is False
    assert err is not None and "presence_weights" in err

    bare = _physical()
    banded = _physical(eeg_gamma_power=0.8)
    assert _sense_presence(bare, bad) == _sense_presence(banded, bad)
    assert singleton_forbidden == []


def test_out_of_domain_bands_and_invalid_cpu_fail_toward_unknown(singleton_forbidden):
    """Out-of-domain band values (>1 or <0), invalid cpu_percent (<0 or >100),
    and huge int overflows must be treated as unavailable rather than clamped to 1.0."""
    # Out-of-domain theta/delta=255 must NOT clamp to 1.0 perfect stability
    corrupt_high = _sense_stability(
        _physical(eeg_theta_power=255.0, eeg_delta_power=255.0),
        CAL,
        frozen_channel_count=0,
    )
    absent = _sense_stability(_physical(), CAL, frozen_channel_count=0)
    assert corrupt_high == absent

    # Oversized integer band does not raise OverflowError even at weight 0
    huge_int = _physical(eeg_alpha_power=10**400, eeg_theta_power=10**400)
    assert _clarity(huge_int) == _clarity(_physical())
    assert _sense_stability(huge_int, CAL, frozen_channel_count=0) == absent

    # Invalid cpu_percent=-1 under positive clarity neural override does not call singleton
    bad_cpu = _physical()
    bad_cpu.cpu_percent = -1.0
    clarity_cal = NervousSystemCalibration(
        clarity_weights={
            "prediction_accuracy": 0.0,
            "neural": 1.0,
            "sensor_coverage": 0.0,
            "world_light": 0.0,
        }
    )
    attr: dict = {}
    assert (
        _sense_clarity(
            bad_cpu,
            clarity_cal,
            prediction_accuracy=None,
            frozen_channel_count=0,
            external_light_lux=None,
            attribution=attr,
        )
        == 0.5
    )
    assert attr["components"]["computational_alpha"]["source"] == "computational_alpha_unavailable"

    # Oversized component weight fails validate() cleanly without OverflowError
    overflow_cal = NervousSystemCalibration(
        presence_weights={"disk": 0.4, "memory": 0.3, "cpu": 0.3, "neural": 10**400}
    )
    valid, err = overflow_cal.validate()
    assert valid is False
    assert err is not None
    assert singleton_forbidden == []


def test_sense_self_samples_fallback_at_most_once_per_tick(monkeypatch):
    """When warmth, clarity, and presence all carry positive neural overrides on
    an unbanded reading, sense_self() samples the stateful singleton only once."""
    from anima_mcp.anima import sense_self

    stub = ComputationalNeuralState(
        delta=0.9, theta=0.0, alpha=0.9, beta=0.1, gamma=0.4
    )
    calls = []

    def _stub(*args, **kwargs):
        calls.append(kwargs)
        return stub

    monkeypatch.setattr(anima_mod, "get_computational_neural_state", _stub)
    cal = NervousSystemCalibration(
        warmth_weights={"cpu_temp": 0.4, "ambient_temp": 0.4, "neural": 0.2},
        clarity_weights={
            "prediction_accuracy": 0.5,
            "neural": 0.2,
            "sensor_coverage": 0.15,
            "world_light": 0.15,
        },
        presence_weights={"disk": 0.3, "memory": 0.3, "cpu": 0.2, "neural": 0.2},
    )
    sense_self(_physical(), calibration=cal, prediction_accuracy=0.8, external_light_lux=100.0)
    assert len(calls) == 1


def test_config_load_sanitizes_negative_weight_without_wiping_learned_state(tmp_path):
    """Loading a stored config with a legacy negative component weight clamps
    only that weight and preserves learned ideals and drawing_thresholds."""
    import json
    from anima_mcp.config import AnimaConfig, ConfigManager

    cfg_path = tmp_path / "anima_config.json"
    raw = AnimaConfig().to_dict()
    raw["nervous_system"]["humidity_ideal"] = 27.5
    raw["nervous_system"]["drawing_thresholds"] = {"CURIOSITY_PIVOT_resonance": 0.4361}
    raw["nervous_system"]["presence_weights"] = {
        "disk": 0.4,
        "memory": 0.4,
        "cpu": 0.3,
        "neural": -0.1,
    }
    cfg_path.write_text(json.dumps(raw))

    loaded = ConfigManager(cfg_path).load(force_reload=True)
    assert loaded.nervous_system.humidity_ideal == 27.5
    assert loaded.nervous_system.drawing_thresholds["CURIOSITY_PIVOT_resonance"] == 0.4361
    assert loaded.nervous_system.presence_weights["neural"] == 0.0
    valid, err = loaded.validate()
    assert valid is True, err


