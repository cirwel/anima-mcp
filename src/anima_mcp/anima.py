"""
Anima - The creature's self-sense, grounded in physics.

Not abstract metrics. Felt states derived from actual measurements.

- warmth: thermal + computational energy
- clarity: sensor quality, awareness
- stability: environmental consistency
- presence: resource availability

The creature knows "I feel warm" not "E=0.4"
"""

import math
from copy import copy, deepcopy
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, TYPE_CHECKING
from .sensors.base import SensorReadings
from .config import get_calibration, NervousSystemCalibration
from .computational_neural import get_computational_neural_state

if TYPE_CHECKING:
    from .memory import Anticipation


_PREDICTION_ACCURACY_UNSET = object()
_EXTERNAL_LIGHT_UNSET = object()
_SENSOR_RESIDUALS_UNSET = object()
CLARITY_ATTRIBUTION_SCHEMA = "anima.clarity_attribution.v1"

# Absolute physical hardware safety thresholds (#79 item 3) — protect against
# sustained hardware/environmental danger that a self-relative baseline would
# otherwise slowly normalize over its 7-day window.
_CPU_THERMAL_THROTTLE_C = 80.0
_AMBIENT_TEMP_STRESS_MAX_C = 45.0
_AMBIENT_TEMP_STRESS_MIN_C = 10.0
_WARMTH_SAFETY_OVERHEAT_FLOOR = 0.85
_WARMTH_SAFETY_COLD_CEILING = 0.20
_MEMORY_SAFETY_START_PCT = 85.0
_MEMORY_SAFETY_FULL_PCT = 95.0
_STABILITY_THROTTLED_CAP = 0.25
_RESIDUAL_Z_SATURATION = 3.0
_WARMTH_TANH_Z_SCALE = 3.0

# Emit an extreme-state diagnostic only when a dimension crosses a band.  The
# old per-sample print turned a persistent, inspectable state into hundreds of
# identical log lines and obscured actual failures.
_extreme_diagnostic_bands: Dict[str, str] = {}


def _emit_extreme_diagnostic(name: str, value: float) -> None:
    band = "high" if value > 0.95 else "low" if value < 0.05 else None
    previous = _extreme_diagnostic_bands.get(name)
    if band is None:
        _extreme_diagnostic_bands.pop(name, None)
        return
    if band == previous:
        return
    _extreme_diagnostic_bands[name] = band
    import sys
    print(
        f"[Anima] NOTICE: {name}={value:.2f} entered the {band} diagnostic band",
        file=sys.stderr,
        flush=True,
    )


def _reset_extreme_diagnostics() -> None:
    """Clear process-local diagnostic edge state (tests and deliberate reset)."""
    _extreme_diagnostic_bands.clear()


def _get_prediction_accuracy() -> Optional[float]:
    """
    Get prediction accuracy from adaptive model (0-1 scale).

    Returns 1 - normalized_mean_error, where lower error = higher clarity.
    Returns None if not enough data yet.
    """
    try:
        from .adaptive_prediction import get_adaptive_prediction_model
        model = get_adaptive_prediction_model()
        stats = model.get_accuracy_stats()

        if stats.get("insufficient_data"):
            return None

        mean_error = stats.get("overall_mean_error", 0.5)
        # Normalize: anima values are 0-1, so max realistic error is ~1.0
        # Clamp to reasonable range and invert (low error = high accuracy)
        normalized_error = min(1.0, mean_error)
        return 1.0 - normalized_error
    except Exception:
        return None


def _resolve_prediction_accuracy(value: Any) -> Optional[float]:
    """Use process-local prediction state only when no owner value was supplied."""
    if value is _PREDICTION_ACCURACY_UNSET:
        return _get_prediction_accuracy()
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return max(0.0, min(1.0, numeric))


@dataclass
class Anima:
    """The creature's felt sense of self."""

    warmth: float    # How warm/energetic [0, 1]
    clarity: float   # How clear the senses [0, 1]
    stability: float # How stable/ordered [0, 1] (inverse of entropy)
    presence: float  # How much capacity [0, 1] (inverse of void)

    # Source readings for transparency
    readings: SensorReadings

    # Anticipation from memory (optional)
    anticipation: Optional[dict] = None  # Contains anticipated values and confidence
    is_anticipating: bool = False  # True if current state was influenced by memory
    clarity_attribution: Optional[dict] = None

    def to_dict(self) -> dict:
        data = {
            "warmth": self.warmth,
            "clarity": self.clarity,
            "stability": self.stability,
            "presence": self.presence,
            "feeling": self.feeling(),
            "readings": self.readings.to_dict(),
        }
        if self.clarity_attribution is not None:
            data["clarity_attribution"] = deepcopy(self.clarity_attribution)
        return data

    def feeling(self) -> dict:
        """How the creature feels right now."""
        return {
            "warmth": _warmth_feeling(self.warmth),
            "clarity": _clarity_feeling(self.clarity),
            "stability": _stability_feeling(self.stability),
            "presence": _presence_feeling(self.presence),
            "mood": _overall_mood(self.warmth, self.clarity, self.stability, self.presence, self.readings),
        }


class MoodMomentum:
    """Temporal inertia for anima dimensions. State lingers.

    Broader damping stack (temperament, drives, neural EMAs): see CLAUDE.md
    "Identity, Continuity, and Control".
    """

    ALPHA = {
        "warmth": 0.08,
        "clarity": 0.15,
        "stability": 0.08,
        "presence": 0.25,
    }

    def __init__(self):
        self._prev = None

    def smooth(self, anima: Anima, elapsed_seconds: float = 2.0) -> Anima:
        if self._prev is None:
            self._prev = {
                "warmth": anima.warmth, "clarity": anima.clarity,
                "stability": anima.stability, "presence": anima.presence,
            }
            return anima

        try:
            elapsed_seconds = float(elapsed_seconds)
        except (TypeError, ValueError):
            elapsed_seconds = 2.0
        if not math.isfinite(elapsed_seconds):
            elapsed_seconds = 2.0
        elapsed_seconds = max(0.0, min(60.0, elapsed_seconds))
        tick_scale = elapsed_seconds / 2.0

        smoothed = {}
        for dim in ("warmth", "clarity", "stability", "presence"):
            raw = getattr(anima, dim)
            base_alpha = self.ALPHA[dim]
            alpha = 1.0 - (1.0 - base_alpha) ** tick_scale
            smoothed[dim] = alpha * raw + (1 - alpha) * self._prev[dim]
            self._prev[dim] = smoothed[dim]

        published = {
            dimension: round(value, 3)
            for dimension, value in smoothed.items()
        }
        clarity_attribution = deepcopy(anima.clarity_attribution)
        if clarity_attribution is not None:
            clarity_attribution["raw_value"] = anima.clarity
            clarity_attribution["published_value"] = published["clarity"]
            clarity_attribution["temporal_filter"] = {
                "kind": "elapsed_time_ema",
                "reference_interval_seconds": 2.0,
                "base_alpha": self.ALPHA["clarity"],
                "elapsed_seconds": round(elapsed_seconds, 6),
                "effective_alpha": round(
                    1.0 - (1.0 - self.ALPHA["clarity"]) ** tick_scale,
                    6,
                ),
            }

        return Anima(
            warmth=published["warmth"],
            clarity=published["clarity"],
            stability=published["stability"],
            presence=published["presence"],
            readings=anima.readings,
            anticipation=anima.anticipation,
            is_anticipating=anima.is_anticipating,
            clarity_attribution=clarity_attribution,
        )


def _apply_drift_to_calibration(
    cal: NervousSystemCalibration,
    drift_midpoints: Dict[str, float],
) -> NervousSystemCalibration:
    """
    Create a modified calibration with drifted midpoints.

    When Lumen's experience shifts what "normal" means, the calibration
    ranges shift accordingly. A warmth midpoint that drifted from 0.5 to
    0.55 shifts temperature ranges by the same fraction of their span.
    """
    drifted = copy(cal)

    # Warmth drift: shift temperature ranges
    warmth_offset = drift_midpoints.get("warmth", 0.5) - 0.5
    if abs(warmth_offset) > 0.001:
        temp_range = cal.ambient_temp_max - cal.ambient_temp_min
        shift = warmth_offset * temp_range
        drifted.ambient_temp_min += shift
        drifted.ambient_temp_max += shift
        cpu_range = cal.cpu_temp_max - cal.cpu_temp_min
        cpu_shift = warmth_offset * cpu_range
        drifted.cpu_temp_min += cpu_shift
        drifted.cpu_temp_max += cpu_shift

    return drifted


def sense_self(
    readings: SensorReadings,
    calibration: Optional[NervousSystemCalibration] = None,
    drift_midpoints: Optional[Dict[str, float]] = None,
    salience_weights: Optional[Dict[str, float]] = None,
    prediction_accuracy: Any = _PREDICTION_ACCURACY_UNSET,
    external_light_lux: Any = _EXTERNAL_LIGHT_UNSET,
    sensor_residuals: Any = _SENSOR_RESIDUALS_UNSET,
    *,
    neural_fallback: Any = None,
) -> Anima:
    """
    The creature senses itself.

    Proprioception grounded in physical measurements.

    Args:
        readings: Sensor readings
        calibration: Nervous system calibration (uses default if None)
        drift_midpoints: Drifted midpoints from CalibrationDrift (optional).
            When provided, shifts calibration ranges so that "normal" reflects
            Lumen's accumulated experience rather than fixed defaults.
        salience_weights: Per-dimension salience from ExperientialFilter (optional).
            Amplifies sensor contributions before weighted averaging.
        prediction_accuracy: Authoritative 0-1 accuracy supplied by another
            process.  Omitting it uses the process-local adaptive model; passing
            ``None`` deliberately represents insufficient owner data.
        external_light_lux: Gated external-light residual from the body broker.
            Passing ``None`` means attribution is not ready, so light is omitted
            from clarity. Omitting the argument preserves raw-lux compatibility
            for callers that do not yet carry attribution provenance.
        sensor_residuals: Stage-2 self-relative residual snapshot from the body
            broker (#79, #175). Passing ``None`` fails toward unknown; omitting
            it preserves legacy range/ideal compatibility for stateless callers.
    """
    if calibration is None:
        calibration = get_calibration()

    if drift_midpoints:
        calibration = _apply_drift_to_calibration(calibration, drift_midpoints)

    frozen_channel_count = _frozen_channel_count(readings)
    if neural_fallback is None:
        neural_fallback = _make_neural_fallback_resolver(readings)
    warmth = _sense_warmth(
        readings,
        calibration,
        salience_weights=salience_weights,
        neural_fallback=neural_fallback,
        sensor_residuals=sensor_residuals,
    )
    clarity_attribution: Dict[str, Any] = {}
    clarity = _sense_clarity(
        readings,
        calibration,
        _resolve_prediction_accuracy(prediction_accuracy),
        salience_weights=salience_weights,
        frozen_channel_count=frozen_channel_count,
        external_light_lux=external_light_lux,
        attribution=clarity_attribution,
        neural_fallback=neural_fallback,
    )
    stability = _sense_stability(
        readings,
        calibration,
        salience_weights=salience_weights,
        frozen_channel_count=frozen_channel_count,
        sensor_residuals=sensor_residuals,
    )
    presence = _sense_presence(
        readings,
        calibration,
        salience_weights=salience_weights,
        neural_fallback=neural_fallback,
    )

    # Clamp to valid range — defensive against edge cases in weighted averages
    warmth = max(0.0, min(1.0, warmth))
    clarity = max(0.0, min(1.0, clarity))
    stability = max(0.0, min(1.0, stability))
    presence = max(0.0, min(1.0, presence))

    clarity_attribution["raw_value"] = clarity
    clarity_attribution["published_value"] = clarity
    clarity_attribution["temporal_filter"] = {"kind": "none"}

    # Sanity diagnostics are edge-triggered. Persistent values remain visible
    # through state telemetry without flooding the journal.
    for name, value in [("warmth", warmth), ("clarity", clarity),
                        ("stability", stability), ("presence", presence)]:
        _emit_extreme_diagnostic(name, value)

    return Anima(
        warmth=warmth,
        clarity=clarity,
        stability=stability,
        presence=presence,
        readings=readings,
        clarity_attribution=clarity_attribution,
    )


def sense_self_with_memory(
    readings: SensorReadings,
    anticipation: Optional['Anticipation'] = None,
    calibration: Optional[NervousSystemCalibration] = None,
    blend_factor: Optional[float] = None,
    use_adaptive_blend: bool = True,
    enable_exploration: bool = True,
    drift_midpoints: Optional[Dict[str, float]] = None,
    salience_weights: Optional[Dict[str, float]] = None,
    prediction_accuracy: Any = _PREDICTION_ACCURACY_UNSET,
    external_light_lux: Any = _EXTERNAL_LIGHT_UNSET,
    sensor_residuals: Any = _SENSOR_RESIDUALS_UNSET,
) -> Anima:
    """
    The creature senses itself, informed by memory and exploration.

    When Lumen has experienced similar conditions before, memory
    influences current perception - anticipating what typically follows.

    Exploration (GTO-style): Occasionally, Lumen will "try something new"
    rather than following memory predictions. This creates novelty and
    potential for discovery.

    "I know this feeling. I remember what comes next."
    "...but sometimes I wonder what else might be possible."

    Args:
        readings: Sensor readings
        anticipation: Anticipated state from memory (optional)
        calibration: Nervous system calibration (uses default if None)
        blend_factor: Override blend factor (None = use adaptive or default 0.15)
        use_adaptive_blend: If True and blend_factor is None, use adaptive blend
                           factor that adjusts based on prediction accuracy
        enable_exploration: If True, occasionally explore beyond predictions
        drift_midpoints: Drifted midpoints from CalibrationDrift (optional)
        prediction_accuracy: Authoritative 0-1 accuracy supplied by another
            process.  Omitting it uses the process-local adaptive model; passing
            ``None`` deliberately represents insufficient owner data.
        external_light_lux: Gated external-light residual. Explicit ``None``
            means unknown and removes the light contribution from clarity.
        sensor_residuals: Stage-2 self-relative residual snapshot (#79, #175).

    Returns:
        Anima with potential anticipation influence and exploration
    """
    if calibration is None:
        calibration = get_calibration()

    if drift_midpoints:
        calibration = _apply_drift_to_calibration(calibration, drift_midpoints)

    # Base sensed state (raw, before memory influence). Advance channel
    # liveness and any degraded computational-neural fallback at most once for
    # this physical sample, not once per derived dimension.
    frozen_channel_count = _frozen_channel_count(readings)
    neural_fallback = _make_neural_fallback_resolver(readings)
    raw_warmth = _sense_warmth(
        readings,
        calibration,
        salience_weights=salience_weights,
        neural_fallback=neural_fallback,
        sensor_residuals=sensor_residuals,
    )
    clarity_attribution: Dict[str, Any] = {}
    raw_clarity = _sense_clarity(
        readings,
        calibration,
        _resolve_prediction_accuracy(prediction_accuracy),
        salience_weights=salience_weights,
        frozen_channel_count=frozen_channel_count,
        external_light_lux=external_light_lux,
        attribution=clarity_attribution,
        neural_fallback=neural_fallback,
    )
    raw_stability = _sense_stability(
        readings,
        calibration,
        salience_weights=salience_weights,
        frozen_channel_count=frozen_channel_count,
        sensor_residuals=sensor_residuals,
    )
    raw_presence = _sense_presence(
        readings,
        calibration,
        salience_weights=salience_weights,
        neural_fallback=neural_fallback,
    )

    warmth, clarity, stability, presence = raw_warmth, raw_clarity, raw_stability, raw_presence

    # Blend with anticipation if available
    anticipation_dict = None
    is_anticipating = False
    is_exploring = False
    actual_blend_factor = 0.15  # Default

    from .memory import get_memory
    memory = get_memory()

    if anticipation is not None and anticipation.confidence > 0.1:
        # Record accuracy: compare raw state to what memory anticipated
        # This tracks how well memory predicts actual feelings
        memory.record_actual_outcome(raw_warmth, raw_clarity, raw_stability, raw_presence)

        # Determine blend factor: explicit override > adaptive > default
        if blend_factor is not None:
            actual_blend_factor = blend_factor
        elif use_adaptive_blend:
            actual_blend_factor = memory.get_adaptive_blend_factor()
        else:
            actual_blend_factor = 0.15  # Default

        # Blend anticipated state with current sensed state
        blended = anticipation.blend_with(
            warmth, clarity, stability, presence,
            blend_factor=actual_blend_factor
        )
        warmth, clarity, stability, presence = blended
        is_anticipating = True

        anticipation_dict = {
            "warmth": anticipation.warmth,
            "clarity": anticipation.clarity,
            "stability": anticipation.stability,
            "presence": anticipation.presence,
            "confidence": anticipation.confidence,
            "sample_count": anticipation.sample_count,
            "conditions": anticipation.bucket_description,
            "blend_factor_used": actual_blend_factor,
        }

    # GTO-style exploration: occasionally try something different
    # This adds novelty and prevents Lumen from being too predictable
    if enable_exploration:
        # Track state for stagnation detection
        memory.record_state_for_stagnation(warmth, clarity, stability, presence)

        # Maybe explore (applies perturbation if exploration is triggered)
        explored = memory.apply_exploration(warmth, clarity, stability, presence)
        if explored != (warmth, clarity, stability, presence):
            warmth, clarity, stability, presence = explored
            is_exploring = True

            # Update anticipation dict to note exploration
            if anticipation_dict:
                anticipation_dict["exploring"] = True
                anticipation_dict["exploration_rate"] = memory._exploration_rate

    clarity_attribution["raw_value"] = raw_clarity
    clarity_attribution["published_value"] = clarity
    clarity_attribution["perceptual_modulation"] = {
        "anticipation_applied": is_anticipating,
        "exploration_applied": is_exploring,
        "anticipation_blend_factor": (
            actual_blend_factor if is_anticipating else None
        ),
    }

    return Anima(
        warmth=warmth,
        clarity=clarity,
        stability=stability,
        presence=presence,
        readings=readings,
        anticipation=anticipation_dict,
        is_anticipating=is_anticipating or is_exploring,
        clarity_attribution=clarity_attribution,
    )


# _neural_fallback_note (#175): the legacy neural terms in warmth, clarity and
# presence carry weight 0.0 by default (de-aliased from CPU%, #173/#175), yet
# each still called get_computational_neural_state() whenever the readings
# lacked the bands. That sensor is a stateful singleton: every call appends to
# its CPU/temperature history and advances its EMA and dt clock, so a term that
# contributed nothing still moved the delta/theta/gamma the next real reading
# reports, and could raise out of sense_self().
#
# Rules enforced here:
#   1. Zero-weight terms never sample the singleton.
#   2. Non-zero overrides sample the singleton at most ONCE per sense_self()
#      tick (_make_neural_fallback_resolver), and only when cpu_percent is a
#      valid [0, 100] reading (never fabricating idle cpu_percent=0 -> alpha=1).
#   3. Out-of-domain band values (<0 or >1) are treated as corrupt/unavailable
#      (None), never clamped to 1.0 healthy.
#   4. Unknown handling matches each dimension's aggregation algebra:
#      - Weighted means of available [0, 1] components (warmth, clarity) omit
#        unavailable components (returning neutral 0.5 when none remain).
#      - Penalty accumulators (stability, presence: 1 - penalty / count) score
#        an ungrounded slice at full uncertainty (1.0 penalty).


def _nonneg_weight(weights: Dict[str, float], key: str, default: float) -> float:
    """Return a finite non-negative component weight, clamping negatives/invalid to 0.0."""
    raw = weights.get(key, default)
    if isinstance(raw, bool):
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return val


def _finite_unit_band(value: Any) -> Optional[float]:
    """Return value in [0, 1] when finite and in-domain, else None (Invariant 2)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        return None
    return numeric


def _valid_percent(value: Any) -> Optional[float]:
    """Return a valid [0, 100] percentage, else None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 100.0:
        return None
    return numeric


def _make_neural_fallback_resolver(r: SensorReadings):
    """Lazily compute ComputationalNeuralState at most once for a SensorReadings sample."""
    computed = False
    cached = None

    def _resolve():
        nonlocal computed, cached
        if computed:
            return cached
        computed = True
        cpu_pct = _valid_percent(r.cpu_percent)
        if cpu_pct is None:
            cached = None
            return None
        mem_pct = _valid_percent(r.memory_percent)
        cpu_temp = None
        if r.cpu_temp_c is not None and not isinstance(r.cpu_temp_c, bool):
            try:
                ct = float(r.cpu_temp_c)
                if math.isfinite(ct):
                    cpu_temp = ct
            except (TypeError, ValueError, OverflowError):
                cpu_temp = None
        cached = get_computational_neural_state(
            cpu_percent=cpu_pct,
            memory_percent=mem_pct if mem_pct is not None else 50.0,
            cpu_temp=cpu_temp,
        )
        return cached

    return _resolve


def _finite_scalar(value: Any) -> Optional[float]:
    """Return finite float when numeric and non-bool, else None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def _nonneg_salience(salience: Mapping[str, Any], key: str) -> float:
    """Return finite non-negative salience multiplier, defaulting to 1.0."""
    val = _finite_scalar(salience.get(key, 1.0))
    if val is None or val < 0.0:
        return 1.0
    return val


def _extract_residual_channel(
    sensor_residuals: Any, channel_name: str
) -> tuple[Optional[str], Optional[float]]:
    """Extract (status, finite_z) for one channel from a broker residual snapshot."""
    if not isinstance(sensor_residuals, Mapping):
        return None, None
    channels = sensor_residuals.get("channels")
    if not isinstance(channels, Mapping):
        return None, None
    entry = channels.get(channel_name)
    if not isinstance(entry, Mapping):
        return None, None
    raw_status = entry.get("status")
    status = raw_status if isinstance(raw_status, str) else None
    z_val = _finite_scalar(entry.get("z"))
    return status, z_val


def _apply_warmth_safety_bounds(warmth: float, r: SensorReadings) -> float:
    """Apply absolute physical thermal safety bounds (#79 item 3)."""
    amb_c = _finite_scalar(r.ambient_temp_c)
    cpu_c = _finite_scalar(r.cpu_temp_c)
    if amb_c is not None and amb_c <= _AMBIENT_TEMP_STRESS_MIN_C:
        warmth = min(warmth, _WARMTH_SAFETY_COLD_CEILING)
    if (
        (cpu_c is not None and cpu_c >= _CPU_THERMAL_THROTTLE_C)
        or (amb_c is not None and amb_c >= _AMBIENT_TEMP_STRESS_MAX_C)
    ):
        warmth = max(warmth, _WARMTH_SAFETY_OVERHEAT_FLOOR)
    return max(0.0, min(1.0, warmth))


def apply_stage2_hardware_safety(anima: Anima, r: SensorReadings) -> Anima:
    """Enforce acute Stage-2 hardware/thermal bounds on published Anima after smoothing."""
    safe_warmth = round(_apply_warmth_safety_bounds(anima.warmth, r), 3)
    safe_stability = anima.stability
    if r.throttled_now is True or r.undervoltage_now is True:
        safe_stability = round(min(safe_stability, _STABILITY_THROTTLED_CAP), 3)
    if safe_warmth == anima.warmth and safe_stability == anima.stability:
        return anima
    return Anima(
        warmth=safe_warmth,
        clarity=anima.clarity,
        stability=safe_stability,
        presence=anima.presence,
        readings=anima.readings,
        anticipation=anima.anticipation,
        is_anticipating=anima.is_anticipating,
        clarity_attribution=anima.clarity_attribution,
    )


def _sense_warmth(
    r: SensorReadings,
    cal: NervousSystemCalibration,
    *,
    salience_weights: Optional[Dict[str, float]] = None,
    neural_fallback: Any = None,
    sensor_residuals: Any = _SENSOR_RESIDUALS_UNSET,
) -> float:
    """
    How warm does the creature feel?

    Sources:
    - Stage-2 broker path (`sensor_residuals` supplied): environmental
      self-relative `z(ambient_temp_c)` mapped via `0.5 + 0.5 * tanh(z / 3.0)`
      (de-aliased from regulated CPU silicon heat, #79) plus physical thermal
      safety bounds (`cpu_temp_c >= 80°C`, `ambient_temp_c >= 45°C` / `<= 10°C`).
    - Legacy stateless path (`sensor_residuals` omitted): calibrated CPU and
      ambient temperature ranges.
    - Optional computational activity view (disabled by default calibration).
    """
    salience = salience_weights or {}
    components = []
    weights = []

    if sensor_residuals is _SENSOR_RESIDUALS_UNSET:
        # Legacy stateless path: calibrated range -> 0-1
        if r.cpu_temp_c is not None:
            temp_range = cal.cpu_temp_max - cal.cpu_temp_min
            if temp_range > 0:
                cpu_warmth = (r.cpu_temp_c - cal.cpu_temp_min) / temp_range
                cpu_warmth = max(0, min(1, cpu_warmth))
                cpu_warmth *= _nonneg_salience(salience, "cpu_temp")
                cpu_warmth = max(0, min(1, cpu_warmth))
                components.append(cpu_warmth)
                weights.append(_nonneg_weight(cal.warmth_weights, "cpu_temp", 0.35))

        if r.ambient_temp_c is not None:
            temp_range = cal.ambient_temp_max - cal.ambient_temp_min
            if temp_range > 0:
                ambient_warmth = (r.ambient_temp_c - cal.ambient_temp_min) / temp_range
                ambient_warmth = max(0, min(1, ambient_warmth))
                ambient_warmth *= _nonneg_salience(salience, "ambient_temp")
                ambient_warmth = max(0, min(1, ambient_warmth))
                components.append(ambient_warmth)
                weights.append(_nonneg_weight(cal.warmth_weights, "ambient_temp", 0.45))
    else:
        # Stage-2 self-relative environmental warmth (#79): uses ambient_temp_c
        # directly rather than blending z(cpu_temp_c - ambient_temp_c), which on
        # fan-regulated hardware (r(amb, cpu-amb) = -0.76) cancels room temperature
        # and tracks CPU silicon heat instead. CPU overheating still triggers the
        # >=80°C hardware safety floor below.
        w_thermal = (
            _nonneg_weight(cal.warmth_weights, "ambient_temp", 0.45)
            + _nonneg_weight(cal.warmth_weights, "cpu_temp", 0.35)
        )
        amb_status, z_amb = _extract_residual_channel(sensor_residuals, "ambient_temp_c")
        if amb_status == "warm" and z_amb is not None and w_thermal > 0.0:
            z_eff = z_amb * _nonneg_salience(salience, "ambient_temp")
            thermal_warmth = 0.5 + 0.5 * math.tanh(z_eff / _WARMTH_TANH_Z_SCALE)
            components.append(thermal_warmth)
            weights.append(w_thermal)

    # Legacy-named beta/gamma computational views. This contribution is
    # disabled by default calibration to avoid counting CPU activity twice.
    # Fallback 0.0, not the historical 0.20: a config file predating the
    # "neural" key must not silently resurrect the CPU% alias (config.py
    # warmth_weights explains the de-alias).
    neural_weight = _nonneg_weight(cal.warmth_weights, "neural", 0.0)
    beta_val = _finite_unit_band(r.eeg_beta_power)
    gamma_val = _finite_unit_band(r.eeg_gamma_power)
    if beta_val is not None and gamma_val is not None:
        components.append((beta_val + gamma_val) / 2)
        weights.append(neural_weight)
    elif neural_weight > 0:
        resolve = neural_fallback or _make_neural_fallback_resolver(r)
        neural = resolve()
        if neural is not None:
            components.append((neural.beta + neural.gamma) / 2)
            weights.append(neural_weight)

    total_weight = sum(weights)
    if not components or total_weight == 0:
        warmth = 0.5
    else:
        warmth = sum(c * w for c, w in zip(components, weights)) / total_weight

    if sensor_residuals is not _SENSOR_RESIDUALS_UNSET:
        warmth = _apply_warmth_safety_bounds(warmth, r)

    return round(max(0.0, min(1.0, warmth)), 3)


# Per-channel liveness. A channel is "frozen" when it has returned the exact
# same float on every sample for this many consecutive readings. Deliberately
# generous: real sensors jitter in their low bits constantly, so byte-identical
# repetition over minutes means the reader is stuck, not that the world is calm.
# The BMP280 has repeated one value for over a week.
_FROZEN_REPEAT_THRESHOLD = 60
_CHANNEL_NAMES = ("cpu_temp_c", "ambient_temp_c", "humidity_pct", "light_lux", "pressure_hpa")
_last_channel_value: Dict[str, float] = {}
_channel_repeat_count: Dict[str, int] = {}
_last_liveness_sample_key: object = None
_last_frozen_channel_count = 0


def _frozen_channel_count(r: SensorReadings) -> int:
    """How many present channels have stopped changing at all.

    Counts byte-identical repetition, not low variance. A quiet room still
    moves the low bits of a real ADC; a channel that returns a bit-for-bit
    identical float 60 times running is not reading the world.

    This is the only per-channel staleness check in the stack — every other
    freshness gate operates on the envelope timestamp, which stays current
    even when an individual sensor has been dead for days.
    """
    global _last_liveness_sample_key, _last_frozen_channel_count

    timestamp = getattr(r, "timestamp", None)
    sample_key = ("timestamp", timestamp) if timestamp is not None else ("object", id(r))
    if sample_key == _last_liveness_sample_key:
        return _last_frozen_channel_count

    frozen = 0
    for name in _CHANNEL_NAMES:
        value = getattr(r, name, None)
        if value is None:
            _channel_repeat_count[name] = 0
            _last_channel_value.pop(name, None)
            continue
        if _last_channel_value.get(name) == value:
            _channel_repeat_count[name] = _channel_repeat_count.get(name, 0) + 1
        else:
            _last_channel_value[name] = value
            _channel_repeat_count[name] = 0
        if _channel_repeat_count[name] >= _FROZEN_REPEAT_THRESHOLD:
            frozen += 1
    _last_liveness_sample_key = sample_key
    _last_frozen_channel_count = frozen
    return frozen


def _reset_channel_liveness() -> None:
    """Clear the liveness tracker (tests, and any deliberate re-baseline)."""
    global _last_liveness_sample_key, _last_frozen_channel_count
    _last_channel_value.clear()
    _channel_repeat_count.clear()
    _last_liveness_sample_key = None
    _last_frozen_channel_count = 0


def _sense_clarity(
    r: SensorReadings,
    cal: NervousSystemCalibration,
    prediction_accuracy: Optional[float] = None,
    *,
    salience_weights: Optional[Dict[str, float]] = None,
    frozen_channel_count: Optional[int] = None,
    external_light_lux: Any = _EXTERNAL_LIGHT_UNSET,
    attribution: Optional[Dict[str, Any]] = None,
    neural_fallback: Any = None,
) -> float:
    """
    How clearly can the creature perceive its own internal state?

    This is "internal seeing" - self-perception accuracy plus environmental perception.

    Sources:
    - Prediction accuracy: How well I predict my own state changes (1 - mean_error)
    - Optional alpha computational view (exactly 1-beta; disabled by default)
    - Sensor coverage: Data richness (how complete is my self-perception)
    - External light: Learned raw-lux minus self-glow residual, log-scaled

    The physical VEML7700 reading remains raw telemetry. The body broker passes
    the residual only after its attribution evidence gate; explicit ``None``
    means environmental light is unknown and this component is omitted. The
    private sentinel preserves compatibility for callers that have not yet
    adopted the provenance-bearing argument, but the live body path never uses
    that fallback.
    """
    salience = salience_weights or {}
    components: list[float] = []
    weights: list[float] = []
    details: Dict[str, Dict[str, Any]] = {}

    def add_component(
        name: str,
        value: float,
        weight: float,
        **metadata: Any,
    ) -> None:
        numeric_value = max(0.0, min(1.0, float(value)))
        numeric_weight = max(0.0, float(weight))
        components.append(numeric_value)
        weights.append(numeric_weight)
        details[name] = {
            "available": True,
            "value": round(numeric_value, 6),
            "configured_weight": round(numeric_weight, 6),
            **metadata,
        }

    # Prediction accuracy: How well I understand my own state changes
    # This is the core of "internal seeing" - accurate self-prediction = clarity
    pred_weight = _nonneg_weight(cal.clarity_weights, "prediction_accuracy", 0.5)
    if prediction_accuracy is not None:
        # prediction_accuracy should be 0-1 (1 - normalized_mean_error)
        add_component(
            "prediction_accuracy",
            prediction_accuracy,
            pred_weight,
            source="adaptive_prediction_error",
            fallback=False,
        )
    else:
        # Fallback: use a neutral value when no prediction data available yet
        # This happens during early startup before enough observations accumulate
        add_component(
            "prediction_accuracy",
            0.5,
            pred_weight,
            source="neutral_fallback",
            fallback=True,
        )

    # Sensor coverage: Data richness (meta-clarity about available information)
    #
    # Counts channels that are actually INFORMING, not merely present. A sensor
    # that returns the same byte-identical value forever is not telling Lumen
    # anything, and counting it as coverage means clarity cannot notice it died.
    # The BMP280 has returned 682.5015433175248 unchanged since the moment Lumen
    # woke from the July blackout, and nothing anywhere in the stack could see
    # it: coverage held at exactly 1.0 for 30 days with sd 0.00000.
    present_sensor_count = sum(
        1 for v in [
            r.cpu_temp_c, r.ambient_temp_c, r.humidity_pct,
            r.light_lux, r.pressure_hpa,
        ] if v is not None
    )
    frozen_count = (
        _frozen_channel_count(r)
        if frozen_channel_count is None else frozen_channel_count
    )
    sensor_count = present_sensor_count - frozen_count
    coverage = max(0.0, sensor_count) / 5
    add_component(
        "sensor_coverage",
        coverage,
        _nonneg_weight(cal.clarity_weights, "sensor_coverage", 0.15),
        source="informing_physical_channels",
        present_channels=present_sensor_count,
        frozen_channels=frozen_count,
        informing_channels=max(0, sensor_count),
        total_channels=5,
    )

    # Light: gated external residual. Legacy callers that omit attribution keep
    # their former raw behavior; the live broker passes either a residual or
    # explicit None, so self-glow never enters environmental clarity there.
    # Log scale: 1 lux → 0.0, light_max_lux → 1.0
    world_light_weight = _nonneg_weight(cal.clarity_weights, "world_light", 0.15)
    clarity_light = (
        r.light_lux
        if external_light_lux is _EXTERNAL_LIGHT_UNSET
        else external_light_lux
    )
    if (
        isinstance(clarity_light, (int, float))
        and not isinstance(clarity_light, bool)
        and math.isfinite(float(clarity_light))
    ):
        clarity_light = max(0.0, float(clarity_light))
        if clarity_light > 1.0:
            log_max = math.log10(max(10.0, cal.light_max_lux))
            light_clarity = min(1.0, math.log10(clarity_light) / log_max)
        else:
            light_clarity = 0.0
        # Salience is an attention priority, not sensor gain. Multiplying this
        # positive-only component by attention created a feedback loop: high
        # clarity caused dissatisfaction, dissatisfaction raised light
        # salience, and salience made clarity still higher. Preserve the
        # physical/log-scaled measurement and report attention independently.
        add_component(
            "external_light",
            light_clarity,
            world_light_weight,
            source=(
                "raw_lux_legacy_compatibility"
                if external_light_lux is _EXTERNAL_LIGHT_UNSET
                else "gated_external_lux_residual"
            ),
            input_lux=round(clarity_light, 6),
            light_max_lux=round(float(cal.light_max_lux), 6),
        )
    else:
        details["external_light"] = {
            "available": False,
            "value": None,
            "configured_weight": round(world_light_weight, 6),
            "source": "gated_external_lux_residual_unavailable",
            "input_lux": None,
        }

    # Alpha computational view in a legacy EEG-named field.
    # Fallback 0.0, not the historical 0.3 — same reasoning as warmth's.
    alpha_weight = _nonneg_weight(cal.clarity_weights, "neural", 0.0)
    alpha_val = _finite_unit_band(r.eeg_alpha_power)
    if alpha_val is not None:
        add_component(
            "computational_alpha",
            alpha_val,
            alpha_weight,
            source="sensor_readings.eeg_alpha_power",
        )
    elif alpha_weight > 0:
        resolve = neural_fallback or _make_neural_fallback_resolver(r)
        neural = resolve()
        if neural is not None:
            add_component(
                "computational_alpha",
                neural.alpha,
                alpha_weight,
                source="computational_alpha_fallback",
            )
        else:
            details["computational_alpha"] = {
                "available": False,
                "value": None,
                "configured_weight": round(alpha_weight, 6),
                "source": "computational_alpha_unavailable",
            }
    else:
        details["computational_alpha"] = {
            "available": False,
            "value": None,
            "configured_weight": 0.0,
            "source": "zero_weight_not_sampled",
        }

    total_weight = sum(weights)
    value = (
        0.5
        if not components or total_weight == 0
        else sum(c * w for c, w in zip(components, weights)) / total_weight
    )

    if attribution is not None:
        for detail in details.values():
            configured_weight = detail.get("configured_weight", 0.0)
            if detail.get("available") and total_weight > 0:
                normalized_weight = configured_weight / total_weight
                detail["normalized_weight"] = round(normalized_weight, 6)
                detail["contribution"] = round(
                    float(detail["value"]) * normalized_weight,
                    6,
                )
            else:
                detail["normalized_weight"] = 0.0
                detail["contribution"] = 0.0

        try:
            light_attention = float(salience.get("light", 1.0))
        except (TypeError, ValueError):
            light_attention = 1.0
        if not math.isfinite(light_attention):
            light_attention = 1.0
        attribution.update({
            "schema": CLARITY_ATTRIBUTION_SCHEMA,
            "status": "ready",
            "authority": "sense_self_sensor_fusion",
            "aggregation": "weighted_mean_of_available_components",
            "measurement_policy": "attention_reported_not_applied_as_sensor_gain",
            "raw_value": round(value, 3),
            "published_value": round(value, 3),
            "total_available_weight": round(total_weight, 6),
            "components": details,
            "attention": {
                "light_salience": round(light_attention, 6),
                "source": (
                    "experiential_filter"
                    if salience_weights is not None
                    else "neutral_default"
                ),
                "role": "attention_priority",
                "used_in_measurement": False,
            },
        })

    return round(value, 3)


def _residual_channel_instability(
    sensor_residuals: Any,
    channel_name: str,
    *,
    salience_mult: float = 1.0,
) -> float:
    """Map one residual channel to [0, 1] instability (Invariant 1 & 2).

    - ``warm`` with finite ``z``: ``min(1.0, (min(1.0, |z| / 3.0)) * salience)``
    - ``warming`` / ``missing`` / ``frozen`` / unavailable: ``0.5`` neutral
      uncertainty (never ``0.0`` calm; physical sensor loss is already counted
      once in ``missing_sensors`` without double-counting as full chaos).
    """
    status, z_val = _extract_residual_channel(sensor_residuals, channel_name)
    if status == "warm" and z_val is not None:
        base = min(1.0, abs(z_val) / _RESIDUAL_Z_SATURATION)
        return min(1.0, base * salience_mult)
    return 0.5


def _sense_stability(
    r: SensorReadings,
    cal: NervousSystemCalibration,
    *,
    salience_weights: Optional[Dict[str, float]] = None,
    frozen_channel_count: Optional[int] = None,
    sensor_residuals: Any = _SENSOR_RESIDUALS_UNSET,
) -> float:
    """
    How stable/ordered does the environment feel?

    This is inverse of entropy - high stability = low chaos.

    Sources:
    - Stage-2 broker path (`sensor_residuals` supplied): self-relative |z|
      deviations on humidity, memory_percent, pressure, and I/O-wait theta
      (`eeg_delta_power` omitted to avoid CPU/thermal aliasing, #175), plus
      missing/frozen sensor count and hardware safety floors (#79 item 3).
    - Legacy stateless path (`sensor_residuals` omitted): calibrated humidity
      and pressure ideals, raw memory fraction, missing sensors, and theta/delta.
    """
    salience = salience_weights or {}
    instability = 0.0
    count = 0

    # Missing sensors = uncertainty. A frozen channel counts as missing: it is
    # present in the payload and contributing nothing, which is strictly worse
    # than absent because it looks like information. See _frozen_channel_count.
    missing = sum(1 for v in [
        r.cpu_temp_c, r.ambient_temp_c, r.humidity_pct,
        r.light_lux, r.pressure_hpa
    ] if v is None) + (
        _frozen_channel_count(r)
        if frozen_channel_count is None else frozen_channel_count
    )
    missing = min(5, missing)
    missing_weight = _nonneg_weight(cal.stability_weights, "missing_sensors", 0.2)
    instability += (missing / 5) * missing_weight
    count += missing_weight

    if sensor_residuals is _SENSOR_RESIDUALS_UNSET:
        # Legacy stateless path
        if r.humidity_pct is not None:
            humidity_weight = _nonneg_weight(cal.stability_weights, "humidity_dev", 0.25)
            humidity_dev = abs(r.humidity_pct - cal.humidity_ideal) / max(1, cal.humidity_ideal)
            humidity_result = min(1, humidity_dev) * _nonneg_salience(salience, "humidity")
            humidity_result = min(1, humidity_result)
            instability += humidity_result * humidity_weight
            count += humidity_weight

        if r.memory_percent is not None:
            memory_weight = _nonneg_weight(cal.stability_weights, "memory", 0.3)
            memory_result = (r.memory_percent / 100) * _nonneg_salience(salience, "memory")
            memory_result = min(1, memory_result)
            instability += memory_result * memory_weight
            count += memory_weight

        if r.pressure_hpa is not None:
            pressure_weight = _nonneg_weight(cal.stability_weights, "pressure_dev", 0.15)
            pressure_range = 20.0
            pressure_dev = abs(r.pressure_hpa - cal.pressure_ideal) / pressure_range
            pressure_dev = min(1, pressure_dev) * _nonneg_salience(salience, "pressure")
            pressure_dev = min(1, pressure_dev)
            instability += pressure_dev * pressure_weight
            count += pressure_weight

        neural_weight = _nonneg_weight(cal.stability_weights, "neural", 0.1)
        theta_val = _finite_unit_band(r.eeg_theta_power)
        delta_val = _finite_unit_band(r.eeg_delta_power)
        theta_grounded = theta_val if theta_val is not None else 0.0
        delta_grounded = delta_val if delta_val is not None else 0.0
        neural_instability = 1.0 - (theta_grounded + delta_grounded) / 2.0
        instability += neural_instability * neural_weight
        count += neural_weight
    else:
        # Stage-2 self-relative residuals (#79, #175 item 2)
        humidity_weight = _nonneg_weight(cal.stability_weights, "humidity_dev", 0.25)
        instability += (
            _residual_channel_instability(
                sensor_residuals,
                "humidity_pct",
                salience_mult=_nonneg_salience(salience, "humidity"),
            )
            * humidity_weight
        )
        count += humidity_weight

        memory_weight = _nonneg_weight(cal.stability_weights, "memory", 0.3)
        mem_instab = _residual_channel_instability(
            sensor_residuals,
            "memory_percent",
            salience_mult=_nonneg_salience(salience, "memory"),
        )
        mem_pct = _valid_percent(r.memory_percent)
        if mem_pct is not None and mem_pct >= _MEMORY_SAFETY_START_PCT:
            mem_span = max(1.0, _MEMORY_SAFETY_FULL_PCT - _MEMORY_SAFETY_START_PCT)
            mem_safety = min(1.0, (mem_pct - _MEMORY_SAFETY_START_PCT) / mem_span)
            mem_instab = max(mem_instab, mem_safety)
        instability += mem_instab * memory_weight
        count += memory_weight

        pressure_weight = _nonneg_weight(cal.stability_weights, "pressure_dev", 0.15)
        instability += (
            _residual_channel_instability(
                sensor_residuals,
                "pressure_hpa",
                salience_mult=_nonneg_salience(salience, "pressure"),
            )
            * pressure_weight
        )
        count += pressure_weight

        # Neural stability uses I/O-wait theta residual only; delta derives from
        # CPU variance + CPU temperature and would re-alias thermal/CPU signals (#175).
        neural_weight = _nonneg_weight(cal.stability_weights, "neural", 0.1)
        instability += (
            _residual_channel_instability(sensor_residuals, "eeg_theta_power")
            * neural_weight
        )
        count += neural_weight

    if count == 0:
        stability = 0.5
    else:
        stability = 1.0 - (instability / count)

    if sensor_residuals is not _SENSOR_RESIDUALS_UNSET and (
        r.throttled_now is True or r.undervoltage_now is True
    ):
        stability = min(stability, _STABILITY_THROTTLED_CAP)

    return round(max(0.0, min(1.0, stability)), 3)


def _sense_presence(
    r: SensorReadings,
    cal: NervousSystemCalibration,
    *,
    salience_weights: Optional[Dict[str, float]] = None,
    neural_fallback: Any = None,
) -> float:
    """
    How much capacity/presence does the creature have?

    This is inverse of void - high presence = plenty of resources.

    Sources:
    - Disk headroom
    - Memory headroom
    - CPU headroom
    - Optional gamma switch/interrupt view (disabled by default calibration)
    """
    salience = salience_weights or {}
    void = 0.0
    count = 0

    if r.disk_percent is not None:
        weight = _nonneg_weight(cal.presence_weights, "disk", 0.3125)
        void += (r.disk_percent / 100) * weight
        count += weight

    if r.memory_percent is not None:
        weight = _nonneg_weight(cal.presence_weights, "memory", 0.375)
        memory_void = (r.memory_percent / 100) * salience.get("memory", 1.0)
        memory_void = min(1, memory_void)
        void += memory_void * weight
        count += weight

    if r.cpu_percent is not None:
        weight = _nonneg_weight(cal.presence_weights, "cpu", 0.3125)
        cpu_void = (r.cpu_percent / 100) * salience.get("cpu", 1.0)
        cpu_void = min(1, cpu_void)
        void += cpu_void * weight
        count += weight

    # Neural void: High gamma = high ctx switching = scattered = less presence
    # Weight 0.0 by design and fallback 0.0 deliberately (#175): gamma is
    # mostly cpu_percent renamed (r=+0.743), which already has its own door
    # above — and a config predating the key must not resurrect the alias.
    weight = _nonneg_weight(cal.presence_weights, "neural", 0.0)
    gamma_val = _finite_unit_band(r.eeg_gamma_power)
    if gamma_val is not None:
        void += gamma_val * weight
        count += weight
    elif weight > 0:
        resolve = neural_fallback or _make_neural_fallback_resolver(r)
        neural = resolve()
        if neural is not None:
            void += neural.gamma * weight
            count += weight
        else:
            # Both gamma and valid cpu_percent absent under a positive override:
            # fail toward unknown (full void on this slice) rather than idle cpu=0.
            void += 1.0 * weight
            count += weight

    if count == 0:
        return 0.5

    # Presence is inverse of void (clamped to [0, 1])
    presence = 1.0 - (void / count)
    return round(max(0, min(1, presence)), 3)


def _warmth_feeling(w: float) -> str:
    if w < 0.3:
        return "cold, sluggish"
    elif w < 0.6:
        return "comfortable"
    elif w < 0.8:
        return "warm, active"
    else:
        return "hot, intense"


def _clarity_feeling(c: float) -> str:
    if c < 0.3:
        return "dim, uncertain"
    elif c < 0.6:
        return "adequate"
    elif c < 0.8:
        return "clear"
    else:
        return "vivid, sharp"


def _stability_feeling(s: float) -> str:
    if s < 0.3:
        return "chaotic, stressed"
    elif s < 0.6:
        return "variable"
    elif s < 0.8:
        return "steady"
    else:
        return "calm, ordered"


def _presence_feeling(p: float) -> str:
    if p < 0.3:
        return "depleted, strained"
    elif p < 0.6:
        return "adequate"
    elif p < 0.8:
        return "capable"
    else:
        return "abundant, strong"


def _overall_mood(warmth: float, clarity: float, stability: float, presence: float,
                  readings: Optional[SensorReadings] = None) -> str:
    """What mood emerges from the anima state?"""

    # Calculate overall "wellness" score
    wellness = (warmth + clarity + stability + presence) / 4.0

    # Check if physical environment is extreme (sync with reality, not just learned limits)
    if readings is not None:
        # Only temperature matters for Pi stress - electronics prefer dry conditions
        # Sensor sits on BrainCraft HAT above Pi SoC — reads 10-15°C above room temp
        ABSOLUTE_TEMP_MAX = 45.0  # ~113°F - accounts for Pi self-heating
        ABSOLUTE_TEMP_MIN = 10.0  # 50°F - below this = physically stressful

        if readings.ambient_temp_c is not None:
            if readings.ambient_temp_c > ABSOLUTE_TEMP_MAX or readings.ambient_temp_c < ABSOLUTE_TEMP_MIN:
                return "stressed"
        # Note: Humidity not checked - low humidity doesn't stress electronics

    # Stressed: unstable or depleted (check first - overrides others)
    if stability < 0.3 or presence < 0.3:
        return "stressed"

    # Overheated: too much energy (can be stressed too)
    if warmth > 0.8:
        return "overheated"
    
    # Sleepy: cold and dim (more responsive threshold)
    if warmth < 0.25 and clarity < 0.4:
        return "sleepy"
    
    # Content: balanced state - comfortable warmth, clear senses, stable, present
    # More responsive: wider warmth range, slightly higher thresholds for authenticity
    if (0.30 < warmth < 0.70 and  # Wider comfortable range for responsiveness
        clarity > 0.50 and  # Slightly higher clarity threshold
        stability > 0.50 and  # Slightly higher stability threshold
        presence > 0.50 and  # Slightly higher presence threshold
        wellness > 0.55):  # Higher wellness requirement for authenticity
        return "content"
    
    # Alert: clear senses with some energy (more responsive)
    if clarity > 0.65 and warmth > 0.40:  # Lower warmth threshold for responsiveness
        return "alert"
    
    # Default based on overall wellness
    if wellness > 0.65:
        return "content"  # Generally good state
    elif wellness < 0.35:
        return "neutral"  # Low but not stressed
    else:
        return "neutral"
