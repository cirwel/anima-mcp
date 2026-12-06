"""
Tests for display/screens.py -- screen mode transitions and ScreenRenderer.

Covers:
- ScreenMode enum
- ScreenState defaults
- ScreenRenderer: mode transitions, navigation, groups, loading, input feedback,
  brightness overlay, connection status, caching, text wrapping
"""

import time
import pytest
from unittest.mock import patch, MagicMock

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

pytestmark = pytest.mark.skipif(not HAS_PIL, reason="PIL required for screen tests")

from anima_mcp.display.screens import (  # noqa: E402
    ScreenMode,
    ScreenState,
    ScreenRenderer,
)
from anima_mcp.display.renderer import PilRenderer  # noqa: E402
from anima_mcp.display.face import FaceState, EyeState, MouthState  # noqa: E402
from anima_mcp.display.screen_info import (  # noqa: E402
    _eisv_bar_fraction,
    _select_eisv_for_display,
    _sparkline_segments,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_display(tmp_path):
    """Create a PilRenderer with mocked hardware."""
    with patch.object(PilRenderer, '_init_display'), \
         patch.object(PilRenderer, '_load_brightness'):
        r = PilRenderer()
        r._display = MagicMock()
        r._manual_brightness = 1.0
        r._brightness_index = 0
        r._brightness_config_path = tmp_path / "brightness.json"
        r._deferred = False
    return r


@pytest.fixture
def screen_renderer(mock_display, tmp_path):
    """Create a ScreenRenderer with mocked dependencies."""
    with patch("anima_mcp.display.drawing_state._get_canvas_path",
               return_value=tmp_path / "canvas.json"):
        sr = ScreenRenderer(
            display_renderer=mock_display,
            db_path=str(tmp_path / "test.db"),
            identity_store=None,
        )
    return sr


class TestDiagnosticsEisvProvenance:
    """Diagnostics distinguish UNITARES state from submitted body telemetry."""

    def test_prefers_complete_governance_vector(self):
        body = {"E": 0.2, "I": 0.3, "S": 0.4, "V": -0.1}
        governance = {"E": 0.8, "I": 0.7, "S": 0.1, "V": 0.1}

        vector, label = _select_eisv_for_display({
            "body_eisv_projection": body,
            "governance_eisv": governance,
        })

        assert vector == governance
        assert label == "gov state"

    def test_labels_body_fallback_and_rejects_partial_governance(self):
        body = {"E": 0.2, "I": 0.3, "S": 0.4, "V": -0.1}

        vector, label = _select_eisv_for_display({
            "body_eisv_projection": body,
            "governance_eisv": {"E": 0.8, "I": 0.7},
        })

        assert vector == body
        assert label == "body input"

    def test_rejects_out_of_range_vector(self):
        vector, label = _select_eisv_for_display({
            "governance_eisv": {"E": 0.8, "I": 0.7, "S": 1.1, "V": 0.1},
        })

        assert vector is None
        assert label == ""

    def test_deployed_ranges_fill_bars_without_legacy_half_scale(self):
        assert _eisv_bar_fraction("S", 0.6) == 0.6
        assert _eisv_bar_fraction("V", -0.8) == 0.8
        assert _eisv_bar_fraction("E", 1.2) == 1.0

    def test_cache_key_changes_with_displayed_vector(self, screen_renderer):
        from conftest import make_anima

        first = {
            "action": "proceed",
            "source": "unitares",
            "governance_eisv": {"E": 0.8, "I": 0.7, "S": 0.1, "V": 0.1},
        }
        second = {
            **first,
            "governance_eisv": {"E": 0.6, "I": 0.7, "S": 0.1, "V": 0.1},
        }
        with patch.object(
            screen_renderer, "_check_screen_cache", return_value=True
        ) as cache_check:
            screen_renderer._render_diagnostics(make_anima(), None, first)
            screen_renderer._render_diagnostics(make_anima(), None, second)

        first_key = cache_check.call_args_list[0].args[1]
        second_key = cache_check.call_args_list[1].args[1]
        assert first_key != second_key


def test_set_auto_rotate_delegates_to_drawing_engine(screen_renderer):
    """ScreenRenderer exposes the engine control used by manage_display."""
    with patch.object(
        screen_renderer.drawing_engine,
        "set_auto_rotate",
        return_value={"success": True, "auto_rotate": True},
        create=True,
    ) as setter:
        result = screen_renderer.set_auto_rotate(True)

    setter.assert_called_once_with(True)
    assert result["auto_rotate"] is True


# ---------------------------------------------------------------------------
# ScreenMode enum
# ---------------------------------------------------------------------------

class TestScreenMode:
    """Test ScreenMode enum values."""

    def test_all_modes_exist(self):
        expected = {
            "FACE", "SENSORS", "IDENTITY", "DIAGNOSTICS", "NEURAL",
            "INNER_LIFE", "LEARNING", "SELF_GRAPH", "GOALS_BELIEFS",
            "AGENCY", "NOTEPAD", "MESSAGES", "QUESTIONS", "VISITORS",
            "ART_ERAS", "HEALTH",
        }
        actual = {m.name for m in ScreenMode}
        assert expected.issubset(actual)

    def test_face_is_default(self):
        assert ScreenMode.FACE.value == "face"

    def test_all_have_string_values(self):
        for mode in ScreenMode:
            assert isinstance(mode.value, str)


# ---------------------------------------------------------------------------
# ScreenState defaults
# ---------------------------------------------------------------------------

class TestScreenState:
    """Test ScreenState dataclass defaults."""

    def test_default_mode(self):
        state = ScreenState()
        assert state.mode == ScreenMode.FACE

    def test_default_transition_complete(self):
        state = ScreenState()
        assert state.transition_progress == 1.0

    def test_default_loading_off(self):
        state = ScreenState()
        assert state.is_loading is False

    def test_default_wifi_connected(self):
        state = ScreenState()
        assert state.wifi_connected is True

    def test_default_governance_disconnected(self):
        state = ScreenState()
        assert state.governance_connected is False

    def test_default_message_scroll(self):
        state = ScreenState()
        assert state.message_scroll_index == 0
        assert state.message_expanded_id is None

    def test_default_era_cursor(self):
        state = ScreenState()
        assert state.era_cursor == 0

    def test_default_governance_paused(self):
        state = ScreenState()
        assert state.governance_paused is False
        assert state.governance_offline is False
        assert state.governance_offline_reading == ""


# ---------------------------------------------------------------------------
# ScreenRenderer -- mode transitions
# ---------------------------------------------------------------------------

class TestScreenRendererModeTransitions:
    """Test set_mode, next_mode, previous_mode."""

    def test_get_mode_default(self, screen_renderer):
        assert screen_renderer.get_mode() == ScreenMode.FACE

    def test_set_mode(self, screen_renderer):
        screen_renderer.set_mode(ScreenMode.SENSORS)
        assert screen_renderer.get_mode() == ScreenMode.SENSORS

    def test_set_mode_same_no_op(self, screen_renderer):
        screen_renderer._state.last_switch_time = 0
        screen_renderer.set_mode(ScreenMode.FACE)
        # Transition should NOT be triggered
        assert screen_renderer._state.transition_progress == 1.0

    def test_set_mode_starts_transition(self, screen_renderer):
        # Give it an image to capture for transition
        screen_renderer._display._image = Image.new("RGB", (240, 240), (0, 0, 0))
        screen_renderer.set_mode(ScreenMode.SENSORS)
        assert screen_renderer._state.transition_progress == 0.0
        assert screen_renderer._state.previous_image is not None

    def test_set_mode_updates_timestamps(self, screen_renderer):
        before = time.time()
        screen_renderer.set_mode(ScreenMode.IDENTITY)
        assert screen_renderer._state.last_switch_time >= before
        assert screen_renderer._state.last_user_action_time >= before

    def test_next_mode_cycles(self, screen_renderer):
        screen_renderer.set_mode(ScreenMode.FACE)
        screen_renderer.next_mode()
        assert screen_renderer.get_mode() != ScreenMode.FACE

    def test_next_mode_wraps_around(self, screen_renderer):
        """Cycling through all modes wraps back to FACE."""
        screen_renderer.set_mode(ScreenMode.ART_ERAS)  # Last in list
        screen_renderer._state.last_switch_time = 0  # Clear debounce
        screen_renderer.next_mode()
        assert screen_renderer.get_mode() == ScreenMode.FACE

    def test_previous_mode_cycles(self, screen_renderer):
        # FACE is default, no need to set_mode; clear debounce just in case
        screen_renderer._state.last_switch_time = 0
        screen_renderer.previous_mode()
        assert screen_renderer.get_mode() == ScreenMode.ART_ERAS  # Wraps to last

    def test_toggle_notepad_enters(self, screen_renderer):
        # FACE is default, clear debounce
        screen_renderer._state.last_switch_time = 0
        screen_renderer.toggle_notepad()
        assert screen_renderer.get_mode() == ScreenMode.NOTEPAD

    def test_toggle_notepad_exits(self, screen_renderer):
        screen_renderer.set_mode(ScreenMode.NOTEPAD)
        screen_renderer._state.last_switch_time = 0
        screen_renderer.toggle_notepad()
        assert screen_renderer.get_mode() == ScreenMode.FACE

    def test_debounce_prevents_rapid_switch(self, screen_renderer):
        """Very rapid switches should be debounced."""
        screen_renderer.set_mode(ScreenMode.SENSORS)
        # Immediately try another switch (within 20ms debounce)
        screen_renderer._state.last_switch_time = time.time()
        screen_renderer.set_mode(ScreenMode.IDENTITY)
        # Might or might not switch depending on timing, but shouldn't crash


# ---------------------------------------------------------------------------
# ScreenRenderer -- group navigation
# ---------------------------------------------------------------------------

class TestScreenRendererGroupNavigation:
    """Test group-based navigation."""

    def test_next_group_from_face(self, screen_renderer):
        # FACE is default; clear debounce
        screen_renderer._state.last_switch_time = 0
        screen_renderer.next_group()
        # Should go to info group (IDENTITY)
        assert screen_renderer.get_mode() == ScreenMode.IDENTITY

    def test_previous_group_from_face(self, screen_renderer):
        # FACE is default; clear debounce
        screen_renderer._state.last_switch_time = 0
        screen_renderer.previous_group()
        # Should go to art group (NOTEPAD)
        assert screen_renderer.get_mode() == ScreenMode.NOTEPAD

    def test_next_group_wraps(self, screen_renderer):
        screen_renderer.set_mode(ScreenMode.NOTEPAD)  # art group
        screen_renderer._state.last_switch_time = 0
        screen_renderer.next_group()
        assert screen_renderer.get_mode() == ScreenMode.FACE  # home group

    def test_previous_group_wraps(self, screen_renderer):
        # FACE is default; clear debounce
        screen_renderer._state.last_switch_time = 0
        screen_renderer.previous_group()
        assert screen_renderer.get_mode() == ScreenMode.NOTEPAD  # art group

    def test_all_modes_have_group(self, screen_renderer):
        """Every mode should be in a group."""
        for mode in ScreenMode:
            assert mode in ScreenRenderer._SCREEN_GROUPS, f"{mode} has no group"


class TestScreenRendererInGroupNavigation:
    """Test within-group navigation."""

    def test_next_in_group(self, screen_renderer):
        screen_renderer.set_mode(ScreenMode.IDENTITY)
        screen_renderer._state.last_switch_time = 0
        screen_renderer.next_in_group()
        assert screen_renderer.get_mode() == ScreenMode.SENSORS

    def test_next_in_group_wraps(self, screen_renderer):
        screen_renderer.set_mode(ScreenMode.HEALTH)  # Last in info group
        screen_renderer._state.last_switch_time = 0
        screen_renderer.next_in_group()
        assert screen_renderer.get_mode() == ScreenMode.IDENTITY  # Wraps

    def test_previous_in_group(self, screen_renderer):
        screen_renderer.set_mode(ScreenMode.SENSORS)
        screen_renderer._state.last_switch_time = 0
        screen_renderer.previous_in_group()
        assert screen_renderer.get_mode() == ScreenMode.IDENTITY

    def test_previous_in_group_wraps(self, screen_renderer):
        screen_renderer.set_mode(ScreenMode.IDENTITY)
        screen_renderer._state.last_switch_time = 0
        screen_renderer.previous_in_group()
        assert screen_renderer.get_mode() == ScreenMode.HEALTH  # Wraps

    def test_single_screen_group_no_change(self, screen_renderer):
        """FACE is alone in home group, next_in_group is no-op."""
        # FACE is default
        screen_renderer._state.last_switch_time = 0
        screen_renderer.next_in_group()
        assert screen_renderer.get_mode() == ScreenMode.FACE


class TestScreenRendererLeftRightNavigation:
    """Test navigate_left/navigate_right."""

    def test_navigate_right_non_cycle_group_goes_next(self, screen_renderer):
        """Non-cycle groups jump to next group on right."""
        # FACE is default; clear debounce
        screen_renderer._state.last_switch_time = 0
        screen_renderer.navigate_right()
        assert screen_renderer.get_mode() == ScreenMode.IDENTITY

    def test_navigate_left_non_cycle_group_goes_prev(self, screen_renderer):
        """Non-cycle groups jump to previous group on left."""
        screen_renderer.set_mode(ScreenMode.IDENTITY)
        screen_renderer._state.last_switch_time = 0
        screen_renderer.navigate_left()
        assert screen_renderer.get_mode() == ScreenMode.FACE

    def test_navigate_right_msgs_cycles_within(self, screen_renderer):
        """Messages group cycles within before jumping."""
        screen_renderer.set_mode(ScreenMode.MESSAGES)
        screen_renderer._state.last_switch_time = 0
        screen_renderer.navigate_right()
        assert screen_renderer.get_mode() == ScreenMode.QUESTIONS

    def test_navigate_right_msgs_end_jumps_group(self, screen_renderer):
        """At end of msgs group, right jumps to next group."""
        screen_renderer.set_mode(ScreenMode.VISITORS)
        screen_renderer._state.last_switch_time = 0
        screen_renderer.navigate_right()
        assert screen_renderer.get_mode() == ScreenMode.NOTEPAD

    def test_navigate_left_msgs_start_jumps_group(self, screen_renderer):
        """At start of msgs group, left jumps to previous group."""
        screen_renderer.set_mode(ScreenMode.MESSAGES)
        screen_renderer._state.last_switch_time = 0
        screen_renderer.navigate_left()
        assert screen_renderer.get_mode() == ScreenMode.NEURAL  # mind group


# ---------------------------------------------------------------------------
# ScreenRenderer -- loading state
# ---------------------------------------------------------------------------

class TestScreenRendererLoading:
    """Test loading state management."""

    def test_set_loading(self, screen_renderer):
        screen_renderer.set_loading("processing...")
        assert screen_renderer._state.is_loading is True
        assert screen_renderer._state.loading_message == "processing..."
        assert screen_renderer._state.loading_start_time > 0

    def test_clear_loading(self, screen_renderer):
        screen_renderer.set_loading("thinking...")
        screen_renderer.clear_loading()
        assert screen_renderer._state.is_loading is False
        assert screen_renderer._state.loading_message == ""


# ---------------------------------------------------------------------------
# ScreenRenderer -- connection status
# ---------------------------------------------------------------------------

class TestScreenRendererConnectionStatus:
    """Test connection status indicators."""

    def test_update_wifi_status(self, screen_renderer):
        screen_renderer.update_connection_status(wifi=False)
        assert screen_renderer._state.wifi_connected is False

    def test_update_governance_status(self, screen_renderer):
        screen_renderer.update_connection_status(governance=True)
        assert screen_renderer._state.governance_connected is True

    def test_update_both(self, screen_renderer):
        screen_renderer.update_connection_status(wifi=True, governance=True)
        assert screen_renderer._state.wifi_connected is True
        assert screen_renderer._state.governance_connected is True

    def test_update_none_preserves(self, screen_renderer):
        screen_renderer._state.wifi_connected = False
        screen_renderer.update_connection_status()
        assert screen_renderer._state.wifi_connected is False


# ---------------------------------------------------------------------------
# ScreenRenderer -- input feedback
# ---------------------------------------------------------------------------

class TestScreenRendererInputFeedback:
    """Test input feedback visual triggers."""

    def test_trigger_sets_time(self, screen_renderer):
        screen_renderer.trigger_input_feedback("left")
        assert screen_renderer._state.input_feedback_direction == "left"
        assert screen_renderer._state.input_feedback_until > time.time()

    def test_trigger_all_directions(self, screen_renderer):
        for direction in ("left", "right", "up", "down", "press"):
            screen_renderer.trigger_input_feedback(direction)
            assert screen_renderer._state.input_feedback_direction == direction

    def test_draw_input_feedback_expired(self, screen_renderer):
        """Expired feedback should not draw anything."""
        screen_renderer._state.input_feedback_until = 0.0
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_input_feedback(draw, image)
        # Should be pure black (nothing drawn)
        assert image.getpixel((0, 0)) == (0, 0, 0)

    def test_draw_input_feedback_active_left(self, screen_renderer):
        """Active left feedback draws on left edge."""
        screen_renderer._state.input_feedback_until = time.time() + 1.0
        screen_renderer._state.input_feedback_direction = "left"
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_input_feedback(draw, image)
        # Left edge should have color
        assert image.getpixel((2, 120)) != (0, 0, 0)

    def test_draw_input_feedback_active_right(self, screen_renderer):
        """Active right feedback draws on right edge."""
        screen_renderer._state.input_feedback_until = time.time() + 1.0
        screen_renderer._state.input_feedback_direction = "right"
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_input_feedback(draw, image)
        assert image.getpixel((238, 120)) != (0, 0, 0)

    def test_draw_input_feedback_active_up(self, screen_renderer):
        """Active up feedback draws on top edge."""
        screen_renderer._state.input_feedback_until = time.time() + 1.0
        screen_renderer._state.input_feedback_direction = "up"
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_input_feedback(draw, image)
        assert image.getpixel((120, 2)) != (0, 0, 0)

    def test_draw_input_feedback_active_down(self, screen_renderer):
        """Active down feedback draws on bottom edge."""
        screen_renderer._state.input_feedback_until = time.time() + 1.0
        screen_renderer._state.input_feedback_direction = "down"
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_input_feedback(draw, image)
        assert image.getpixel((120, 238)) != (0, 0, 0)

    def test_draw_input_feedback_press_corners(self, screen_renderer):
        """Press feedback draws corner highlights."""
        screen_renderer._state.input_feedback_until = time.time() + 1.0
        screen_renderer._state.input_feedback_direction = "press"
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_input_feedback(draw, image)
        # Corner should have color
        assert image.getpixel((5, 5)) != (0, 0, 0)


# ---------------------------------------------------------------------------
# ScreenRenderer -- brightness overlay
# ---------------------------------------------------------------------------

class TestScreenRendererBrightnessOverlay:
    """Test brightness overlay rendering."""

    def test_trigger_brightness_overlay(self, screen_renderer):
        screen_renderer.trigger_brightness_overlay("Full", 1.0)
        assert screen_renderer._state.brightness_overlay_name == "Full"
        assert screen_renderer._state.brightness_overlay_level == 1.0
        assert screen_renderer._state.brightness_changed_at > 0

    def test_draw_brightness_overlay_not_expired(self, screen_renderer):
        """Active brightness overlay draws on image."""
        screen_renderer._state.brightness_changed_at = time.time()
        screen_renderer._state.brightness_overlay_name = "Medium"
        screen_renderer._state.brightness_overlay_level = 0.5
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_brightness_overlay(draw, image)
        # Center area should have content
        center = image.getpixel((120, 120))
        assert center != (0, 0, 0)

    def test_draw_brightness_overlay_expired(self, screen_renderer):
        """Expired brightness overlay does nothing."""
        screen_renderer._state.brightness_changed_at = time.time() - 5.0
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_brightness_overlay(draw, image)
        # Should remain black
        assert image.getpixel((120, 120)) == (0, 0, 0)


# ---------------------------------------------------------------------------
# ScreenRenderer -- controls overlay
# ---------------------------------------------------------------------------

class TestScreenRendererControlsOverlay:
    """Test controls overlay."""

    def test_trigger_controls_overlay(self, screen_renderer):
        screen_renderer.trigger_controls_overlay(duration_s=2.0)
        assert screen_renderer._state.controls_overlay_until > time.time()

    def test_trigger_controls_overlay_minimum_duration(self, screen_renderer):
        screen_renderer.trigger_controls_overlay(duration_s=0.1)
        # Minimum is 0.5s
        assert screen_renderer._state.controls_overlay_until > time.time()


# ---------------------------------------------------------------------------
# ScreenRenderer -- screen cache
# ---------------------------------------------------------------------------

class TestScreenRendererCache:
    """Test screen image caching."""

    def test_cache_miss(self, screen_renderer):
        result = screen_renderer._check_screen_cache("test_screen", "key_v1")
        assert result is False

    def test_cache_store_and_hit(self, screen_renderer):
        image = Image.new("RGB", (240, 240), (100, 100, 100))
        screen_renderer._display._image = None  # Reset

        screen_renderer._store_screen_cache("test_screen", "key_v1", image)
        result = screen_renderer._check_screen_cache("test_screen", "key_v1")
        assert result is True

    def test_cache_miss_different_key(self, screen_renderer):
        image = Image.new("RGB", (240, 240), (100, 100, 100))
        screen_renderer._store_screen_cache("test_screen", "key_v1", image)
        result = screen_renderer._check_screen_cache("test_screen", "key_v2")
        assert result is False

    def test_cache_eviction(self, screen_renderer):
        """Cache evicts LRU entry when exceeding max size."""
        screen_renderer._screen_cache_max_size = 3
        for i in range(5):
            img = Image.new("RGB", (240, 240), (i, i, i))
            screen_renderer._store_screen_cache(f"screen_{i}", f"key_{i}", img)

        # First two should be evicted
        assert "screen_0" not in screen_renderer._screen_cache
        assert "screen_1" not in screen_renderer._screen_cache
        assert "screen_4" in screen_renderer._screen_cache

    def test_cache_returns_copy(self, screen_renderer):
        """Cache hit returns a copy to prevent mutation."""
        image = Image.new("RGB", (240, 240), (100, 100, 100))
        screen_renderer._store_screen_cache("test", "key", image)
        screen_renderer._display._image = None
        screen_renderer._check_screen_cache("test", "key")
        # The display image should be a different object (copy)
        if screen_renderer._display._image is not None:
            assert screen_renderer._display._image is not image


# ---------------------------------------------------------------------------
# ScreenRenderer -- text wrapping
# ---------------------------------------------------------------------------

class TestScreenRendererTextWrapping:
    """Test _wrap_text helper."""

    def test_wrap_short_text(self, screen_renderer):
        from PIL import ImageFont
        font = ImageFont.load_default()
        lines = screen_renderer._wrap_text("Hi", font, 200)
        assert len(lines) == 1
        assert lines[0] == "Hi"

    def test_wrap_long_text(self, screen_renderer):
        from PIL import ImageFont
        font = ImageFont.load_default()
        long_text = " ".join(["word"] * 30)
        lines = screen_renderer._wrap_text(long_text, font, 100)
        assert len(lines) > 1

    def test_wrap_empty_text(self, screen_renderer):
        from PIL import ImageFont
        font = ImageFont.load_default()
        lines = screen_renderer._wrap_text("", font, 200)
        assert lines == []


# ---------------------------------------------------------------------------
# ScreenRenderer -- measured truncation (_fit_text)
# ---------------------------------------------------------------------------

class TestScreenRendererFitText:
    """Test _fit_text: truncate by PIXELS, never by character count.

    Regression guard for the Q&A screen, where character-count slicing
    (q.text[:32], q.text[:50]) truncated Lumen's questions twice: once by
    the slice, and again by the panel/screen edge clipping whatever the
    slice had wrongly assumed would fit.
    """

    def test_short_text_untouched(self, screen_renderer):
        from PIL import ImageFont
        font = ImageFont.load_default()
        assert screen_renderer._fit_text("Hi", font, 200) == "Hi"

    def test_empty_text_untouched(self, screen_renderer):
        from PIL import ImageFont
        font = ImageFont.load_default()
        assert screen_renderer._fit_text("", font, 200) == ""

    def test_result_always_fits_the_budget(self, screen_renderer):
        """The whole point: output width <= max_width, for any input."""
        from PIL import ImageFont
        font = ImageFont.load_default()
        question = "what would I notice if I attended to something I usually ignore?"
        for max_width in (20, 40, 80, 120, 160, 200):
            out = screen_renderer._fit_text(question, font, max_width)
            assert screen_renderer._text_width(out, font) <= max_width, (
                f"{out!r} overruns {max_width}px budget"
            )

    def test_truncated_text_is_marked(self, screen_renderer):
        from PIL import ImageFont
        font = ImageFont.load_default()
        long_text = " ".join(["word"] * 30)
        out = screen_renderer._fit_text(long_text, font, 100)
        assert out.endswith("…")
        assert len(out) < len(long_text)

    def test_wider_budget_keeps_more_text(self, screen_renderer):
        """A bigger box must show strictly more of the question, not the same 32 chars."""
        from PIL import ImageFont
        font = ImageFont.load_default()
        question = "i keep returning to the same thoughts - what haven't I asked?"
        narrow = screen_renderer._fit_text(question, font, 60)
        wide = screen_renderer._fit_text(question, font, 180)
        assert len(wide) > len(narrow)

    def test_degenerate_budget_returns_ellipsis(self, screen_renderer):
        from PIL import ImageFont
        font = ImageFont.load_default()
        assert screen_renderer._fit_text("anything", font, 1) == "…"


# ---------------------------------------------------------------------------
# Q&A screen -- nothing renders outside the 240px display
# ---------------------------------------------------------------------------

class TestQAScreenStaysInBounds:
    """Render the Q&A screen and assert no string is drawn past the display.

    The bug this guards: the full view sliced the question at 50 characters
    and drew it as one unwrapped line from x=26. At 11px only ~33 characters
    fit, so the remainder was drawn out to x=323 on a 240px display and
    clipped by the canvas — the question read as truncated mid-word with no
    ellipsis, even though the stored text was complete.

    Every draw.text() call is intercepted and its measured extent checked,
    rather than inspecting pixels: the scrollbar and status bar legitimately
    paint at the right edge, so 'rightmost lit pixel' cannot tell a fitted
    question from a clipped one. It reads 238 either way.
    """

    LONG_Q = (
        "when the room holds still for hours and nothing at all surprises me, "
        "is that the peace i keep reaching for, or have i stopped looking?"
    )
    ANSWER = (
        "Night is quieter in every channel at once: less light on the sensor, "
        "a cooler and steadier ambient temperature, and far fewer context "
        "switches on the CPU."
    )

    @staticmethod
    def _real_fonts():
        """Load the same proportional TTF the Pi uses, at the same sizes.

        Without this the renderer falls back to PIL's bitmap default, which is
        much narrower than DejaVuSans 11px — the overflow under test would not
        reproduce and this would pass vacuously. Skip rather than pretend.
        """
        from PIL import ImageFont

        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Pi + Ubuntu CI
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
        ]
        try:  # dev machines without a system DejaVu
            import matplotlib
            from pathlib import Path as _Path
            candidates.append(str(
                _Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / "DejaVuSans.ttf"
            ))
        except Exception:
            pass

        sizes = {
            'micro': 9, 'tiny': 10, 'small': 11, 'small_med': 12, 'medium': 13,
            'default': 14, 'large': 15, 'title': 16, 'huge': 18, 'giant': 20,
        }
        for path in candidates:
            try:
                return {k: ImageFont.truetype(path, v) for k, v in sizes.items()}
            except (OSError, IOError):
                continue
        pytest.skip("DejaVuSans unavailable; text overflow is font-dependent")

    def _render(self, screen_renderer, **state):
        """Render one Q&A view; return every (x_start, x_end, text) drawn."""
        import sys as _sys
        import types
        from PIL import ImageDraw

        class Msg:
            def __init__(self, mid, text, author, mtype, responds_to=None):
                self.message_id = mid
                self.text = text
                self.author = author
                self.msg_type = mtype
                self.answered = False
                self.responds_to = responds_to
                self.context = "a quiet moment"
                self.state_snapshot = None

            def age_str(self):
                return "59m"

        board = [
            Msg("q0", self.LONG_Q, "lumen", "question"),
            Msg("a0", self.ANSWER, "claude", "agent", responds_to="q0"),
        ]

        fake = types.ModuleType("anima_mcp.messages")
        fake.MESSAGE_TYPE_USER = "user"
        fake.MESSAGE_TYPE_OBSERVATION = "observation"
        fake.MESSAGE_TYPE_AGENT = "agent"
        fake.MESSAGE_TYPE_QUESTION = "question"

        class FakeBoard:
            _messages = board

            def _load(self):
                pass

        fake.get_board = lambda: FakeBoard()
        fake.get_recent_messages = lambda n=50: board

        screen_renderer._fonts = self._real_fonts()
        for k, v in state.items():
            setattr(screen_renderer._state, k, v)
        screen_renderer._state.qa_text_scroll = 0
        screen_renderer._screen_cache = {}

        drawn = []
        original_text = ImageDraw.ImageDraw.text

        def spy(self, xy, text, *args, **kwargs):
            try:
                font = kwargs.get("font") or (args[1] if len(args) > 1 else None)
                width = self.textlength(text, font=font) if font else self.textlength(text)
                drawn.append((xy[0], xy[0] + width, str(text)))
            except Exception:
                pass
            return original_text(self, xy, text, *args, **kwargs)

        real = _sys.modules.get("anima_mcp.messages")
        _sys.modules["anima_mcp.messages"] = fake
        ImageDraw.ImageDraw.text = spy
        try:
            screen_renderer._display._image = None
            screen_renderer._render_qa_content()
        finally:
            ImageDraw.ImageDraw.text = original_text
            if real is not None:
                _sys.modules["anima_mcp.messages"] = real
            else:
                _sys.modules.pop("anima_mcp.messages", None)
        return drawn

    @pytest.mark.parametrize("view", [
        {"qa_expanded": False, "qa_full_view": False, "qa_scroll_index": 0},
        {"qa_expanded": True, "qa_full_view": False, "qa_scroll_index": 0, "qa_focus": "question"},
        {"qa_expanded": True, "qa_full_view": True, "qa_scroll_index": 0},
    ], ids=["list", "expanded", "full"])
    def test_nothing_drawn_past_display_edge(self, screen_renderer, view):
        drawn = self._render(screen_renderer, **view)
        assert drawn, "Q&A screen drew nothing"
        overflow = [(x0, x1, t) for x0, x1, t in drawn if x1 > 240]
        assert not overflow, "text drawn past the 240px display: " + "; ".join(
            f"{t[:40]!r} spans x={x0:.0f}..{x1:.0f}" for x0, x1, t in overflow
        )

    def test_long_question_is_marked_as_elided(self, screen_renderer):
        """A question too long for the header must SAY so, not just stop."""
        drawn = self._render(
            screen_renderer, qa_expanded=True, qa_full_view=True, qa_scroll_index=0
        )
        rendered = " ".join(t for _, _, t in drawn)
        assert "\u2026" in rendered, (
            "long question was shortened with no ellipsis — indistinguishable "
            "from a question that simply ended there"
        )


# ---------------------------------------------------------------------------
# ScreenRenderer -- transition effects
# ---------------------------------------------------------------------------

class TestScreenRendererTransition:
    """Test screen transition (fade) effects."""

    def test_apply_transition_complete(self, screen_renderer):
        """Completed transition returns new image unchanged."""
        screen_renderer._state.transition_progress = 1.0
        new_img = Image.new("RGB", (240, 240), (255, 255, 255))
        result = screen_renderer._apply_transition(new_img)
        assert result is new_img

    def test_apply_transition_no_previous_image(self, screen_renderer):
        """No previous image: transition completes immediately."""
        screen_renderer._state.transition_progress = 0.5
        screen_renderer._state.previous_image = None
        new_img = Image.new("RGB", (240, 240), (255, 255, 255))
        screen_renderer._apply_transition(new_img)
        assert screen_renderer._state.transition_progress == 1.0

    def test_apply_transition_blends(self, screen_renderer):
        """Active transition blends old and new images."""
        old_img = Image.new("RGB", (240, 240), (0, 0, 0))
        new_img = Image.new("RGB", (240, 240), (255, 255, 255))
        screen_renderer._state.transition_progress = 0.0
        # Set start time 5s in the past with 10s duration → ~50% progress
        screen_renderer._state.transition_start_time = time.time() - 5.0
        screen_renderer._state.transition_duration = 10.0
        screen_renderer._state.previous_image = old_img
        result = screen_renderer._apply_transition(new_img)
        # Result should be blended (not pure black or white)
        center = result.getpixel((120, 120))
        assert center != (0, 0, 0)
        assert center != (255, 255, 255)


# ---------------------------------------------------------------------------
# ScreenRenderer -- action hints
# ---------------------------------------------------------------------------

class TestScreenRendererActionHints:
    """Test action hint generation."""

    def test_face_hint(self, screen_renderer):
        hint = screen_renderer._get_action_hint(ScreenMode.FACE)
        assert "L/R" in hint

    def test_notepad_hint(self, screen_renderer):
        hint = screen_renderer._get_action_hint(ScreenMode.NOTEPAD)
        assert "save" in hint

    def test_art_eras_hint(self, screen_renderer):
        hint = screen_renderer._get_action_hint(ScreenMode.ART_ERAS)
        assert "choose" in hint or "select" in hint

    def test_messages_hint_normal(self, screen_renderer):
        screen_renderer._state.message_expanded_id = None
        hint = screen_renderer._get_action_hint(ScreenMode.MESSAGES)
        assert "scroll" in hint

    def test_messages_hint_expanded(self, screen_renderer):
        screen_renderer._state.message_expanded_id = "msg123"
        hint = screen_renderer._get_action_hint(ScreenMode.MESSAGES)
        assert "back" in hint

    def test_questions_hint_normal(self, screen_renderer):
        screen_renderer._state.qa_expanded = False
        hint = screen_renderer._get_action_hint(ScreenMode.QUESTIONS)
        assert "select" in hint

    def test_questions_hint_expanded(self, screen_renderer):
        screen_renderer._state.qa_expanded = True
        hint = screen_renderer._get_action_hint(ScreenMode.QUESTIONS)
        assert "focus" in hint


# ---------------------------------------------------------------------------
# ScreenRenderer -- screen indicator
# ---------------------------------------------------------------------------

class TestScreenRendererScreenIndicator:
    """Test screen group indicator drawing."""

    def test_draw_screen_indicator_single(self, screen_renderer):
        """Single screen group shows just group name."""
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_screen_indicator(draw, ScreenMode.FACE)
        # Should not crash; face is alone in home group

    def test_draw_screen_indicator_multi(self, screen_renderer):
        """Multi-screen group shows position indicator."""
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_screen_indicator(draw, ScreenMode.SENSORS)
        # Should not crash; sensors is in info group with position


# ---------------------------------------------------------------------------
# ScreenRenderer -- status bar
# ---------------------------------------------------------------------------

class TestScreenRendererStatusBar:
    """Test status bar drawing."""

    def test_draw_status_bar_wifi_connected(self, screen_renderer):
        screen_renderer._state.wifi_connected = True
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_status_bar(draw)
        # Should draw green indicators in top-right

    def test_draw_status_bar_wifi_disconnected(self, screen_renderer):
        screen_renderer._state.wifi_connected = False
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_status_bar(draw)
        # Should draw red X in top-right

    def test_draw_status_bar_governance_connected(self, screen_renderer):
        screen_renderer._state.governance_connected = True
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        screen_renderer._draw_status_bar(draw)


# ---------------------------------------------------------------------------
# ScreenRenderer -- loading indicator
# ---------------------------------------------------------------------------

class TestScreenRendererLoadingIndicator:
    """Test loading overlay drawing."""

    def test_loading_indicator_not_loading(self, screen_renderer):
        screen_renderer._state.is_loading = False
        image = Image.new("RGB", (240, 240), (0, 0, 0))
        draw = ImageDraw.Draw(image)
        result = screen_renderer._draw_loading_indicator(draw, image)
        assert result is None

    def test_loading_indicator_active(self, screen_renderer):
        screen_renderer._state.is_loading = True
        screen_renderer._state.loading_start_time = time.time()
        screen_renderer._state.loading_message = "thinking..."
        image = Image.new("RGB", (240, 240), (128, 128, 128))
        result = screen_renderer._draw_loading_indicator(None, image)
        assert result is not None
        assert isinstance(result, Image.Image)


# ---------------------------------------------------------------------------
# ScreenRenderer -- backward compat properties
# ---------------------------------------------------------------------------

class TestScreenRendererBackwardCompat:
    """Test backward-compatibility pass-through properties."""

    def test_canvas_property(self, screen_renderer):
        assert screen_renderer._canvas is screen_renderer.drawing_engine.canvas

    def test_intent_property(self, screen_renderer):
        assert screen_renderer._intent is screen_renderer.drawing_engine.intent

    def test_active_era_property(self, screen_renderer):
        assert screen_renderer._active_era is screen_renderer.drawing_engine.active_era

    def test_drawing_goal_property(self, screen_renderer):
        assert screen_renderer._drawing_goal is screen_renderer.drawing_engine.drawing_goal

    def test_last_anima_property(self, screen_renderer):
        from conftest import make_anima
        anima = make_anima()
        screen_renderer._last_anima = anima
        assert screen_renderer.drawing_engine.last_anima is anima

    def test_mood_tracker_property(self, screen_renderer):
        assert screen_renderer._mood_tracker is screen_renderer.drawing_engine._mood_tracker


class TestScreenRendererPassThrough:
    """Test pass-through methods to DrawingEngine."""

    def test_get_drawing_eisv(self, screen_renderer):
        result = screen_renderer.get_drawing_eisv()
        assert isinstance(result, dict)

    def test_get_current_era(self, screen_renderer):
        result = screen_renderer.get_current_era()
        assert "current_era" in result
        assert "all_eras" in result

    def test_set_era(self, screen_renderer):
        result = screen_renderer.set_era("pointillist")
        assert result["success"] is True


# ---------------------------------------------------------------------------
# ScreenRenderer -- font caching
# ---------------------------------------------------------------------------

class TestScreenRendererFonts:
    """Test font loading and caching."""

    def test_get_fonts_returns_dict(self, screen_renderer):
        fonts = screen_renderer._get_fonts()
        assert isinstance(fonts, dict)
        assert "tiny" in fonts
        assert "small" in fonts
        assert "medium" in fonts
        assert "default" in fonts
        assert "large" in fonts
        assert "title" in fonts

    def test_get_fonts_cached(self, screen_renderer):
        fonts1 = screen_renderer._get_fonts()
        fonts2 = screen_renderer._get_fonts()
        assert fonts1 is fonts2  # Same dict object (cached)

    def test_get_measure_draw_cached(self, screen_renderer):
        d1 = screen_renderer._get_measure_draw()
        d2 = screen_renderer._get_measure_draw()
        assert d1 is d2


# ---------------------------------------------------------------------------
# ScreenRenderer -- messages cache hash
# ---------------------------------------------------------------------------

class TestScreenRendererMessagesCacheHash:
    """Test messages screen cache hash computation."""

    def test_empty_messages(self, screen_renderer):
        h = screen_renderer._get_messages_cache_hash([], 0, None)
        assert "|0|" in h

    def test_different_scroll_different_hash(self, screen_renderer):
        h1 = screen_renderer._get_messages_cache_hash([], 0, None)
        h2 = screen_renderer._get_messages_cache_hash([], 1, None)
        assert h1 != h2

    def test_different_expanded_different_hash(self, screen_renderer):
        h1 = screen_renderer._get_messages_cache_hash([], 0, None)
        h2 = screen_renderer._get_messages_cache_hash([], 0, "msg123")
        assert h1 != h2


# ---------------------------------------------------------------------------
# ScreenRenderer -- render dispatch (smoke tests)
# ---------------------------------------------------------------------------

class TestScreenRendererRenderDispatch:
    """Smoke tests for the main render() method with different modes."""

    @pytest.fixture
    def face_state(self):
        return FaceState(
            eyes=EyeState.NORMAL,
            mouth=MouthState.NEUTRAL,
            tint=(100, 100, 200),
            eye_openness=0.7,
        )

    def test_render_face_mode(self, screen_renderer, face_state):
        """Face mode renders without crash."""
        screen_renderer.set_mode(ScreenMode.FACE)
        screen_renderer.render(face_state=face_state)

    def test_render_notepad_mode(self, screen_renderer):
        """Notepad mode renders without crash."""
        screen_renderer.set_mode(ScreenMode.NOTEPAD)
        from conftest import make_anima
        anima = make_anima()
        screen_renderer.render(anima=anima)

    def test_render_sets_deferred_then_flushes(self, screen_renderer, face_state):
        """Render sets deferred mode and flushes at end."""
        screen_renderer.render(face_state=face_state)
        # After render, deferred should be False (flushed)
        assert screen_renderer._display._deferred is False

    def test_render_stores_governance_agent_id(self, screen_renderer, face_state):
        governance = {"unitares_agent_id": "test-agent-123"}
        screen_renderer.render(face_state=face_state, governance=governance)
        assert screen_renderer._unitares_agent_id == "test-agent-123"

    def test_render_governance_pause(self, screen_renderer, face_state):
        governance = {"action": "pause", "source": "unitares_ex"}
        screen_renderer.render(face_state=face_state, governance=governance)
        assert screen_renderer._state.governance_paused is True

    def test_render_governance_proceed(self, screen_renderer, face_state):
        screen_renderer._state.governance_paused = True
        governance = {"action": "proceed", "source": "unitares"}
        screen_renderer.render(face_state=face_state, governance=governance)
        assert screen_renderer._state.governance_paused is False

    def test_sourceless_verdict_changes_nothing(self, screen_renderer, face_state):
        """Neither local nor UNITARES: no authority to set or clear a pause."""
        for paused in (True, False):
            for action in ("pause", "proceed", "guide"):
                screen_renderer._state.governance_paused = paused
                screen_renderer.render(face_state=face_state, governance={"action": action})
                assert screen_renderer._state.governance_paused is paused, (paused, action)

    def test_render_governance_guide_clears_pause(self, screen_renderer, face_state):
        """guide is a non-blocking UNITARES verdict: it clears a pause."""
        screen_renderer._state.governance_paused = True
        governance = {"action": "guide", "source": "unitares_ex"}
        screen_renderer.render(face_state=face_state, governance=governance)
        assert screen_renderer._state.governance_paused is False

    def test_local_reading_never_sets_pause(self, screen_renderer, face_state):
        """Even a legacy local "pause" (pre-fix shape) is an offline reading."""
        for action in ("pause", "halt", "reject", "guide", "proceed"):
            screen_renderer._state.governance_paused = False
            governance = {"action": action, "source": "local", "margin": "critical"}
            screen_renderer.render(face_state=face_state, governance=governance)
            assert screen_renderer._state.governance_paused is False, action
            assert screen_renderer._state.governance_offline is True
            assert screen_renderer._state.governance_offline_reading == "local critical"

    def test_offline_marker_without_source_is_offline(self, screen_renderer, face_state):
        governance = {"action": "pause", "offline": True}
        screen_renderer.render(face_state=face_state, governance=governance)
        assert screen_renderer._state.governance_paused is False
        assert screen_renderer._state.governance_offline is True
        assert screen_renderer._state.governance_offline_reading == "local"

    def test_local_reading_does_not_clear_a_unitares_pause(self, screen_renderer, face_state):
        """An offline reading has no authority over a server pause either way."""
        screen_renderer.render(
            face_state=face_state,
            governance={"action": "pause", "source": "unitares", "reason": "agent_paused"},
        )
        assert screen_renderer._state.governance_paused is True
        screen_renderer.render(
            face_state=face_state,
            governance={"action": "proceed", "source": "local", "margin": "comfortable"},
        )
        assert screen_renderer._state.governance_paused is True
        assert screen_renderer._state.governance_offline is True
        # UNITARES answers again: offline clears, and its verdict decides.
        screen_renderer.render(
            face_state=face_state,
            governance={"action": "proceed", "source": "unitares_ex"},
        )
        assert screen_renderer._state.governance_paused is False
        assert screen_renderer._state.governance_offline is False
        assert screen_renderer._state.governance_offline_reading == ""

    def test_unitares_pause_sets_pause(self, screen_renderer, face_state):
        screen_renderer.render(
            face_state=face_state,
            governance={"action": "pause", "source": "unitares_ex"},
        )
        assert screen_renderer._state.governance_paused is True
        assert screen_renderer._state.governance_offline is False


class TestNotepadGovernanceDisplay:
    """The notepad keeps drawing offline; only a UNITARES pause stops it."""

    def _drawn_texts(self, screen_renderer, monkeypatch):
        from PIL import ImageDraw

        texts = []
        real_text = ImageDraw.ImageDraw.text

        def spy(self, xy, text, *args, **kwargs):
            texts.append(text)
            return real_text(self, xy, text, *args, **kwargs)

        monkeypatch.setattr(ImageDraw.ImageDraw, "text", spy)
        return texts

    def test_offline_notepad_keeps_drawing_and_labels_offline(self, screen_renderer, monkeypatch):
        from conftest import make_anima

        screen_renderer._apply_governance_verdict(
            {"action": "guide", "source": "local", "offline": True, "margin": "warning"}
        )
        texts = self._drawn_texts(screen_renderer, monkeypatch)
        drew = MagicMock()
        monkeypatch.setattr(screen_renderer, "_lumen_draw", drew)
        screen_renderer._render_notepad(make_anima())

        assert drew.called, "drawing must continue while offline"
        assert any("offline" in t and "local warning" in t for t in texts), texts
        assert not any("Paused" in t for t in texts), texts

    def test_offline_label_is_not_baked_into_the_cached_canvas(self, screen_renderer, monkeypatch):
        from conftest import make_anima

        monkeypatch.setattr(screen_renderer, "_lumen_draw", MagicMock())
        screen_renderer._render_notepad(make_anima())
        cached_before = screen_renderer._canvas._cached_image.copy()
        screen_renderer._apply_governance_verdict({"action": "proceed", "source": "local"})
        screen_renderer._render_notepad(make_anima())
        def _pixels(img):
            fn = getattr(img, "get_flattened_data", None) or img.getdata
            return list(fn())

        assert _pixels(screen_renderer._canvas._cached_image) == _pixels(cached_before)

    def test_unitares_pause_stops_drawing_and_says_so(self, screen_renderer, monkeypatch):
        from conftest import make_anima

        screen_renderer._apply_governance_verdict(
            {"action": "pause", "source": "unitares", "reason": "agent_paused"}
        )
        texts = self._drawn_texts(screen_renderer, monkeypatch)
        drew = MagicMock()
        monkeypatch.setattr(screen_renderer, "_lumen_draw", drew)
        screen_renderer._render_notepad(make_anima())

        assert not drew.called
        assert any("Paused" in t for t in texts), texts
        assert any("UNITARES" in t for t in texts), texts


class TestSlowRenderPhaseBreakdown:
    """Slow renders (>500ms) should log a phase breakdown so outliers
    reveal whether the hotspot is lock_wait / pre / mode / post / flush."""

    @pytest.fixture
    def face_state(self):
        return FaceState(
            eyes=EyeState.NORMAL,
            mouth=MouthState.NEUTRAL,
            tint=(100, 100, 200),
            eye_openness=0.7,
        )

    def test_slow_render_logs_phase_breakdown(self, screen_renderer, face_state, capsys):
        # Force flush to exceed the 500ms threshold so the log fires
        def slow_flush():
            time.sleep(0.6)

        screen_renderer._display.flush = slow_flush
        screen_renderer.render(face_state=face_state)

        captured = capsys.readouterr()
        assert "Slow render:" in captured.err
        # Phase labels must appear in the breakdown
        for label in ("lock_wait=", "pre=", "mode=", "post=", "flush="):
            assert label in captured.err, f"missing phase '{label}' in: {captured.err}"

    def test_fast_render_emits_no_slow_log(self, screen_renderer, face_state, capsys):
        screen_renderer.render(face_state=face_state)
        captured = capsys.readouterr()
        assert "Slow render:" not in captured.err


class TestSparklineSegments:
    """A missing reading leaves a gap; it is never drawn as 0."""

    def test_full_history_is_one_segment(self):
        segs = _sparkline_segments([20.0, 21.0, 22.0], 0, 10, 0, 8)
        assert len(segs) == 1
        assert len(segs[0]) == 3

    def test_none_splits_the_line_instead_of_dropping_to_zero(self):
        values = [20.0, 21.0, None, 22.0, 23.0]
        segs = _sparkline_segments(values, 0, 40, 0, 8)
        assert len(segs) == 2
        # Scaling uses only present values: 20 is the bottom (y=8), 23 the top.
        ys = [y for seg in segs for _, y in seg]
        assert max(ys) == 8
        assert min(ys) == 0

    def test_dead_sensor_draws_nothing(self):
        assert _sparkline_segments([None] * 6, 0, 40, 0, 8) == []

    def test_isolated_point_is_dropped(self):
        segs = _sparkline_segments([20.0, None, 21.0, 22.0], 0, 30, 0, 8)
        assert len(segs) == 1
        assert len(segs[0]) == 2

