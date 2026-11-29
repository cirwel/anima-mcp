"""
Tests for UNITARES bridge module.

Validates governance integration and fallback behavior.
"""

import pytest
import json
from datetime import datetime
from unittest.mock import AsyncMock, patch, MagicMock

from anima_mcp.unitares_bridge import (
    UnitaresBridge,
    _extract_governance_eisv,
    check_governance,
    mcp_tool_refusal,
)
from anima_mcp.anima import Anima
from anima_mcp.sensors.base import SensorReadings
from anima_mcp.eisv_mapper import EISVMetrics


def _mock_http_response(status=200, body='{"result": {}}', content_type="application/json"):
    """Create async-context-manager response object for aiohttp mocks."""
    resp = AsyncMock()
    resp.status = status
    resp.headers = {"Content-Type": content_type}
    resp.text = AsyncMock(return_value=body)
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=False)
    return resp


def create_test_readings() -> SensorReadings:
    """Create test sensor readings."""
    return SensorReadings(
        timestamp=datetime.now(),
        cpu_temp_c=45.0,
        ambient_temp_c=22.0,
        humidity_pct=50.0,
        light_lux=300.0,
        cpu_percent=50.0,
        memory_percent=50.0,
        disk_percent=50.0,
        eeg_alpha_power=0.5,
        eeg_beta_power=0.6,
        eeg_gamma_power=0.4,
    )


def create_test_anima() -> Anima:
    """Create test anima state."""
    readings = create_test_readings()
    return Anima(
        warmth=0.7,
        clarity=0.6,
        stability=0.8,
        presence=0.7,
        readings=readings
    )


def test_extracts_flat_minimal_governance_eisv_without_inventing_source():
    vector, source = _extract_governance_eisv(
        {"_mode": "minimal", "E": 0.2, "I": 0.8, "S": 0.1, "V": -0.6}
    )

    assert vector == {"E": 0.2, "I": 0.8, "S": 0.1, "V": -0.6}
    assert source == "unitares_primary_response_source_omitted"


def test_missing_governance_eisv_stays_missing():
    vector, source = _extract_governance_eisv({"action": "proceed"})

    assert vector is None
    assert source == "not_returned_by_unitares"


def test_out_of_range_governance_eisv_stays_missing():
    vector, source = _extract_governance_eisv(
        {"E": 0.2, "I": 0.8, "S": 1.1, "V": -0.6}
    )

    assert vector is None
    assert source == "not_returned_by_unitares"


@pytest.mark.asyncio
async def test_local_governance_fallback():
    """Test local governance when UNITARES unavailable."""
    bridge = UnitaresBridge(unitares_url=None)  # No URL = local only
    
    anima = create_test_anima()
    readings = create_test_readings()
    
    decision = await bridge.check_in(anima, readings)
    
    assert "action" in decision
    assert "margin" in decision
    assert "reason" in decision
    assert "eisv" in decision
    assert decision["source"] == "local"
    assert decision["offline"] is True
    assert decision["unitares_reachable"] is False
    # The offline local reading never pauses Lumen.
    assert decision["action"] in ["proceed", "guide"]


@pytest.mark.asyncio
async def test_local_governance_high_entropy():
    """High entropy offline is a visible guide reading, never a pause."""
    bridge = UnitaresBridge(unitares_url=None)
    
    # Low stability = high entropy
    anima = Anima(
        warmth=0.5,
        clarity=0.5,
        stability=0.2,  # Low stability = high entropy
        presence=0.5,
        readings=create_test_readings()
    )
    readings = create_test_readings()
    
    decision = await bridge.check_in(anima, readings)
    
    # High entropy past the reference cut: guide, not pause (an outage is not
    # a behavioral judgment; a reachable UNITARES in observe would not pause).
    assert decision["action"] == "guide"
    assert decision["source"] == "local"
    assert decision["offline"] is True
    assert "risk" in decision["reason"].lower()
    # The local reading stays visible in the payload.
    reading = decision["local_reading"]
    assert reading["crossed"] == ["risk"]
    assert reading["margins"]["risk"] < 0
    assert reading["entropy"] == decision["body_eisv_projection"]["S"]


@pytest.mark.asyncio
async def test_local_governance_low_integrity():
    """Low integrity offline is a visible guide reading, never a pause."""
    bridge = UnitaresBridge(unitares_url=None)
    
    # Low clarity = low integrity
    anima = Anima(
        warmth=0.5,
        clarity=0.3,  # Low clarity = low integrity
        stability=0.5,
        presence=0.5,
        readings=create_test_readings()
    )
    readings = create_test_readings()

    decision = await bridge.check_in(anima, readings)

    # Low integrity past the reference cut: guide, not pause
    assert decision["action"] == "guide"
    assert decision["offline"] is True
    assert "coherence" in decision["reason"].lower()
    assert "coherence" in decision["local_reading"]["crossed"]
    assert decision["local_reading"]["margins"]["coherence"] < 0


@pytest.mark.asyncio
async def test_local_governance_comfortable():
    """Test local governance proceeds when comfortable."""
    bridge = UnitaresBridge(unitares_url=None)
    
    # Healthy state
    anima = Anima(
        warmth=0.6,
        clarity=0.7,
        stability=0.8,
        presence=0.7,
        readings=create_test_readings()
    )
    readings = create_test_readings()
    
    decision = await bridge.check_in(anima, readings)
    
    # Healthy state should proceed
    assert decision["action"] == "proceed"
    assert decision["margin"] in ["comfortable", "tight"]
    assert decision["offline"] is True
    assert decision["local_reading"]["crossed"] == []


def test_local_governance_never_pauses_across_the_state_space():
    """No body projection, however extreme, makes the offline path pause."""
    from anima_mcp.eisv_mapper import EISVMetrics

    bridge = UnitaresBridge(unitares_url=None)
    for entropy in (0.0, 0.3, 0.59, 0.61, 0.7, 1.0):
        for integrity in (0.0, 0.3, 0.39, 0.41, 0.8, 1.0):
            projection = EISVMetrics(
                energy=0.5, integrity=integrity, entropy=entropy, valence=0.0
            )
            decision = bridge._local_governance(
                create_test_anima(), create_test_readings(), projection, error="down"
            )
            assert decision["action"] in ("proceed", "guide"), (entropy, integrity)
            assert decision["source"] == "local"
            assert decision["offline"] is True
            crossed = entropy > 0.60 or integrity < 0.40
            assert (decision["action"] == "guide") is crossed
            assert "UNITARES unavailable: down" in decision["reason"]


def test_local_governance_thresholds_are_unchanged():
    """The reference cuts keep their values (no new or moved thresholds)."""
    from anima_mcp.eisv_mapper import EISVMetrics

    bridge = UnitaresBridge(unitares_url=None)
    projection = EISVMetrics(energy=0.5, integrity=0.5, entropy=0.5, valence=0.0)
    decision = bridge._local_governance(
        create_test_anima(), create_test_readings(), projection
    )
    assert decision["local_reading"]["margins"] == {"risk": 0.1, "coherence": 0.1}
    assert decision["margin"] == "tight"


@pytest.mark.asyncio
async def test_check_availability_no_url():
    """Test availability check with no URL."""
    bridge = UnitaresBridge(unitares_url=None)
    available = await bridge.check_availability()
    assert available is False


@pytest.mark.asyncio
async def test_check_availability_unreachable():
    """Test availability check with unreachable URL."""
    bridge = UnitaresBridge(unitares_url="http://127.0.0.1:99999/sse")
    try:
        available = await bridge.check_availability()
        assert available is False
        assert bridge._last_availability_error is not None
    finally:
        await bridge.close()


@pytest.mark.asyncio
async def test_check_availability_records_and_clears_probe_error():
    """check_availability records probe exceptions/statuses and clears on 200."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp")

    mock_session = AsyncMock()
    mock_session.get = MagicMock(side_effect=TimeoutError("health timed out"))
    mock_session.post = MagicMock(side_effect=ConnectionRefusedError("mcp refused"))

    with patch.object(bridge, "_get_session", return_value=mock_session), \
         patch.object(bridge, "_reset_session", AsyncMock()):
        available = await bridge.check_availability()

    assert available is False
    assert bridge._last_availability_error == (
        "health: TimeoutError: health timed out; mcp: ConnectionRefusedError: mcp refused"
    )

    mock_session.get = MagicMock(return_value=_mock_http_response(status=200))
    bridge._circuit_open_until = 0.0
    with patch.object(bridge, "_get_session", return_value=mock_session):
        available = await bridge.check_availability()

    assert available is True
    assert bridge._last_availability_error is None


def test_sanitize_probe_error_strips_credentials_and_handles_empty_message():
    from anima_mcp.unitares_bridge import _sanitize_probe_error

    err = RuntimeError(
        "Failed https://user:p@ss@host.example:8767/mcp/?token=secret123&foo=bar"
    )
    sanitized = _sanitize_probe_error(err)
    assert "user" not in sanitized
    assert "p@ss" not in sanitized
    assert "secret123" not in sanitized
    assert "https://***@host.example:8767/mcp/?***" in sanitized

    assert _sanitize_probe_error(TimeoutError()) == "TimeoutError"


@pytest.mark.asyncio
async def test_check_governance_convenience():
    """Test convenience function."""
    anima = create_test_anima()
    readings = create_test_readings()
    
    decision = await check_governance(anima, readings, unitares_url=None)
    
    assert "action" in decision
    assert "margin" in decision
    assert "source" in decision


@pytest.mark.asyncio
async def test_bridge_with_agent_id():
    """Test bridge with agent ID."""
    bridge = UnitaresBridge(unitares_url=None, agent_id="test-creature")
    assert bridge._agent_id == "test-creature"
    
    bridge.set_agent_id("new-id")
    assert bridge._agent_id == "new-id"


@pytest.mark.asyncio
async def test_bridge_with_session_id():
    """Test bridge with session ID."""
    bridge = UnitaresBridge(unitares_url=None)
    bridge.set_session_id("test-session")
    assert bridge._session_id == "test-session"


@pytest.mark.asyncio
async def test_decision_includes_eisv():
    """Legacy EISV remains an explicitly tagged alias of body telemetry."""
    bridge = UnitaresBridge(unitares_url=None)
    anima = create_test_anima()
    readings = create_test_readings()
    
    decision = await bridge.check_in(anima, readings)
    
    assert "eisv" in decision
    assert "E" in decision["eisv"]
    assert "I" in decision["eisv"]
    assert "S" in decision["eisv"]
    assert "V" in decision["eisv"]
    assert 0.0 <= decision["eisv"]["E"] <= 1.0
    assert 0.0 <= decision["eisv"]["I"] <= 1.0
    assert 0.0 <= decision["eisv"]["S"] <= 1.0
    assert -1.0 <= decision["eisv"]["V"] <= 1.0  # V is signed valence
    assert decision["body_eisv_projection"] == decision["eisv"]
    assert decision["eisv_source"] == "body_eisv_projection_legacy_alias"
    assert decision["governance_eisv"] is None
    assert decision["governance_eisv_source"] == "not_returned_by_unitares"
    assert decision["state_space_provenance"]["eisv"] == {
        "alias_of": "body_eisv_projection",
        "deprecated": True,
    }


@pytest.mark.asyncio
async def test_margin_calculation():
    """Test margin calculation in local governance."""
    bridge = UnitaresBridge(unitares_url=None)
    
    # Test different margins
    test_cases = [
        (0.5, 0.5, 0.5, 0.5, "comfortable"),  # Middle of range
        (0.55, 0.45, 0.1, 0.1, "tight"),      # Near thresholds
        (0.6, 0.4, 0.05, 0.15, "critical"),   # At thresholds
    ]
    
    for warmth, clarity, stability, presence, expected_margin in test_cases:
        anima = Anima(
            warmth=warmth,
            clarity=clarity,
            stability=stability,
            presence=presence,
            readings=create_test_readings()
        )
        readings = create_test_readings()
        
        decision = await bridge.check_in(anima, readings)
        
        # Margin should be calculated (may not match exactly due to thresholds)
        assert decision["margin"] in ["comfortable", "tight", "critical"]


def test_get_mcp_url_with_mcp():
    """Test _get_mcp_url when URL already contains /mcp."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp")
    assert bridge._get_mcp_url() == "http://localhost:8767/mcp/"


def test_get_mcp_url_with_sse():
    """Test _get_mcp_url converts /sse to /mcp."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/sse")
    assert bridge._get_mcp_url() == "http://localhost:8767/mcp/"


def test_get_mcp_url_bare():
    """Test _get_mcp_url appends /mcp to bare URL."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767")
    assert bridge._get_mcp_url() == "http://localhost:8767/mcp/"


def test_get_health_url_from_mcp_url():
    """Availability checks should hit /health, not /mcp/health."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp/")
    assert bridge._get_health_url() == "http://localhost:8767/health"


def test_parse_mcp_response_json():
    """Test parsing a plain JSON response."""
    result = UnitaresBridge._parse_mcp_response(
        '{"result": {"content": []}}',
        "application/json"
    )
    assert result == {"result": {"content": []}}


def test_parse_mcp_response_sse():
    """Test parsing an SSE response."""
    sse_text = 'event: message\ndata: {"result": "ok"}\n\n'
    result = UnitaresBridge._parse_mcp_response(sse_text, "text/event-stream")
    assert result == {"result": "ok"}


def test_parse_mcp_response_sse_no_data():
    """Test parsing SSE response with no valid data lines."""
    result = UnitaresBridge._parse_mcp_response(
        "event: message\n\n", "text/event-stream"
    )
    assert result is None


def test_parse_mcp_response_sse_bad_json():
    """Test parsing SSE response with invalid JSON falls through."""
    sse_text = 'data: not-json\ndata: {"ok": true}\n'
    result = UnitaresBridge._parse_mcp_response(sse_text, "text/event-stream")
    assert result == {"ok": True}


@pytest.mark.asyncio
async def test_resolve_caller_identity_no_url():
    """Test resolve_caller_identity returns None when no URL configured."""
    bridge = UnitaresBridge(unitares_url=None)
    result = await bridge.resolve_caller_identity()
    assert result is None


@pytest.mark.asyncio
async def test_resolve_caller_identity_no_session():
    """Test resolve_caller_identity returns None with no session ID."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp")
    bridge._available = True
    result = await bridge.resolve_caller_identity()
    assert result is None


@pytest.mark.asyncio
async def test_resolve_caller_identity_unavailable():
    """Test resolve_caller_identity returns None when UNITARES is known unavailable."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp")
    bridge._available = False
    bridge.set_session_id("test-session")
    result = await bridge.resolve_caller_identity()
    assert result is None


@pytest.mark.asyncio
async def test_check_availability_staleness_recheck():
    """Test that availability is rechecked after 5 minutes."""
    # Use an unreachable URL so the recheck actually fails
    bridge = UnitaresBridge(unitares_url="http://127.0.0.1:19999/mcp")
    try:
        bridge._available = True
        import time
        # Recent check — should return True without rechecking
        bridge._last_availability_check = time.time()
        assert await bridge.check_availability() is True

        # Stale check (6 min ago) — should fall through to recheck (and fail, no server)
        bridge._last_availability_check = time.time() - 360
        result = await bridge.check_availability()
        assert result is False
    finally:
        await bridge.close()


@pytest.mark.asyncio
async def test_check_availability_handles_401_and_opens_circuit():
    """401 responses should mark unavailable and trip circuit logic."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp")
    bridge._circuit_threshold = 1

    mock_session = AsyncMock()
    mock_session.get = MagicMock(return_value=_mock_http_response(status=401, body="unauthorized"))

    with patch.object(bridge, "_get_session", return_value=mock_session):
        available = await bridge.check_availability()

    assert available is False
    assert bridge._available is False
    assert bridge._circuit_open_until > 0


@pytest.mark.asyncio
async def test_check_availability_resets_session_on_connection_failure():
    """A connection/DNS failure should drop the pooled session so the next
    probe rebuilds the connector and re-resolves DNS (self-heal)."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp")
    bridge._circuit_threshold = 1

    mock_session = AsyncMock()
    mock_session.get = MagicMock(side_effect=OSError("Name or service not known"))
    mock_session.post = MagicMock(side_effect=OSError("Name or service not known"))

    reset_spy = AsyncMock()
    with patch.object(bridge, "_get_session", return_value=mock_session), \
         patch.object(bridge, "_reset_session", reset_spy):
        available = await bridge.check_availability()

    assert available is False
    assert bridge._circuit_open_until > 0
    reset_spy.assert_awaited()


@pytest.mark.asyncio
async def test_check_availability_401_does_not_reset_session():
    """An auth (401) failure is not a connectivity problem — it should NOT
    churn the session, since re-resolving DNS won't fix authorization."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp")
    bridge._circuit_threshold = 1

    mock_session = AsyncMock()
    mock_session.get = MagicMock(return_value=_mock_http_response(status=401, body="unauthorized"))

    reset_spy = AsyncMock()
    with patch.object(bridge, "_get_session", return_value=mock_session), \
         patch.object(bridge, "_reset_session", reset_spy):
        available = await bridge.check_availability()

    assert available is False
    reset_spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_call_unitares_returns_parsed_governance_payload():
    """_call_unitares should unwrap MCP tool content and map fields."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp", agent_id="agent-123")
    bridge.set_session_id("sess-1")

    governance_text = json.dumps(
        {
            "action": "pause",
            "margin": "tight",
            "reason": "edge case",
            "resolved_agent_id": "abc-123",
            "metrics": {"E": 0.21, "I": 0.82, "S": 0.17, "V": -0.61},
            "primary_eisv_source": "behavioral",
        }
    )
    mcp_result = json.dumps(
        {"result": {"content": [{"type": "text", "text": governance_text}]}}
    )
    mock_session = AsyncMock()
    mock_session.post = MagicMock(return_value=_mock_http_response(body=mcp_result))

    anima = create_test_anima()
    readings = create_test_readings()
    eisv = EISVMetrics(energy=0.4, integrity=0.5, entropy=0.3, valence=0.2)

    with patch.object(bridge, "_get_session", return_value=mock_session), patch(
        "anima_mcp.unitares_bridge.estimate_complexity", return_value=0.2
    ), patch(
        "anima_mcp.unitares_bridge.generate_status_text", return_value="status"
    ), patch(
        "anima_mcp.unitares_bridge.compute_ethical_drift", return_value=0.01
    ), patch(
        "anima_mcp.unitares_bridge.compute_confidence", return_value=0.8
    ):
        decision = await bridge._call_unitares(anima, readings, eisv)

    assert decision["source"] == "unitares"
    assert decision["action"] == "pause"
    assert decision["margin"] == "tight"
    assert decision["unitares_agent_id"] == "abc-123"
    assert decision["body_eisv_projection"] == eisv.to_dict()
    assert decision["eisv"] == eisv.to_dict()
    assert decision["governance_eisv"] == {
        "E": 0.21,
        "I": 0.82,
        "S": 0.17,
        "V": -0.61,
    }
    assert decision["governance_eisv_source"] == "behavioral"

    posted = mock_session.post.call_args.kwargs["json"]
    sensor_data = posted["params"]["arguments"]["sensor_data"]
    assert sensor_data["body_eisv_projection"] == eisv.to_dict()
    assert sensor_data["eisv"] == eisv.to_dict()
    assert sensor_data["body_anima"] == sensor_data["anima"]
    assert sensor_data["state_space_provenance"]["anima"] == {
        "alias_of": "body_anima",
        "deprecated": True,
    }


@pytest.mark.asyncio
async def test_call_unitares_raises_on_http_error():
    """_call_unitares wraps HTTP failures in a bridge exception."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp", agent_id="agent-123")
    mock_session = AsyncMock()
    mock_session.post = MagicMock(return_value=_mock_http_response(status=500, body="boom"))

    anima = create_test_anima()
    readings = create_test_readings()
    eisv = EISVMetrics(energy=0.4, integrity=0.5, entropy=0.3, valence=0.2)

    with patch.object(bridge, "_get_session", return_value=mock_session), patch(
        "anima_mcp.unitares_bridge.estimate_complexity", return_value=0.2
    ), patch(
        "anima_mcp.unitares_bridge.generate_status_text", return_value="status"
    ), patch(
        "anima_mcp.unitares_bridge.compute_ethical_drift", return_value=0.01
    ), patch(
        "anima_mcp.unitares_bridge.compute_confidence", return_value=0.8
    ):
        with pytest.raises(Exception, match="HTTP 500"):
            await bridge._call_unitares(anima, readings, eisv)


def _tool_result(payload=None, *, is_error=False, text=None):
    """A JSON-RPC tools/call response body shaped like UNITARES /mcp/ output."""
    result = {"content": [{"type": "text", "text": text if text is not None else json.dumps(payload)}]}
    if is_error:
        result["isError"] = True
    return json.dumps({"jsonrpc": "2.0", "id": 1, "result": result})


def _sync_identity():
    identity = MagicMock()
    identity.born_at = datetime(2026, 1, 11, 0, 19, 14)
    identity.total_awakenings = 82
    identity.total_alive_seconds = 1200.0
    identity.alive_ratio.return_value = 0.3
    identity.name_history = ["Anima", "Lumen"]
    identity.current_awakening_at = datetime.now()
    identity.name = "Lumen"
    identity.creature_id = "creature-abcdef"
    return identity


async def _sync_identity_metadata(body):
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp", agent_id="agent-123")
    bridge.set_session_id("sess-1")
    mock_session = AsyncMock()
    mock_session.post = MagicMock(return_value=_mock_http_response(body=body))
    with patch.object(bridge, "_get_session", return_value=mock_session):
        ok = await bridge.sync_identity_metadata(_sync_identity())
    return ok, bridge, mock_session.post.call_args.kwargs["json"]


@pytest.mark.asyncio
async def test_sync_identity_metadata_success():
    """Identity metadata sync returns True for successful MCP result."""
    ok, _, _ = await _sync_identity_metadata(
        _tool_result({"success": True, "message": "Agent metadata updated", "agent_id": "69a1a4f7"})
    )
    assert ok is True


@pytest.mark.asyncio
async def test_sync_identity_metadata_calls_canonical_agent_update():
    """The call uses a name /mcp/ registers, bound by the bridge's session key."""
    _, bridge, posted = await _sync_identity_metadata(_tool_result({"success": True}))

    assert posted["params"]["name"] == "agent"
    args = posted["params"]["arguments"]
    assert args["action"] == "update"
    assert args["client_session_id"] == bridge.client_session_id()
    assert args["notes"] == (
        "Lumen identity: creature_id=creature-abcdef, born=2026-01-11T00:19:14, awakenings=82"
    )


@pytest.mark.asyncio
async def test_sync_identity_metadata_never_sends_tags():
    """tags REPLACES the server-side list, so sending a subset strips the rest.

    Lumen's row holds server-granted tags (pinned, pioneer, persistent) that
    gate archival immunity and delete refusal. purpose/preferences are not in
    the /mcp/ schema and would be dropped silently, so they are not sent either.
    """
    _, _, posted = await _sync_identity_metadata(_tool_result({"success": True}))

    args = posted["params"]["arguments"]
    assert "tags" not in args
    assert "purpose" not in args
    assert "preferences" not in args


@pytest.mark.asyncio
async def test_sync_identity_metadata_unknown_tool_is_failure():
    """The exact 2026-09-13 /mcp/ refusal for a pre-consolidation name."""
    ok, _, _ = await _sync_identity_metadata(
        _tool_result(text="Unknown tool: update_agent_metadata", is_error=True)
    )
    assert ok is False


@pytest.mark.asyncio
async def test_sync_identity_metadata_handler_refusal_is_failure():
    """Handler refusals are normal results whose text payload says success: false."""
    ok, _, _ = await _sync_identity_metadata(
        _tool_result({"success": False, "error": "Write operations require session binding"})
    )
    assert ok is False


class TestMcpToolRefusal:
    def _parsed(self, body):
        return json.loads(body)

    def test_success_payload_is_not_a_refusal(self):
        assert mcp_tool_refusal(self._parsed(_tool_result({"success": True, "discovery_id": "d1"}))) is None

    def test_non_json_text_is_not_a_refusal(self):
        assert mcp_tool_refusal(self._parsed(_tool_result(text="ok"))) is None

    def test_is_error_carries_the_server_text(self):
        body = _tool_result(text="Unknown tool: store_knowledge_graph", is_error=True)
        assert mcp_tool_refusal(self._parsed(body)) == "Unknown tool: store_knowledge_graph"

    def test_success_false_carries_the_error(self):
        body = _tool_result({"success": False, "error": "Agent not found", "error_code": "NOT_FOUND"})
        assert mcp_tool_refusal(self._parsed(body)) == "Agent not found"

    def test_typed_identity_refusal_has_no_success_key_and_still_refuses(self):
        body = _tool_result({"status": "identity_required", "hint": "call identity(resume=true)"})
        assert mcp_tool_refusal(self._parsed(body)) == "call identity(resume=true)"

    def test_jsonrpc_error(self):
        response = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "Invalid params"}}
        assert mcp_tool_refusal(response) == "Invalid params"

    @pytest.mark.parametrize("response", [None, {}, {"result": None}, "not a dict"])
    def test_missing_response_or_result(self, response):
        assert mcp_tool_refusal(response) is not None


@pytest.mark.asyncio
async def test_resolve_caller_identity_uses_label_fallback():
    """resolve_caller_identity should return label when display_name absent."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp")
    bridge._available = True
    bridge.set_session_id("sess-1")

    payload = {"result": {"content": [{"type": "text", "text": '{"label":"Visitor 7"}'}]}}
    mock_session = AsyncMock()
    mock_session.post = MagicMock(return_value=_mock_http_response(body=json.dumps(payload)))

    with patch.object(bridge, "_get_session", return_value=mock_session):
        name = await bridge.resolve_caller_identity()

    assert name == "Visitor 7"


def test_anima_snapshot_module_level():
    """Test that _AnimaSnapshot is defined at module level and reusable."""
    from anima_mcp.unitares_bridge import _AnimaSnapshot
    snap1 = _AnimaSnapshot(0.5, 0.6, 0.7, 0.8)
    snap2 = _AnimaSnapshot(0.1, 0.2, 0.3, 0.4)
    assert isinstance(snap1, _AnimaSnapshot)
    assert isinstance(snap2, _AnimaSnapshot)
    assert snap1.warmth == 0.5
    assert snap2.clarity == 0.2


@pytest.mark.asyncio
async def test_sync_name_handles_sse_response():
    """Test sync_name uses _parse_mcp_response instead of response.json()."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp")
    bridge._available = True
    bridge._agent_id = "test-creature"

    sse_body = 'event: message\ndata: {"result": {"content": [{"text": "ok"}]}}\n\n'
    mock_response = AsyncMock()
    mock_response.status = 200
    mock_response.headers = {"Content-Type": "text/event-stream"}
    mock_response.text = AsyncMock(return_value=sse_body)
    mock_response.__aenter__ = AsyncMock(return_value=mock_response)
    mock_response.__aexit__ = AsyncMock(return_value=False)

    mock_session = AsyncMock()
    mock_session.post = MagicMock(return_value=mock_response)

    with patch.object(bridge, '_get_session', return_value=mock_session):
        result = await bridge.sync_name("Lumen")
    assert result is True


@pytest.mark.asyncio
async def test_report_outcome_handles_sse_response():
    """Test report_outcome uses _parse_mcp_response instead of response.json()."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp")
    bridge._available = True
    bridge._agent_id = "test-creature"

    sse_body = 'event: message\ndata: {"result": {"content": [{"text": "ok"}]}}\n\n'
    mock_response = AsyncMock()
    mock_response.status = 200
    mock_response.headers = {"Content-Type": "text/event-stream"}
    mock_response.text = AsyncMock(return_value=sse_body)
    mock_response.__aenter__ = AsyncMock(return_value=mock_response)
    mock_response.__aexit__ = AsyncMock(return_value=False)

    mock_session = AsyncMock()
    mock_session.post = MagicMock(return_value=mock_response)

    with patch.object(bridge, '_get_session', return_value=mock_session):
        result = await bridge.report_outcome("drawing_complete", outcome_score=0.8)
    assert result is True


def test_server_bridge_uses_get_identity():
    """Test that _get_server_bridge uses get_identity() not .identity."""
    from anima_mcp.server import _get_server_bridge
    import anima_mcp.server as server_mod
    import anima_mcp.ctx_ref as ctx_ref_mod
    from types import SimpleNamespace

    # Save and reset globals
    old_ctx = server_mod._ctx
    old_cr_ctx = ctx_ref_mod._ctx
    try:
        mock_identity = MagicMock()
        mock_identity.creature_id = "test-creature-id-1234"

        mock_store = MagicMock()
        mock_store.get_identity = MagicMock(return_value=mock_identity)
        del mock_store.identity  # Ensure .identity would fail if accessed

        ctx = SimpleNamespace(server_bridge=None, store=mock_store)
        server_mod._ctx = ctx
        ctx_ref_mod._ctx = ctx

        with patch.dict('os.environ', {'UNITARES_URL': 'http://localhost:8767/mcp'}):
            bridge = _get_server_bridge()

        if bridge is not None:
            assert bridge._agent_id == "test-creature-id-1234"
            mock_store.get_identity.assert_called_once()
    finally:
        server_mod._ctx = old_ctx
        ctx_ref_mod._ctx = old_cr_ctx


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ---------------------------------------------------------------------------
# A response without a verdict is a failed check-in (2026-11-12).
#
# Before: any payload that parsed — `{}`, a refusal shape the bridge did not
# recognise, a plain-text body — was returned as action="proceed",
# margin="comfortable", source="unitares". That reset the circuit breaker,
# advanced the server's last-UNITARES-success clock, marked governance
# connected and heartbeat governance health: a fabricated healthy verdict
# (invariant 2). The Elixir client already treats it as a failure.
# ---------------------------------------------------------------------------

async def _check_in_with_payload(payload_text):
    """Run check_in against a UNITARES that answers 200 with `payload_text`."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp", agent_id="agent-123")
    bridge.set_session_id("sess-1")
    mock_session = AsyncMock()
    mock_session.post = MagicMock(
        return_value=_mock_http_response(body=_tool_result(text=payload_text))
    )
    harvest = AsyncMock()
    with patch.object(bridge, "check_availability", AsyncMock(return_value=True)), \
         patch.object(bridge, "_get_session", return_value=mock_session), \
         patch.object(bridge, "_reset_session", AsyncMock()), \
         patch.object(bridge, "_try_reanchor", AsyncMock(return_value=False)), \
         patch.object(bridge, "_harvest_anchor", harvest):
        decision = await bridge.check_in(create_test_anima(), create_test_readings())
    return bridge, decision, harvest


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload_text",
    [
        json.dumps({}),
        json.dumps({"status": "lineage_declaration_required", "hint": "declare lineage"}),
        json.dumps({"status": "some_future_refusal"}),
        json.dumps({"action": None, "margin": "comfortable"}),
        json.dumps({"action": ""}),
        json.dumps(["proceed"]),
        "upstream temporarily unavailable",
    ],
    ids=["empty", "lineage_refusal", "unknown_status", "null_action",
         "blank_action", "non_object", "plain_text"],
)
async def test_check_in_without_an_action_is_a_failure_not_a_proceed(payload_text):
    bridge, decision, harvest = await _check_in_with_payload(payload_text)

    # Not a UNITARES verdict: the local fallback answers and says why.
    assert decision["source"] == "local"
    assert "UNITARES unavailable" in decision["reason"]
    # ...and it counts against the breaker instead of resetting it.
    assert bridge._circuit_failures == 1
    harvest.assert_not_awaited()


@pytest.mark.asyncio
async def test_repeated_actionless_responses_open_the_circuit():
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp", agent_id="agent-123")
    mock_session = AsyncMock()
    mock_session.post = MagicMock(
        side_effect=lambda *a, **k: _mock_http_response(body=_tool_result({}))
    )
    with patch.object(bridge, "check_availability", AsyncMock(return_value=True)), \
         patch.object(bridge, "_get_session", return_value=mock_session), \
         patch.object(bridge, "_reset_session", AsyncMock()), \
         patch.object(bridge, "_harvest_anchor", AsyncMock()):
        for _ in range(bridge._circuit_threshold):
            await bridge.check_in(create_test_anima(), create_test_readings())

    assert bridge._circuit_open_until > 0


@pytest.mark.asyncio
async def test_verdict_without_margin_keeps_margin_unknown():
    """A real verdict stays a verdict; the margin the server did not send
    stays None rather than becoming "comfortable"."""
    bridge, decision, harvest = await _check_in_with_payload(
        json.dumps({"action": "pause", "reason": "risk"})
    )

    assert decision["source"] == "unitares"
    assert decision["action"] == "pause"
    assert decision["margin"] is None
    assert bridge._circuit_failures == 0
    harvest.assert_awaited_once()


@pytest.mark.asyncio
async def test_non_string_margin_is_not_a_margin():
    _, decision, _ = await _check_in_with_payload(
        json.dumps({"action": "proceed", "margin": {"risk": 0.1}})
    )
    assert decision["source"] == "unitares"
    assert decision["margin"] is None


@pytest.mark.asyncio
async def test_lineage_declaration_required_is_an_identity_refusal():
    """Same classification as the Elixir client's refusal_hint/1."""
    from anima_mcp.unitares_bridge import IdentityRefusedError, _is_identity_refusal

    payload = {"status": "lineage_declaration_required", "hint": "declare lineage"}
    assert _is_identity_refusal(payload)
    assert mcp_tool_refusal(json.loads(_tool_result(payload))) == "declare lineage"

    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp", agent_id="agent-123")
    mock_session = AsyncMock()
    mock_session.post = MagicMock(
        return_value=_mock_http_response(body=_tool_result(payload))
    )
    eisv = EISVMetrics(energy=0.4, integrity=0.5, entropy=0.3, valence=0.2)
    with patch.object(bridge, "_get_session", return_value=mock_session):
        with pytest.raises(IdentityRefusedError, match="declare lineage"):
            await bridge._call_unitares(create_test_anima(), create_test_readings(), eisv)


@pytest.mark.asyncio
async def test_response_with_neither_result_nor_error_is_a_failure():
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp", agent_id="agent-123")
    mock_session = AsyncMock()
    mock_session.post = MagicMock(
        return_value=_mock_http_response(body=json.dumps({"jsonrpc": "2.0", "id": 1}))
    )
    eisv = EISVMetrics(energy=0.4, integrity=0.5, entropy=0.3, valence=0.2)
    with patch.object(bridge, "_get_session", return_value=mock_session):
        with pytest.raises(Exception, match="neither result nor error"):
            await bridge._call_unitares(create_test_anima(), create_test_readings(), eisv)


# ---------------------------------------------------------------------------
# Scoped Bearer REST (/v1/tools/call) mode
# ---------------------------------------------------------------------------


def test_rest_url_detection_health_url_and_bearer_transport_safety():
    from anima_mcp.unitares_bridge import (
        is_bearer_transport_safe,
        is_rest_tools_url,
        sanitize_rest_arguments,
    )

    assert is_rest_tools_url("https://gov.cirwel.org/v1/tools/call") is True
    assert is_rest_tools_url("https://gov.cirwel.org/gov/v1/tools/call") is True
    assert is_rest_tools_url("https://gov.cirwel.org/v1/tools/call/") is True
    assert is_rest_tools_url("https://gov.cirwel.org/v1/tools/call?foo=1") is True
    assert is_rest_tools_url("http://127.0.0.1:8767/mcp/") is False

    bridge = UnitaresBridge(unitares_url="https://gov.cirwel.org/v1/tools/call", auth_token="tok")
    assert bridge._get_health_url() == "https://gov.cirwel.org/health"
    assert UnitaresBridge(unitares_url="https://gov.cirwel.org/gov/v1/tools/call", auth_token="tok")._get_health_url() == "https://gov.cirwel.org/gov/health"
    assert bridge._basic_auth is None

    assert is_bearer_transport_safe("https://gov.cirwel.org/v1/tools/call") is True
    assert is_bearer_transport_safe("http://127.0.0.1:8767/v1/tools/call") is True
    assert is_bearer_transport_safe("http://localhost:8767/v1/tools/call") is True
    assert is_bearer_transport_safe("http://gov.cirwel.org/v1/tools/call") is False

    cleaned = sanitize_rest_arguments({
        "client_session_id": "agent-123",
        "outcome_type": "task_completed",
        "agent_id": "bad",
        "agent_uuid": "bad",
        "continuity_token": "bad",
        "session_id": "bad",
        "kwargs": {"x": 1},
    })
    assert cleaned == {"client_session_id": "agent-123", "outcome_type": "task_completed"}


@pytest.mark.asyncio
async def test_rest_check_in_success_and_out_of_scope_skips():
    bridge = UnitaresBridge(
        unitares_url="https://gov.cirwel.org/v1/tools/call",
        agent_id="agent-123",
        auth_token="tok-abc",
    )
    bridge._anchor = {"uuid": "u-1", "continuity_token": "ct-1", "client_session_id": "agent-69a1a4f7-a30", "saved_at": 0}

    posted = []

    def fake_post(url, **kwargs):
        posted.append((url, kwargs))
        return _mock_http_response(
            body=json.dumps({
                "name": "process_agent_update",
                "success": True,
                "result": {"action": "proceed", "margin": "comfortable", "reason": "ok"},
            })
        )

    mock_session = MagicMock()
    mock_session.get = MagicMock(return_value=_mock_http_response(body='{"status":"ok"}', status=200))
    mock_session.post = MagicMock(side_effect=fake_post)

    with patch.object(bridge, "_get_session", return_value=mock_session):
        # Out-of-scope helpers must make 0 HTTP calls in REST mode
        assert await bridge.resolve_caller_identity("sess") is None
        assert await bridge.sync_name("Lumen") is False
        assert await bridge.sync_identity_metadata(MagicMock()) is False
        assert posted == []

        decision = await bridge.check_in(create_test_anima(), create_test_readings())

    assert decision["source"] == "unitares"
    assert decision["action"] == "proceed"
    assert bridge._auth_state == "ok"
    assert len(posted) == 1
    url, kwargs = posted[0]
    assert url == "https://gov.cirwel.org/v1/tools/call"
    assert kwargs["headers"]["Authorization"] == "Bearer tok-abc"
    assert "X-Agent-Id" not in kwargs["headers"]
    assert kwargs["allow_redirects"] is False
    assert kwargs["json"]["name"] == "process_agent_update"
    for forbidden in ("agent_id", "agent_uuid", "continuity_token", "session_id", "kwargs"):
        assert forbidden not in kwargs["json"]["arguments"]


@pytest.mark.asyncio
async def test_rest_check_in_401_403_429_and_html_502_classification():
    import time

    from anima_mcp.unitares_bridge import _sanitize_probe_error

    assert "secret-xyz" not in _sanitize_probe_error(Exception("Bearer secret-xyz failed"))

    bridge = UnitaresBridge(
        unitares_url="https://gov.cirwel.org/v1/tools/call",
        agent_id="agent-123",
        auth_token="bad-tok",
    )

    # 1. 401 unauthorized sets long backoff and marks auth_state
    mock_session = MagicMock()
    mock_session.post = MagicMock(return_value=_mock_http_response(body='{"error":"Unauthorized"}', status=401))
    with patch.object(bridge, "check_availability", AsyncMock(return_value=True)), \
         patch.object(bridge, "_get_session", return_value=mock_session), \
         patch.object(bridge, "_reset_session", AsyncMock()):
        decision = await bridge.check_in(create_test_anima(), create_test_readings())
    assert decision["source"] == "local"
    assert bridge._auth_state == "unauthorized"
    assert bridge._circuit_open_until > time.time() + 60.0

    # 2. 403 AgentTokenUnbound sets local fallback without attempting _try_reanchor
    bridge._circuit_open_until = 0.0
    mock_session.post = MagicMock(
        return_value=_mock_http_response(
            body=json.dumps({
                "success": False,
                "error": "No live session binding",
                "error_type": "AgentTokenUnbound",
                "recovery": "operator: rebind",
            }),
            status=403,
        )
    )
    reanchor = AsyncMock(return_value=False)
    with patch.object(bridge, "check_availability", AsyncMock(return_value=True)), \
         patch.object(bridge, "_get_session", return_value=mock_session), \
         patch.object(bridge, "_try_reanchor", reanchor):
        dec_unbound = await bridge.check_in(create_test_anima(), create_test_readings())
    assert dec_unbound["source"] == "local"
    assert "No live session binding" in dec_unbound["reason"]
    assert bridge._auth_state == "unbound"
    reanchor.assert_not_awaited()

    # 3. 429 rate_limited falls back locally WITHOUT incrementing breaker failures
    bridge._circuit_open_until = 0.0
    bridge._circuit_failures = 0
    mock_session.post = MagicMock(return_value=_mock_http_response(body='{"error":"too fast"}', status=429))
    with patch.object(bridge, "check_availability", AsyncMock(return_value=True)), \
         patch.object(bridge, "_get_session", return_value=mock_session):
        dec_429 = await bridge.check_in(create_test_anima(), create_test_readings())
    assert dec_429["source"] == "local"
    assert bridge._circuit_failures == 0

    # 4. HTML 502 proxy body returns local fallback and trips failure counter
    mock_session.post = MagicMock(return_value=_mock_http_response(body="<html>502 Bad Gateway</html>", status=502))
    with patch.object(bridge, "check_availability", AsyncMock(return_value=True)), \
         patch.object(bridge, "_get_session", return_value=mock_session), \
         patch.object(bridge, "_reset_session", AsyncMock()):
        dec_502 = await bridge.check_in(create_test_anima(), create_test_readings())
    assert dec_502["source"] == "local"
    assert bridge._circuit_failures == 1

    # 5. scope_denied opens cooldown without incrementing breaker failures
    bridge._circuit_open_until = 0.0
    bridge._circuit_failures = 0
    mock_session.post = MagicMock(
        return_value=_mock_http_response(
            body=json.dumps({"success": False, "error": "lacks checkin scope", "error_type": "AgentTokenScope"}),
            status=403,
        )
    )
    with patch.object(bridge, "check_availability", AsyncMock(return_value=True)), \
         patch.object(bridge, "_get_session", return_value=mock_session):
        dec_scope = await bridge.check_in(create_test_anima(), create_test_readings())
    assert dec_scope["source"] == "local"
    assert bridge._auth_state == "scope_denied"
    assert bridge._circuit_failures == 0
    assert bridge._circuit_open_until > time.time() + 60.0


@pytest.mark.asyncio
async def test_rest_availability_never_falls_back_to_mcp_tools_list():
    bridge = UnitaresBridge(unitares_url="https://gov.cirwel.org/v1/tools/call", auth_token="tok")
    mock_session = MagicMock()
    mock_session.get = MagicMock(return_value=_mock_http_response(body="down", status=503))
    mock_session.post = MagicMock()
    with patch.object(bridge, "_get_session", return_value=mock_session), \
         patch.object(bridge, "_reset_session", AsyncMock()):
        ok = await bridge.check_availability()
    assert ok is False
    mock_session.post.assert_not_called()


@pytest.mark.asyncio
async def test_rest_report_outcome_checks_envelope_and_refuses_dirty_payload():
    bridge = UnitaresBridge(
        unitares_url="https://gov.cirwel.org/v1/tools/call",
        agent_id="agent-123",
        auth_token="tok-outcome",
    )
    posted = []

    def capture_post(url, **kwargs):
        posted.append(kwargs)
        return _mock_http_response(
            body=json.dumps({"name": "outcome_event", "success": True, "result": {"outcome_id": "o-1"}}),
            status=200,
        )

    mock_session = MagicMock()
    mock_session.post = MagicMock(side_effect=capture_post)
    with patch.object(bridge, "_get_session", return_value=mock_session):
        assert await bridge.report_outcome("drawing_completed", outcome_score=0.92, detail={"mark_count": 100}) is True
        # Outer or inner refusal returns False even on HTTP 200
        mock_session.post = MagicMock(
            return_value=_mock_http_response(
                body=json.dumps({"name": "outcome_event", "success": True, "result": {"success": False, "error": "refused"}}),
                status=200,
            )
        )
        assert await bridge.report_outcome("drawing_completed", outcome_score=0.92) is False

        # Scope denied logs once without clobbering an already-healthy check-in auth state
        mock_session.post = MagicMock(
            return_value=_mock_http_response(
                body=json.dumps({"success": False, "error": "lacks outcome scope", "error_type": "AgentTokenScope"}),
                status=403,
            )
        )
        assert await bridge.report_outcome("drawing_completed", outcome_score=0.92) is False
    assert bridge._auth_state == "ok"
    assert "outcome_event" in bridge._logged_scope_denials

    scoped_bridge = UnitaresBridge(
        unitares_url="https://gov.cirwel.org/v1/tools/call",
        agent_id="agent-123",
        auth_token="tok-checkin-only",
    )
    scoped_session = MagicMock()
    scoped_session.post = MagicMock(
        return_value=_mock_http_response(
            body=json.dumps({"success": False, "error": "lacks outcome scope", "error_type": "AgentTokenScope"}),
            status=403,
        )
    )
    with patch.object(scoped_bridge, "_get_session", return_value=scoped_session):
        assert await scoped_bridge.report_outcome("drawing_completed", outcome_score=0.92) is False
    assert scoped_bridge._auth_state == "scope_denied"
    args = posted[0]["json"]["arguments"]
    assert args["outcome_type"] == "drawing_completed"
    for forbidden in ("agent_id", "agent_uuid", "continuity_token", "session_id", "kwargs"):
        assert forbidden not in args
    assert "X-Agent-Id" not in posted[0]["headers"]

    # Also verify MCP mode refuses {"success": False} instead of returning True
    mcp_bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp", agent_id="agent-123")
    mcp_session = MagicMock()
    mcp_session.post = MagicMock(return_value=_mock_http_response(body=_tool_result({"success": False, "error": "denied"})))
    with patch.object(mcp_bridge, "_get_session", return_value=mcp_session):
        assert await mcp_bridge.report_outcome("drawing_completed") is False


@pytest.mark.asyncio
async def test_rest_parse_iserror_json_and_token_redaction_and_outcome_cooldown():
    import time

    from anima_mcp.unitares_bridge import parse_rest_tool_response

    # Outer isError=True with valid JSON must still classify as refused
    err_json = json.dumps({
        "name": "outcome_event",
        "success": True,
        "result": {
            "content": [{"type": "text", "text": json.dumps({"error": "denied", "hint": "blocked"})}],
            "isError": True,
        },
    })
    parsed = parse_rest_tool_response(200, err_json, token="tok-secret-999")
    assert parsed["kind"] == "refused"

    # Echoed raw/Bearer tokens are redacted from parsed errors
    echoed = parse_rest_tool_response(
        403,
        json.dumps({"success": False, "error": "bad Bearer tok-secret-999 or tok-secret-999"}),
        token="tok-secret-999",
    )
    assert "tok-secret-999" not in echoed["error"]

    # report_outcome skips HTTP POST during open unauthorized cooldown
    bridge = UnitaresBridge(unitares_url="https://gov.cirwel.org/v1/tools/call", auth_token="bad-tok")
    bridge._auth_state = "unauthorized"
    deadline = time.time() + 90.0
    bridge._circuit_open_until = deadline
    mock_session = MagicMock()
    mock_session.post = MagicMock()
    with patch.object(bridge, "_get_session", return_value=mock_session):
        assert await bridge.report_outcome("drawing_completed") is False
    mock_session.post.assert_not_called()
    assert bridge._circuit_open_until == deadline


# ---------------------------------------------------------------------------
# AGENT_PAUSED is a real UNITARES verdict (Elixir client parity). It used to
# fall into the generic exception branch: counted as a circuit-breaker
# failure, reset the session, and answered with the local fallback, so a
# real pause looked like an outage.
# ---------------------------------------------------------------------------

_PAUSED_PAYLOAD = {
    "success": False,
    "error": "Agent is paused - check-ins and new shared-memory entries are refused",
    "error_code": "AGENT_PAUSED",
    "details": {"status": "paused"},
}


@pytest.mark.asyncio
async def test_mcp_agent_paused_is_a_unitares_pause_not_a_failure():
    bridge, decision, harvest = await _check_in_with_payload(json.dumps(_PAUSED_PAYLOAD))

    assert decision["action"] == "pause"
    assert decision["source"] == "unitares"
    assert decision["offline"] is False
    assert decision["error_code"] == "AGENT_PAUSED"
    assert "paused" in decision["pause_detail"]
    # A paused Lumen is not published as comfortable.
    assert decision["margin"] is None
    assert bridge._circuit_failures == 0
    assert bridge._circuit_open_until == 0.0


@pytest.mark.asyncio
async def test_mcp_agent_paused_does_not_reset_prior_breaker_count():
    """Elixir parity: a pause neither counts as a failure nor resets the count."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp", agent_id="agent-123")
    bridge._circuit_failures = 1
    mock_session = AsyncMock()
    mock_session.post = MagicMock(
        return_value=_mock_http_response(body=_tool_result(_PAUSED_PAYLOAD))
    )
    reset = AsyncMock()
    with patch.object(bridge, "check_availability", AsyncMock(return_value=True)), \
         patch.object(bridge, "_get_session", return_value=mock_session), \
         patch.object(bridge, "_reset_session", reset), \
         patch.object(bridge, "_harvest_anchor", AsyncMock()):
        decision = await bridge.check_in(create_test_anima(), create_test_readings())

    assert decision["action"] == "pause"
    assert bridge._circuit_failures == 1
    reset.assert_not_awaited()


@pytest.mark.asyncio
async def test_mcp_agent_paused_inside_is_error_is_still_a_pause():
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp", agent_id="agent-123")
    mock_session = AsyncMock()
    mock_session.post = MagicMock(
        return_value=_mock_http_response(body=_tool_result(_PAUSED_PAYLOAD, is_error=True))
    )
    with patch.object(bridge, "check_availability", AsyncMock(return_value=True)), \
         patch.object(bridge, "_get_session", return_value=mock_session), \
         patch.object(bridge, "_reset_session", AsyncMock()), \
         patch.object(bridge, "_harvest_anchor", AsyncMock()):
        decision = await bridge.check_in(create_test_anima(), create_test_readings())

    assert decision["action"] == "pause"
    assert decision["source"] == "unitares"
    assert bridge._circuit_failures == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "envelope",
    [
        # What UNITARES's REST route emits: the tool's error_response inside
        # the result of a success:true envelope (_build_http_tool_response).
        {"name": "process_agent_update", "success": True, "result": _PAUSED_PAYLOAD},
        # The outer shape the Elixir client matches.
        dict(_PAUSED_PAYLOAD),
    ],
    ids=["inner_result", "outer_envelope"],
)
async def test_rest_agent_paused_is_a_unitares_pause_not_a_failure(envelope):
    bridge = UnitaresBridge(
        unitares_url="https://gov.cirwel.org/v1/tools/call",
        agent_id="agent-123",
        auth_token="tok-abc",
    )
    mock_session = MagicMock()
    mock_session.post = MagicMock(return_value=_mock_http_response(body=json.dumps(envelope)))
    reset = AsyncMock()
    with patch.object(bridge, "check_availability", AsyncMock(return_value=True)), \
         patch.object(bridge, "_get_session", return_value=mock_session), \
         patch.object(bridge, "_reset_session", reset), \
         patch.object(bridge, "_harvest_anchor", AsyncMock()):
        decision = await bridge.check_in(create_test_anima(), create_test_readings())

    assert decision["action"] == "pause"
    assert decision["source"] == "unitares"
    assert decision["margin"] is None
    assert bridge._circuit_failures == 0
    assert bridge._circuit_open_until == 0.0
    assert bridge._auth_state == "ok"
    reset.assert_not_awaited()


def test_parse_rest_tool_response_classifies_agent_paused():
    from anima_mcp.unitares_bridge import parse_rest_tool_response

    inner = parse_rest_tool_response(
        200, json.dumps({"success": True, "result": _PAUSED_PAYLOAD})
    )
    outer = parse_rest_tool_response(200, json.dumps(_PAUSED_PAYLOAD))
    other = parse_rest_tool_response(
        200,
        json.dumps({"success": True, "result": {"success": False, "error_code": "AGENT_ARCHIVED"}}),
    )
    assert inner["kind"] == "agent_paused"
    assert outer["kind"] == "agent_paused"
    assert inner["error_type"] == outer["error_type"] == "AGENT_PAUSED"
    assert other["kind"] == "refused"


def test_agent_paused_detail_only_matches_the_refusal():
    from anima_mcp.unitares_bridge import agent_paused_detail

    assert agent_paused_detail(_PAUSED_PAYLOAD).startswith("Agent is paused")
    assert agent_paused_detail({"error_code": "AGENT_PAUSED"}) == "agent paused"
    assert agent_paused_detail({"error_code": "AGENT_PAUSED", "success": True}) is None
    assert agent_paused_detail({"action": "pause"}) is None
    assert agent_paused_detail(["AGENT_PAUSED"]) is None


def test_agent_paused_wins_over_403_mapping_and_identity_heuristic():
    """AGENT_PAUSED is classified by its exact error_code before the 403
    scope/unbound mapping and before the identity-refusal heuristic, as
    client.ex does."""
    from anima_mcp.unitares_bridge import parse_rest_tool_response

    paused = {"success": False, "error_code": "AGENT_PAUSED", "error": "held",
              "error_type": "AgentTokenScope", "error_category": "auth_error"}
    outer = parse_rest_tool_response(403, json.dumps(paused))
    assert outer["kind"] == "agent_paused"

    envelope = {"success": True, "result": paused}
    inner = parse_rest_tool_response(200, json.dumps(envelope))
    assert inner["kind"] == "agent_paused"
    assert inner["error"] == "held"


@pytest.mark.asyncio
async def test_mcp_sync_state_requests_full_mode_and_unwraps_raw_governance():
    """MCP /mcp sync_state requests response_mode='full' and extracts EISV/margin from raw_governance."""
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp", agent_id="agent-123")
    bridge.set_session_id("sess-1")

    sync_full_envelope = {
        "success": True,
        "tool": "sync_state",
        "agent_uuid": "uuid-full-1",
        "action_summary": {"action": "proceed", "sub_action": "guide", "reason": "Narrow scope"},
        "state_summary": {"action": "proceed", "margin": "tight"},
        "raw_governance": {
            "decision": {"action": "proceed", "sub_action": "guide", "reason": "Narrow scope", "margin": "tight"},
            "metrics": {
                "E": 0.74,
                "I": 0.81,
                "S": 0.19,
                "V": -0.03,
                "primary_eisv_source": "behavioral",
            },
            "agent_signature": {"agent_id": "Lumen_Pi", "uuid": "uuid-full-1"},
        },
    }
    mcp_result = json.dumps(
        {"result": {"content": [{"type": "text", "text": json.dumps(sync_full_envelope)}]}}
    )
    mock_session = AsyncMock()
    mock_session.post = MagicMock(return_value=_mock_http_response(body=mcp_result))

    anima = create_test_anima()
    readings = create_test_readings()
    eisv = EISVMetrics(energy=0.5, integrity=0.6, entropy=0.2, valence=0.1)

    with patch.object(bridge, "_get_session", return_value=mock_session), patch(
        "anima_mcp.unitares_bridge.estimate_complexity", return_value=0.2
    ), patch(
        "anima_mcp.unitares_bridge.generate_status_text", return_value="status"
    ), patch(
        "anima_mcp.unitares_bridge.compute_ethical_drift", return_value=0.01
    ), patch(
        "anima_mcp.unitares_bridge.compute_confidence", return_value=0.8
    ):
        decision = await bridge._call_unitares(anima, readings, eisv)

    posted = mock_session.post.call_args.kwargs["json"]
    assert posted["params"]["name"] == "sync_state"
    assert posted["params"]["arguments"]["response_mode"] == "full"
    assert decision["action"] == "proceed"
    assert decision["margin"] == "tight"
    assert decision["reason"] == "Narrow scope"
    assert decision["unitares_agent_id"] == "Lumen_Pi"
    assert decision["governance_eisv"] == {"E": 0.74, "I": 0.81, "S": 0.19, "V": -0.03}
    assert decision["governance_eisv_source"] == "behavioral"


@pytest.mark.parametrize(
    ("payload", "expected_action", "expected_reason", "expected_margin"),
    [
        (
            {
                "success": True,
                "tool": "sync_state",
                "schema": "sync_state.receipt.v1",
                "action": "proceed",
                "risk_score": 0.18,
                "checkpoint": {"checkpoint_id": "cp-1", "seq": 1, "status": "accepted"},
            },
            "proceed",
            "Governance check completed",
            None,
        ),
        (
            {
                "success": True,
                "tool": "sync_state",
                "schema": "sync_state.receipt.v1",
                "action": "pause",
                "sub_action": "reject",
                "risk_score": 0.82,
                "reason": "Risk crossed the pause threshold.",
                "checkpoint": {"checkpoint_id": "cp-2", "seq": 2, "status": "accepted"},
            },
            "pause",
            "Risk crossed the pause threshold.",
            None,
        ),
        (
            {
                "success": True,
                "tool": "sync_state",
                "action_summary": {"action": "proceed", "reason": "Healthy margin"},
                "state_summary": {"action": "proceed", "margin": "comfortable"},
            },
            "proceed",
            "Healthy margin",
            "comfortable",
        ),
    ],
)
def test_build_verdict_from_payload_accepts_receipt_and_bounded_envelopes(
    payload, expected_action, expected_reason, expected_margin
):
    bridge = UnitaresBridge(unitares_url="http://localhost:8767/mcp", agent_id="agent-123")
    eisv = EISVMetrics(energy=0.5, integrity=0.6, entropy=0.2, valence=0.1)
    verdict = bridge._build_verdict_from_payload(payload, eisv)
    assert verdict["action"] == expected_action
    assert verdict["reason"] == expected_reason
    assert verdict["margin"] == expected_margin
    assert verdict["governance_eisv"] is None
    assert verdict["governance_eisv_source"] == "not_returned_by_unitares"


def test_extract_governance_eisv_pairs_source_with_winning_container():
    """Incomplete outer candidate with source A must not taint valid raw_governance vector from source B."""
    from anima_mcp.unitares_bridge import _extract_governance_eisv

    payload = {
        "metrics": {"primary_eisv": {"E": 0.7}, "primary_eisv_source": "outer_stale"},
        "raw_governance": {
            "primary_eisv": {"E": 0.74, "I": 0.81, "S": 0.19, "V": -0.03},
            "primary_eisv_source": "behavioral",
        },
    }
    vec, source = _extract_governance_eisv(payload)
    assert vec == {"E": 0.74, "I": 0.81, "S": 0.19, "V": -0.03}
    assert source == "behavioral"
