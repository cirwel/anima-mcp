"""
Bridge between anima-mcp and unitares-governance MCP server.

Enables creature to check in with UNITARES governance system via HTTP/SSE.
Provides fallback local governance if UNITARES server is unavailable.
"""

import asyncio
import json
import logging
import math
import os
import re
import time
from pathlib import Path
from typing import Optional, Dict, Any, TYPE_CHECKING
from urllib.parse import urlparse

if TYPE_CHECKING:
    from .identity.store import CreatureIdentity

from .eisv_mapper import (
    BODY_EISV_PROJECTION_SCHEMA,
    BodyEISVProjection,
    anima_to_body_eisv_projection,
    estimate_complexity,
    generate_status_text,
    compute_ethical_drift,
    compute_confidence,
)
from .anima import Anima
from .atomic_write import atomic_json_write
from .sensors.base import SensorReadings

logger = logging.getLogger(__name__)

_EISV_KEYS = ("E", "I", "S", "V")
_FORBIDDEN_AGENT_TOKEN_KEYS = frozenset(
    {
        "agent_id",
        "agent_uuid",
        "continuity_token",
        "session_id",
        "kwargs",
        "arguments",
        "params",
    }
)


class _RateLimitedError(Exception):
    """Rate limit from UNITARES — falls back locally without tripping breaker."""


class _UnauthorizedError(Exception):
    """HTTP 401 from UNITARES — hold cooldown until retry window expires."""


class _ScopeDeniedError(Exception):
    """HTTP 403 AgentTokenScope from UNITARES — hold cooldown until config/deploy updates."""


class _AgentPausedError(Exception):
    """UNITARES refused the check-in with ``AGENT_PAUSED``.

    A pause is a governance verdict, not a transport failure: it becomes a
    ``source: "unitares"`` pause decision and never trips the circuit breaker.
    Mirrors ``AnimaBroker.Governance.Client`` (Sentinel lesson: swallowing a
    pause as a generic tool error left a resident dark for hours).
    """


AGENT_PAUSED_CODE = "AGENT_PAUSED"


def agent_paused_detail(payload: Any) -> Optional[str]:
    """Return the refusal detail when ``payload`` is UNITARES's AGENT_PAUSED refusal.

    UNITARES's ``error_response`` is ``{"success": false, "error_code":
    "AGENT_PAUSED", "error": ...}``. On REST that object arrives inside the
    ``result`` of a ``success: true`` envelope (``_build_http_tool_response``);
    on ``/mcp/`` it is the JSON text of ``content[0]``. Returns None for any
    other payload.
    """
    if not isinstance(payload, dict):
        return None
    if payload.get("error_code") != AGENT_PAUSED_CODE:
        return None
    if payload.get("success") is True:
        return None
    detail = payload.get("error") or payload.get("detail") or payload.get("reason")
    return str(detail) if detail else "agent paused"


def is_rest_tools_url(url: Optional[str]) -> bool:
    """True when URL points to the UNITARES REST ``/v1/tools/call`` endpoint."""
    if not url:
        return False
    parsed = urlparse(str(url).strip())
    return parsed.path.rstrip("/").endswith("/v1/tools/call")


def is_bearer_transport_safe(url: str) -> bool:
    """Allow Bearer tokens only over HTTPS or loopback HTTP."""
    parsed = urlparse(str(url).strip())
    scheme = parsed.scheme.lower()
    if scheme == "https":
        return True
    if scheme == "http":
        host = (parsed.hostname or "").lower()
        return host in ("localhost", "127.0.0.1", "::1")
    return False


def sanitize_rest_arguments(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Strip keys forbidden on scoped agent-token REST calls."""
    return {
        k: v
        for k, v in arguments.items()
        if k not in _FORBIDDEN_AGENT_TOKEN_KEYS
    }


def _redact_secret(text: Any, token: Optional[str] = None) -> str:
    """Redact Bearer credentials, query params, URL userinfo, and raw tokens from diagnostics."""
    msg = str(text or "").strip()
    if not msg:
        return ""
    msg = re.sub(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^\s/]+@", r"\1***@", msg)
    msg = re.sub(r"(?i)\bBearer\s+[^\s,;\"')]+", "Bearer ***", msg)
    msg = re.sub(r"\?[^\s\"'<>)]+", "?***", msg)
    if token:
        msg = msg.replace(token, "***")
    return msg


def _sanitize_probe_error(err: Exception) -> str:
    """Format an availability-probe exception without leaking URL credentials or tokens."""
    exc_name = type(err).__name__
    msg = _redact_secret(err)
    if not msg:
        return exc_name
    return f"{exc_name}: {msg}"


def _unwrap_rest_result_payload(raw_result: Any) -> tuple[Any, bool]:
    """Normalize REST ``result`` into ``(object, outer_is_error)``, unwrapping MCP content blocks."""
    if isinstance(raw_result, dict) and isinstance(raw_result.get("content"), list):
        outer_is_error = bool(raw_result.get("isError"))
        content = raw_result["content"]
        if content and isinstance(content[0], dict):
            text = content[0].get("text")
            if isinstance(text, str) and text.strip():
                try:
                    return json.loads(text), outer_is_error
                except ValueError:
                    return {"text": text, "isError": outer_is_error}, outer_is_error
        return raw_result, outer_is_error
    if isinstance(raw_result, str) and raw_result.strip():
        try:
            return json.loads(raw_result), False
        except ValueError:
            return raw_result, False
    return raw_result, bool(isinstance(raw_result, dict) and raw_result.get("isError"))


def parse_rest_tool_response(
    status: int,
    text: str,
    content_type: str = "",
    *,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Classify a ``POST /v1/tools/call`` HTTP response across outer & inner layers."""
    if status == 401:
        return {
            "kind": "unauthorized",
            "result": None,
            "error": "HTTP 401: unauthorized",
            "error_type": "Unauthorized",
            "recovery": None,
        }
    if status == 429:
        return {
            "kind": "rate_limited",
            "result": None,
            "error": "HTTP 429: rate limited",
            "error_type": "RateLimited",
            "recovery": None,
        }

    try:
        payload = json.loads(text) if text else None
    except ValueError:
        payload = None

    if not isinstance(payload, dict):
        if status == 403:
            return {
                "kind": "refused",
                "result": None,
                "error": "HTTP 403: forbidden",
                "error_type": "Forbidden",
                "recovery": None,
            }
        snippet = _redact_secret((text or "").strip()[:120], token=token)
        return {
            "kind": "transport_error",
            "result": None,
            "error": f"HTTP {status}: non-JSON response ({snippet or 'empty'})",
            "error_type": "NonJsonResponse",
            "recovery": None,
        }

    error_type = payload.get("error_type")
    err_msg = _redact_secret(
        payload.get("error")
        or payload.get("hint")
        or payload.get("reason")
        or f"HTTP {status}",
        token=token,
    )
    recovery_raw = payload.get("recovery")
    recovery = _redact_secret(recovery_raw, token=token) if recovery_raw else None

    # AGENT_PAUSED is a verdict from a reachable server, whatever the HTTP
    # status: classify it before the 403/5xx/generic error mapping can turn
    # it into a scope denial or a transport failure.
    paused = agent_paused_detail(payload)
    if paused is not None:
        return {
            "kind": "agent_paused",
            "result": payload,
            "error": _redact_secret(paused, token=token),
            "error_type": AGENT_PAUSED_CODE,
            "recovery": recovery,
        }

    if status == 403 and error_type == "AgentTokenUnbound":
        detail = f"{err_msg} ({recovery})" if recovery else str(err_msg)
        return {
            "kind": "unbound",
            "result": None,
            "error": detail,
            "error_type": "AgentTokenUnbound",
            "recovery": recovery,
        }
    if status == 403 and error_type == "AgentTokenScope":
        return {
            "kind": "scope_denied",
            "result": None,
            "error": str(err_msg),
            "error_type": "AgentTokenScope",
            "recovery": recovery,
        }
    if status >= 500:
        return {
            "kind": "transport_error",
            "result": None,
            "error": f"HTTP {status}: {err_msg}",
            "error_type": error_type or "ServerError",
            "recovery": recovery,
        }
    if status != 200 or payload.get("success") is False:
        if "rate limit" in str(err_msg).lower():
            return {
                "kind": "rate_limited",
                "result": None,
                "error": str(err_msg),
                "error_type": error_type or "RateLimited",
                "recovery": recovery,
            }
        return {
            "kind": "refused",
            "result": None,
            "error": str(err_msg),
            "error_type": error_type,
            "recovery": recovery,
        }

    inner, outer_is_error = _unwrap_rest_result_payload(payload.get("result"))
    if inner is None:
        return {
            "kind": "refused",
            "result": None,
            "error": "REST envelope returned result=None",
            "error_type": "EmptyResult",
            "recovery": None,
        }

    if isinstance(inner, dict):
        # Exact error_code first, as client.ex does, so a pause message can
        # never be read as an identity refusal by the heuristic below.
        paused = agent_paused_detail(inner)
        if paused is not None:
            return {
                "kind": "agent_paused",
                "result": inner,
                "error": _redact_secret(paused, token=token),
                "error_type": AGENT_PAUSED_CODE,
                "recovery": None,
            }
        if _is_identity_refusal(inner):
            return {
                "kind": "unbound",
                "result": inner,
                "error": _redact_secret(
                    inner.get("hint") or inner.get("error") or "session binding unresolved",
                    token=token,
                ),
                "error_type": inner.get("error_code") or "IdentityRefusal",
                "recovery": None,
            }
        if outer_is_error or inner.get("isError") or inner.get("success") is False:
            inner_err = _redact_secret(
                inner.get("error") or inner.get("hint") or inner.get("text") or "tool call refused",
                token=token,
            )
            if "rate limit" in inner_err.lower():
                return {
                    "kind": "rate_limited",
                    "result": inner,
                    "error": inner_err,
                    "error_type": "RateLimited",
                    "recovery": None,
                }
            return {
                "kind": "refused",
                "result": inner,
                "error": inner_err,
                "error_type": inner.get("error_code"),
                "recovery": None,
            }
    elif outer_is_error:
        return {
            "kind": "refused",
            "result": inner,
            "error": _redact_secret(inner, token=token) or "tool call refused",
            "error_type": "IsError",
            "recovery": None,
        }

    return {
        "kind": "ok",
        "result": inner,
        "error": None,
        "error_type": None,
        "recovery": None,
    }


async def post_rest_tool(
    session: Any,
    url: str,
    token: Optional[str],
    tool_name: str,
    arguments: Dict[str, Any],
    *,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """Post a canonical tool invocation to REST ``/v1/tools/call`` with Bearer safety."""
    target_url = str(url).strip()
    if token and not is_bearer_transport_safe(target_url):
        raise ValueError("Refusing to send Bearer token over non-loopback HTTP")

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    body = {
        "name": tool_name,
        "arguments": sanitize_rest_arguments(arguments),
    }
    post_kwargs: Dict[str, Any] = {
        "json": body,
        "headers": headers,
        "allow_redirects": False,
    }
    if timeout is not None:
        import aiohttp
        post_kwargs["timeout"] = aiohttp.ClientTimeout(total=timeout)

    async with session.post(target_url, **post_kwargs) as response:
        content_type = response.headers.get("Content-Type", "")
        text = await response.text()
        return parse_rest_tool_response(response.status, text, content_type, token=token)


def _validated_eisv_vector(candidate: Any) -> Optional[Dict[str, float]]:
    """Return a finite EISV vector, or None when a response is not one."""
    if not isinstance(candidate, dict):
        return None
    vector: Dict[str, float] = {}
    for key in _EISV_KEYS:
        value = candidate.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        numeric = float(value)
        if not math.isfinite(numeric):
            return None
        lower, upper = (-1.0, 1.0) if key == "V" else (0.0, 1.0)
        if not lower <= numeric <= upper:
            return None
        vector[key] = numeric
    return vector


def _extract_governance_eisv(
    response: Dict[str, Any],
) -> tuple[Optional[Dict[str, float]], str]:
    """Extract UNITARES's own inferred EISV without substituting body input.

    UNITARES response modes have historically placed the primary vector at
    ``primary_eisv``, at flat E/I/S/V fields inside ``metrics`` or the minimal
    response itself, or at ``eisv``. All are server outputs here, so they may
    be identified as governance state. Missing output remains explicitly
    missing.
    """
    raw_gov = response.get("raw_governance")
    raw_gov = raw_gov if isinstance(raw_gov, dict) else {}
    state_sum = response.get("state_summary")
    state_sum = state_sum if isinstance(state_sum, dict) else {}
    metrics = response.get("metrics")
    metrics_dict = metrics if isinstance(metrics, dict) else {}
    raw_metrics = raw_gov.get("metrics")
    raw_metrics_dict = raw_metrics if isinstance(raw_metrics, dict) else {}

    top_source = response.get("primary_eisv_source") or metrics_dict.get("primary_eisv_source")
    raw_source = raw_gov.get("primary_eisv_source") or raw_metrics_dict.get("primary_eisv_source")
    state_source = state_sum.get("primary_eisv_source")

    candidates = [
        (response.get("primary_eisv"), top_source),
        (metrics_dict.get("primary_eisv"), metrics_dict.get("primary_eisv_source") or top_source),
        (raw_gov.get("primary_eisv"), raw_source),
        (raw_metrics_dict.get("primary_eisv"), raw_metrics_dict.get("primary_eisv_source") or raw_source),
        (metrics, metrics_dict.get("primary_eisv_source") or top_source),
        (raw_metrics, raw_metrics_dict.get("primary_eisv_source") or raw_source),
        (response, top_source),
        (raw_gov, raw_source),
        (state_sum, state_source),
        (response.get("eisv"), top_source),
        (raw_gov.get("eisv"), raw_source),
    ]
    for candidate, source in candidates:
        vector = _validated_eisv_vector(candidate)
        if vector is not None:
            return vector, str(
                source or "unitares_primary_response_source_omitted"
            )
    return None, "not_returned_by_unitares"


def _state_space_fields(
    body_projection: BodyEISVProjection,
    governance_response: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build explicit state-space fields plus the legacy ``eisv`` alias."""
    body_vector = body_projection.to_dict()
    governance_vector, governance_source = _extract_governance_eisv(
        governance_response or {}
    )
    return {
        "body_eisv_projection": body_vector,
        "governance_eisv": governance_vector,
        "governance_eisv_source": governance_source,
        # Compatibility only. New readers must use body_eisv_projection.
        "eisv": body_vector,
        "eisv_source": "body_eisv_projection_legacy_alias",
        "state_space_provenance": {
            "body_eisv_projection": {
                "schema": BODY_EISV_PROJECTION_SCHEMA,
                "source": "anima_sensor_projection",
                "role": "body_measurement",
            },
            "governance_eisv": {
                "source": governance_source,
                "role": "unitares_inferred_state",
            },
            "eisv": {
                "alias_of": "body_eisv_projection",
                "deprecated": True,
            },
        },
    }


class _AnimaSnapshot:
    """Lightweight snapshot of anima state for delta computation between check-ins."""
    __slots__ = ('warmth', 'clarity', 'stability', 'presence')
    def __init__(self, w, c, s, p):
        self.warmth, self.clarity, self.stability, self.presence = w, c, s, p


class IdentityRefusedError(Exception):
    """UNITARES refused the check-in for identity reasons (typed strict refusal).

    Raised when the response says the session binding no longer resolves
    (status=identity_required / SESSION_ERROR). Distinct from transport errors
    so check_in can attempt the sanctioned re-anchor instead of just falling
    back to local governance. Found 2026-07-02 (anima-mcp #97): the typed
    refusal payload carries neither success:false nor an action, so it
    previously parsed as a silent default-"proceed" — the bridge never knew
    the server had stopped attributing its check-ins.
    """


# Typed refusal statuses. `lineage_declaration_required` joined 2026-11-12: the
# Elixir client's refusal_hint/1 has always classified it, this side did not,
# so the same success-shaped, action-less payload was a refusal in one process
# and a default "proceed" in the other.
_IDENTITY_REFUSAL_STATUSES = ("identity_required", "lineage_declaration_required")


def _is_identity_refusal(payload: Dict[str, Any]) -> bool:
    """True when a tool payload is UNITARES's typed identity refusal (#97)."""
    return (
        payload.get("status") in _IDENTITY_REFUSAL_STATUSES
        or payload.get("error_code") == "SESSION_ERROR"
        or payload.get("error_category") == "auth_error"
    )


def mcp_tool_refusal(response: Any) -> Optional[str]:
    """Return why a JSON-RPC ``tools/call`` response is not a success, or None.

    ``"result" in response`` is not a success test, and on ``/mcp/`` it counts
    every refusal as success. There are three refusal layers:

    - a JSON-RPC ``error`` object;
    - ``result.isError`` — the SDK's layer: an unknown tool name, or arguments
      that fail schema validation. A pre-consolidation name such as
      ``store_knowledge_graph`` lands here, because ``/mcp/`` does not resolve
      the alias table that REST and stdio do (measured 2026-09-13);
    - a normal result whose text payload says so — ``{"success": false}`` from
      a handler (binding, ownership, not-found), or the typed identity refusal,
      which is success-shaped and carries no ``success`` key at all.
    """
    if not isinstance(response, dict):
        return "no response"
    if "error" in response:
        error = response["error"]
        message = error.get("message") if isinstance(error, dict) else None
        return str(message or error)
    result = response.get("result")
    if not isinstance(result, dict):
        return "no result"
    content = result.get("content")
    first = content[0] if isinstance(content, list) and content else None
    text = first.get("text") if isinstance(first, dict) else None
    if result.get("isError"):
        return text or "isError"
    if not text:
        return None
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("success") is False or _is_identity_refusal(payload):
        return str(
            payload.get("error")
            or payload.get("hint")
            or payload.get("error_code")
            or payload.get("status")
            or "refused"
        )
    return None


class UnitaresBridge:
    """
    Connect anima creature to UNITARES governance.

    Supports:
    - HTTP/SSE connection to UNITARES server
    - Fallback local governance if server unavailable
    - Automatic retry and error handling
    - Connection pooling (reuses single aiohttp session)
    """

    def __init__(
        self,
        unitares_url: Optional[str] = None,
        agent_id: Optional[str] = None,
        timeout: float = 30.0,
        auth_token: Optional[str] = None,
    ):
        """
        Initialize bridge.

        Args:
            unitares_url: URL to UNITARES governance server (e.g., "http://127.0.0.1:8767/mcp/"
                         or "https://gov.cirwel.org/v1/tools/call"). If None, uses local governance.
            agent_id: Agent ID for UNITARES (auto-generated if None)
            timeout: Request timeout in seconds
            auth_token: Optional per-agent Bearer token (defaults to UNITARES_HTTP_API_TOKEN)
        """
        self._url = unitares_url
        self._agent_id = agent_id
        self._timeout = timeout
        raw_token = auth_token if auth_token is not None else os.environ.get("UNITARES_HTTP_API_TOKEN")
        self._auth_token: Optional[str] = raw_token.strip() if isinstance(raw_token, str) and raw_token.strip() else None
        self._auth_state: str = "unknown"  # unknown | ok | unauthorized | unbound | scope_denied
        self._logged_scope_denials: set[str] = set()
        self._session_id = None
        self._available = None  # None = not checked, True/False = checked
        self._last_availability_check = None  # Timestamp of last check
        self._last_availability_error: Optional[str] = None
        # Circuit breaker: after N consecutive failures, skip UNITARES with exponential backoff
        self._circuit_failures = 0
        self._circuit_open_until = 0.0  # Timestamp when circuit closes (half-open)
        self._circuit_threshold = 2
        self._circuit_backoff_base = 15.0
        self._circuit_backoff_max = 120.0
        self._circuit_current_backoff = 15.0
        self._http_session = None  # Reusable aiohttp session
        self._session_timeout = None  # Timeout config for session
        # Previous check-in state for computing deltas (ethical_drift, confidence)
        self._prev_anima = None        # Previous Anima snapshot (warmth, clarity, stability, presence)
        self._prev_readings = None     # Previous sensor readings
        self._prev_complexity = None   # Previous complexity value
        # Basic auth only for legacy /mcp/ tunnels (format: "user:password")
        self._basic_auth = None
        if not self._is_rest_mode():
            auth_str = os.environ.get("UNITARES_AUTH")
            if auth_str and ":" in auth_str:
                import aiohttp
                user, password = auth_str.split(":", 1)
                self._basic_auth = aiohttp.BasicAuth(user, password)
        elif self._url:
            parsed_url = urlparse(self._url.strip())
            host_label = parsed_url.hostname or "configured URL"
            if not self._auth_token:
                if (parsed_url.hostname or "").lower() not in ("localhost", "127.0.0.1", "::1"):
                    logger.warning(
                        "UNITARES REST URL configured (%s) without UNITARES_HTTP_API_TOKEN",
                        host_label,
                    )
            elif not is_bearer_transport_safe(self._url):
                logger.error(
                    "Refusing UNITARES REST Bearer token over non-loopback HTTP (%s)",
                    host_label,
                )
                self._auth_state = "unauthorized"
        # Governance identity anchor (anima-mcp #97). The bridge is echo-only —
        # it presents a deterministic client_session_id and never re-onboards —
        # so a server-side session-store wipe (2026-06-30 Redis restart) left it
        # permanently refused while every token-holding resident self-healed.
        # The anchor is the same sanctioned rescue the SDK residents use:
        # HARVEST {uuid, continuity_token} from identity() while healthy, SPEND
        # them on a resume=true rebind when a check-in is identity-refused.
        # Binding refresh, not re-onboard (Phase-2 addendum constraint intact).
        self._anchor_path = Path(
            os.environ.get("ANIMA_GOV_ANCHOR_PATH",
                           str(Path.home() / ".anima" / "gov_identity.json"))
        )
        self._anchor: Optional[Dict[str, Any]] = self._load_anchor()
        self._reanchor_last_attempt = 0.0
        self._reanchor_cooldown_s = 600.0
        self._anchor_refresh_s = 24 * 3600.0

    async def _get_session(self):
        """Get or create reusable HTTP session (event-loop aware).

        Creates a new session if the event loop has changed (e.g. broker's
        _run_async_in_background creates a fresh loop per call).
        """
        import asyncio
        import aiohttp
        current_loop = asyncio.get_running_loop()
        # Recreate session if loop changed or session is closed
        if (self._http_session is not None
                and not self._http_session.closed
                and getattr(self, '_session_loop', None) is current_loop):
            return self._http_session
        # Close stale session from a different loop
        if self._http_session is not None and not self._http_session.closed:
            try:
                await self._http_session.close()
            except Exception:
                pass
        connector = aiohttp.TCPConnector(
            limit=5,
            limit_per_host=3,
            ttl_dns_cache=300,
            force_close=True,  # Disable keep-alive — uvicorn hangs on idle connections
        )
        self._session_timeout = aiohttp.ClientTimeout(total=self._timeout)
        self._http_session = aiohttp.ClientSession(
            timeout=self._session_timeout,
            connector=connector,
            auth=self._basic_auth,
        )
        self._session_loop = current_loop
        return self._http_session

    def _is_rest_mode(self) -> bool:
        return is_rest_tools_url(self._url)

    def _open_auth_cooldown(self, auth_state: str, error: Optional[str]) -> None:
        """Record an auth/binding failure and hold cooldown without extending an open window."""
        self._auth_state = auth_state
        self._available = False
        self._last_availability_error = error
        now = time.time()
        if now >= self._circuit_open_until:
            self._circuit_open_until = now + self._circuit_backoff_max

    def _get_mcp_url(self) -> str:
        """Resolve the MCP endpoint URL from the configured base URL."""
        base = self._url.rstrip("/")
        if "/mcp" in base:
            return base.split("/mcp", 1)[0] + "/mcp/"
        if base.endswith("/sse"):
            return base[:-len("/sse")] + "/mcp/"
        return f"{base}/mcp/"

    def _get_health_url(self) -> str:
        """Resolve UNITARES health URL from either REST /v1/tools/call, /mcp, or /sse URL."""
        if is_rest_tools_url(self._url):
            parsed = urlparse(self._url.strip())
            prefix = parsed.path.rstrip("/")[:-len("/v1/tools/call")]
            return parsed._replace(path=f"{prefix}/health", params="", query="", fragment="").geturl()
        base = self._url.rstrip("/")
        if "/mcp" in base:
            base = base.split("/mcp", 1)[0]
        elif base.endswith("/sse"):
            base = base[:-len("/sse")]
        return f"{base}/health"

    @staticmethod
    def _parse_mcp_response(text: str, content_type: str) -> Any:
        """Parse an MCP response, handling both JSON and SSE formats.

        Returns parsed JSON dict or None if no valid data found.
        """
        if "text/event-stream" in content_type:
            for line in text.split("\n"):
                if line.startswith("data: "):
                    try:
                        return json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue
            return None
        return json.loads(text)

    async def close(self):
        """Close the HTTP session. Call when done with bridge."""
        if self._http_session and not self._http_session.closed:
            await self._http_session.close()
            self._http_session = None

    async def _reset_session(self):
        """Drop the pooled HTTP session after a connection failure.

        The reusable session's TCPConnector caches DNS for ttl_dns_cache (300s),
        so a transient network/DNS blip (e.g. Tailscale MagicDNS dropping out)
        can leave the connector pinned to a stale/failed resolution. Tearing the
        session down forces _get_session() to rebuild the connector with a fresh
        DNS lookup on the next attempt, so the client self-heals once the path
        recovers instead of needing a process restart.
        """
        session = self._http_session
        self._http_session = None
        self._session_loop = None
        if session is not None and not session.closed:
            try:
                await session.close()
            except Exception:
                pass

    async def check_availability(self) -> bool:
        """
        Check if UNITARES server is available.

        Returns:
            True if server is reachable and accessible, False otherwise
        """
        if self._url is None:
            self._available = False
            self._last_availability_error = None
            return False

        import time
        current_time = time.time()

        # Circuit breaker: skip checks while open (backoff handles retry timing)
        if current_time < self._circuit_open_until:
            return False

        # If circuit was open and backoff expired, reset to allow recheck
        if self._available is False and self._circuit_open_until > 0:
            self._available = None

        # If already available, return immediately unless stale (recheck every 5 min)
        if self._available is True:
            if self._last_availability_check and (current_time - self._last_availability_check < 300.0):
                return True
            # Fall through to recheck

        prev_available = self._available
        prev_error = self._last_availability_error

        try:
            # Try to connect to UNITARES server using shared session
            session = await self._get_session()
            errors: list[str] = []

            # Try health check endpoint
            health_url = self._get_health_url()
            try:
                import aiohttp
                async with session.get(health_url, timeout=aiohttp.ClientTimeout(total=self._timeout)) as response:
                    if response.status == 200:
                        if self._is_rest_mode() and self._auth_state in ("unauthorized", "unbound"):
                            # Liveness /health is unauthenticated; clear auth-error hold
                            # only when cooldown expires so next real call can probe recovery.
                            self._auth_state = "unknown"
                        self._available = True
                        self._last_availability_error = (
                            self._last_availability_error
                            if self._auth_state == "scope_denied"
                            else None
                        )
                        self._circuit_failures = 0
                        self._circuit_current_backoff = self._circuit_backoff_base
                        self._last_availability_check = current_time
                        return True
                    elif response.status == 401:
                        # OAuth/auth required - not accessible from this client
                        self._available = False
                        self._last_availability_error = "health: HTTP 401"
                        if prev_available is not False or prev_error != self._last_availability_error:
                            logger.warning("UNITARES requires authentication (401) - using local governance")
                        else:
                            logger.debug("UNITARES requires authentication (401) - using local governance")
                        self._circuit_failures += 1
                        self._last_availability_check = current_time
                        self._maybe_open_circuit(current_time)
                        return False
                    else:
                        err = f"health: HTTP {response.status}"
                        errors.append(err)
                        logger.debug("UNITARES health probe failed: %s", err)
            except Exception as e:
                # Network/timeout errors - record and (for MCP mode) try MCP probe
                err = f"health: {_sanitize_probe_error(e)}"
                errors.append(err)
                logger.debug("UNITARES health probe failed: %s", err)

            # In REST /v1/tools/call mode, /health is the only liveness probe;
            # never fall back to probing POST /mcp/ tools/list.
            if self._is_rest_mode():
                self._available = False
                self._last_availability_error = "; ".join(errors) if errors else "availability probes failed"
                if prev_available is not False or prev_error != self._last_availability_error:
                    logger.warning("UNITARES REST bridge unavailable: %s", self._last_availability_error)
                else:
                    logger.debug("UNITARES REST bridge unavailable: %s", self._last_availability_error)
                self._circuit_failures += 1
                self._last_availability_check = current_time
                self._maybe_open_circuit(current_time)
                await self._reset_session()
                return False

            # If health check fails, try MCP endpoint
            mcp_url = self._get_mcp_url()
            try:
                import aiohttp
                async with session.post(
                    mcp_url,
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream"
                    },
                    timeout=aiohttp.ClientTimeout(total=self._timeout)
                ) as response:
                    if response.status == 200:
                        self._available = True
                        self._last_availability_error = None
                        self._circuit_failures = 0
                        self._circuit_current_backoff = self._circuit_backoff_base
                        self._last_availability_check = current_time
                        return True
                    elif response.status == 401:
                        # OAuth/auth required - not accessible from this client
                        self._available = False
                        self._last_availability_error = "mcp: HTTP 401"
                        if prev_available is not False or prev_error != self._last_availability_error:
                            logger.warning("UNITARES requires authentication (401) - using local governance")
                        else:
                            logger.debug("UNITARES requires authentication (401) - using local governance")
                        self._circuit_failures += 1
                        self._last_availability_check = current_time
                        self._maybe_open_circuit(current_time)
                        return False
                    else:
                        err = f"mcp: HTTP {response.status}"
                        errors.append(err)
                        logger.debug("UNITARES mcp probe failed: %s", err)
            except Exception as e:
                # Network/timeout errors - record and open/increment failure state
                err = f"mcp: {_sanitize_probe_error(e)}"
                errors.append(err)
                logger.debug("UNITARES mcp probe failed: %s", err)

            # Both checks failed - mark unavailable but allow retry
            self._available = False
            self._last_availability_error = "; ".join(errors) if errors else "availability probes failed"
            if prev_available is not False or prev_error != self._last_availability_error:
                logger.warning("UNITARES fallback bridge unavailable: %s", self._last_availability_error)
            else:
                logger.debug("UNITARES fallback bridge unavailable: %s", self._last_availability_error)
            self._circuit_failures += 1
            self._last_availability_check = current_time
            self._maybe_open_circuit(current_time)
            # Rebuild the session so the next probe re-resolves DNS (self-heal)
            await self._reset_session()
            return False

        except ImportError:
            # aiohttp not available
            self._available = False
            self._last_availability_error = "aiohttp not available"
            return False
        except Exception as e:
            self._available = False
            self._last_availability_error = _sanitize_probe_error(e)
            if prev_available is not False or prev_error != self._last_availability_error:
                logger.warning("UNITARES availability check failed: %s", self._last_availability_error)
            else:
                logger.debug("UNITARES availability check failed: %s", self._last_availability_error)
            self._circuit_failures += 1
            self._maybe_open_circuit(time.time())
            await self._reset_session()
            return False

    def _maybe_open_circuit(self, current_time: float) -> None:
        """Open circuit breaker if failure threshold reached (exponential backoff)."""
        if self._circuit_failures >= self._circuit_threshold:
            self._circuit_open_until = current_time + self._circuit_current_backoff
            logger.info(
                "UNITARES circuit breaker open for %.0fs (%d consecutive failures)",
                self._circuit_current_backoff, self._circuit_failures
            )
            # Double backoff for next time, capped at max
            self._circuit_current_backoff = min(
                self._circuit_current_backoff * 2, self._circuit_backoff_max
            )
    
    # ------------------------------------------------------------------
    # Governance identity anchor (anima-mcp #97)
    # ------------------------------------------------------------------

    def _client_session_id(self) -> str:
        # Prefer the SERVER-ISSUED canonical key (agent-<uuid12> prefix echo —
        # the fleet-standard write path) once the anchor holds one. The legacy
        # deterministic lumen-<anima-id> key is only the bootstrap identity
        # hint: acceptance-testing #97 showed identity(resume=true) rebinds the
        # canonical key, NOT a caller-supplied bespoke key, so recovery only
        # converges if the bridge echoes what the server actually bound.
        anchored = (self._anchor or {}).get("client_session_id")
        if anchored:
            return anchored
        return f"lumen-{self._agent_id}" if self._agent_id else "lumen-anima"

    def client_session_id(self) -> str:
        """The binding key this bridge presents on writes, for callers outside it."""
        return self._client_session_id()

    def _load_anchor(self) -> Optional[Dict[str, Any]]:
        try:
            data = json.loads(self._anchor_path.read_text())
            if data.get("uuid") and data.get("continuity_token"):
                return data
        except (OSError, ValueError):
            pass
        return None

    def _save_anchor(self, uuid: str, token: str, client_session_id: Optional[str] = None) -> None:
        try:
            payload = {
                "uuid": uuid,
                "continuity_token": token,
                "client_session_id": client_session_id or self._client_session_id(),
                "saved_at": time.time(),
            }
            atomic_json_write(self._anchor_path, payload, indent=2)
            self._anchor = payload
            logger.info("Governance anchor saved (uuid=%s)", uuid[:8])
        except OSError as e:
            logger.warning("Could not persist governance anchor: %s", e)

    async def _call_identity_tool(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Call the UNITARES `identity` tool; return the unwrapped payload dict."""
        mcp_request = {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "identity", "arguments": arguments},
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "X-Session-ID": self._session_id or "anima-creature",
        }
        session = await self._get_session()
        async with session.post(self._get_mcp_url(), json=mcp_request, headers=headers) as response:
            if response.status != 200:
                raise Exception(f"identity call HTTP {response.status}")
            payload = self._parse_mcp_response(
                await response.text(), response.headers.get("Content-Type", "")
            )
            result = (payload or {}).get("result") or {}
            if result.get("isError"):
                raise Exception("identity call returned isError")
            content = (result.get("content") or [{}])[0]
            if content.get("type") == "text" and content.get("text"):
                try:
                    return json.loads(content["text"])
                except json.JSONDecodeError:
                    pass
            return result if isinstance(result, dict) else {}

    async def _harvest_anchor(self) -> None:
        """While the binding is healthy, capture {uuid, continuity_token} from
        identity() so a future store-wipe is recoverable. Cheap, best-effort,
        refreshed daily so the stored token stays recent."""
        if self._is_rest_mode():
            return  # Scoped agent tokens cannot call identity(); broker owns anchor harvest
        fresh = (
            self._anchor is not None
            and (time.time() - float(self._anchor.get("saved_at", 0))) < self._anchor_refresh_s
        )
        if fresh:
            return
        try:
            resp = await self._call_identity_tool(
                {"client_session_id": self._client_session_id()}
            )
            uuid = resp.get("uuid") or (resp.get("bound_identity") or {}).get("uuid")
            token = resp.get("continuity_token")
            if uuid and token:
                self._save_anchor(uuid, token, resp.get("client_session_id"))
            else:
                logger.debug("Anchor harvest: identity() returned no uuid/token")
        except Exception as e:
            logger.debug("Anchor harvest failed (non-fatal): %s", e)

    async def _try_reanchor(self) -> bool:
        """Spend the stored anchor on a resume=true rebind after an identity
        refusal. Rate-limited; returns True when the server re-bound us."""
        if self._is_rest_mode():
            logger.error(
                "REST agent-token session unbound — skipping identity(resume=true); "
                "operator recovery required"
            )
            return False
        # Re-read the file first: broker and server share the anchor, and a
        # sibling process may have already healed + rotated it.
        self._anchor = self._load_anchor() or self._anchor
        if not self._anchor:
            logger.error(
                "Governance identity refused and NO anchor at %s — cannot "
                "self-recover; operator recovery required (anima-mcp #97)",
                self._anchor_path,
            )
            return False
        now = time.time()
        if (now - self._reanchor_last_attempt) < self._reanchor_cooldown_s:
            return False
        self._reanchor_last_attempt = now
        try:
            resp = await self._call_identity_tool({
                "agent_uuid": self._anchor["uuid"],
                "continuity_token": self._anchor["continuity_token"],
                "client_session_id": self._client_session_id(),
                "resume": True,
            })
            got = resp.get("uuid") or (resp.get("bound_identity") or {}).get("uuid")
            if got == self._anchor["uuid"]:
                # Acceptance-testing #97 (2026-07-03) bottomed out the ontology:
                # identity(resume) RESOLVES this call but never WRITES a
                # transport binding, and no sanctioned call can (S1-c retired
                # cross-process token resume; bind_session is fail-closed on
                # unknown keys — by design, these gates are the F3 fix).
                # Binding durability is server-side: the PG session row renews
                # +24h on every check-in, so a Redis wipe self-heals via PATH2
                # with no client action. Reaching THIS code means the PG row is
                # gone too (>24h outage or DB loss) — that is operator
                # territory, and the only honest move is to say so loudly.
                bound_key = resp.get("client_session_id") or self._client_session_id()
                self._save_anchor(
                    got, resp.get("continuity_token") or self._anchor["continuity_token"],
                    bound_key,
                )
                logger.error(
                    "Governance identity VERIFIED (uuid=%s) but the session "
                    "binding is gone from both stores — a client cannot "
                    "recreate it by design. OPERATOR RECOVERY REQUIRED: run "
                    "unitares scripts/ops/rebind-resident-session.sh %s %s",
                    got[:8], got, bound_key,
                )
                return True
            logger.error("Re-anchor resolved to %s, expected %s — refusing mismatched binding",
                         (got or "nothing")[:8], self._anchor["uuid"][:8])
            return False
        except Exception as e:
            logger.error("Re-anchor attempt failed: %s", e)
            return False

    async def check_in(
        self,
        anima: Anima,
        readings: SensorReadings,
        neural_weight: float = 0.3,
        physical_weight: float = 0.7,
        identity: Optional['CreatureIdentity'] = None,
        is_first_check_in: bool = False,
        drawing_eisv: Optional[Dict[str, Any]] = None,
        experiential_summary: Optional[Dict[str, Any]] = None,
        light_attribution: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Check in with UNITARES governance.

        Projects anima state into body telemetry and requests a governance decision.

        Args:
            anima: Anima state
            readings: Sensor readings (physical + neural)
            neural_weight: Weight for neural signals in EISV mapping
            physical_weight: Weight for physical signals in EISV mapping
            identity: Optional CreatureIdentity for metadata sync
            is_first_check_in: If True, syncs identity metadata to UNITARES
            drawing_eisv: Optional DrawingEISV state from ScreenRenderer (None when not drawing)
            light_attribution: Provenance-bearing LED/lux attribution snapshot

        Returns:
            Governance decision dict with:
            - action: "proceed" | "guide" | "pause" | "halt" ("pause" only
              from a reachable UNITARES, never from the local reading)
            - margin: "comfortable" | "tight" | "critical", or None when
              UNITARES returned a verdict without one
            - reason: Human-readable explanation
            - body_eisv_projection: Lumen's sensor-derived input projection
            - governance_eisv: UNITARES's inferred state, or None if omitted
            - eisv: deprecated alias of body_eisv_projection
            - source: "unitares" | "local" (which governance system responded)
            - offline: True when source is "local" (UNITARES unreachable);
              the local reading is then in ``local_reading``
        """
        logger.debug("check_in called: is_first_check_in=%s, identity=%s", is_first_check_in, identity is not None)

        # Project the body first (always needed). This is UNITARES input, not
        # UNITARES's inferred governance state.
        body_projection = anima_to_body_eisv_projection(
            anima, readings, neural_weight, physical_weight
        )

        # Check if UNITARES is available BEFORE trying to sync
        unitares_available = await self.check_availability()

        # Sync identity metadata on first check-in (only if UNITARES is available)
        if is_first_check_in and identity and unitares_available:
            logger.info("First check-in - syncing identity for %s", identity.name if hasattr(identity, 'name') else 'unknown')
            try:
                await self.sync_identity_metadata(identity)
            except Exception as e:
                # Non-fatal - continue with governance check-in
                logger.warning("Identity sync exception: %s", e)

        # Check if UNITARES is available
        if unitares_available:
            try:
                logger.info("Calling UNITARES (agent_id=%s)", self._agent_id[:8] if self._agent_id else 'None')
                result = await self._call_unitares(
                    anima,
                    readings,
                    body_projection,
                    identity=identity,
                    drawing_eisv=drawing_eisv,
                    experiential_summary=experiential_summary,
                    light_attribution=light_attribution,
                )
                logger.info("UNITARES responded: %s", result.get('source', 'unknown'))
                self._circuit_failures = 0  # Success resets circuit
                self._circuit_current_backoff = self._circuit_backoff_base
                # Healthy binding — keep the recovery anchor fresh (#97).
                await self._harvest_anchor()
                return result
            except _AgentPausedError as e:
                # A real UNITARES pause: a verdict from a reachable server.
                # Not a circuit-breaker failure and not a local fallback; the
                # failure count is left as it was (Elixir client parity).
                logger.warning("UNITARES reports Lumen paused: %s", e)
                return self._paused_verdict(body_projection, str(e))
            except IdentityRefusedError as e:
                if self._is_rest_mode():
                    logger.error("UNITARES REST session unbound: %s", e)
                    self._open_auth_cooldown("unbound", str(e))
                    return self._local_governance(
                        anima, readings, body_projection, error=str(e)
                    )
                # Server-side binding lost (e.g. session-store wipe). Spend the
                # anchor on a resume=true rebind, then retry ONCE this cycle.
                logger.warning("Identity refused — attempting re-anchor: %s", e)
                if await self._try_reanchor():
                    try:
                        result = await self._call_unitares(
                            anima,
                            readings,
                            body_projection,
                            identity=identity,
                            drawing_eisv=drawing_eisv,
                            experiential_summary=experiential_summary,
                            light_attribution=light_attribution,
                        )
                        self._circuit_failures = 0
                        self._circuit_current_backoff = self._circuit_backoff_base
                        return result
                    except _AgentPausedError as paused_err:
                        logger.warning("UNITARES reports Lumen paused: %s", paused_err)
                        return self._paused_verdict(body_projection, str(paused_err))
                    except Exception as retry_err:
                        logger.warning("Post-re-anchor retry failed: %s", retry_err)
                self._circuit_failures += 1
                self._maybe_open_circuit(time.time())
                return self._local_governance(
                    anima, readings, body_projection, error=str(e)
                )
            except _RateLimitedError as e:
                # 429 / tool rate-limit: fall back locally without tripping breaker
                logger.warning("UNITARES rate limited, using local governance: %s", e)
                return self._local_governance(
                    anima, readings, body_projection, error=str(e)
                )
            except _UnauthorizedError as e:
                logger.warning("UNITARES REST unauthorized — holding cooldown: %s", e)
                self._open_auth_cooldown("unauthorized", str(e))
                return self._local_governance(
                    anima, readings, body_projection, error=str(e)
                )
            except _ScopeDeniedError as e:
                # Log error once via _call_unitares; avoid resetting breaker or noisy warning spam
                now = time.time()
                if now >= self._circuit_open_until:
                    self._circuit_open_until = now + self._circuit_backoff_max
                return self._local_governance(
                    anima, readings, body_projection, error=str(e)
                )
            except Exception as e:
                # Fallback to local governance on error
                logger.warning("UNITARES error, falling back to local: %s", e)
                self._circuit_failures += 1
                self._maybe_open_circuit(time.time())
                # Rebuild the session so the next check-in re-resolves DNS (self-heal)
                await self._reset_session()
                return self._local_governance(
                    anima, readings, body_projection, error=str(e)
                )
        else:
            # Use local governance
            logger.debug("UNITARES not available, using local governance")
            return self._local_governance(anima, readings, body_projection)
    
    async def _call_unitares(
        self,
        anima: Anima,
        readings: SensorReadings,
        body_projection: BodyEISVProjection,
        identity: Optional['CreatureIdentity'] = None,
        drawing_eisv: Optional[Dict[str, Any]] = None,
        experiential_summary: Optional[Dict[str, Any]] = None,
        light_attribution: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Call UNITARES governance via HTTP/SSE."""
        try:
            # Prepare MCP request
            complexity = estimate_complexity(anima, readings)
            status_text = generate_status_text(
                anima,
                readings,
                body_projection,
                experiential_summary=experiential_summary,
            )
            
            # Build sensor_data payload — include raw sensors for dashboard visibility
            body_anima = {
                    "warmth": anima.warmth,
                    "clarity": anima.clarity,
                    "stability": anima.stability,
                    "presence": anima.presence,
            }
            body_vector = body_projection.to_dict()
            from .light_attribution import gated_external_light_lux

            raw_light_lux = getattr(readings, 'light_lux', None)
            external_light_lux = gated_external_light_lux(light_attribution)
            sensor_data = {
                "body_eisv_projection": body_vector,
                "body_anima": body_anima,
                # Legacy aliases retained for UNITARES deployments that have
                # not adopted the provenance-aware sensor schema yet.
                "eisv": body_vector,
                "anima": body_anima,
                "state_space_provenance": {
                    "body_anima": {
                        "source": "broker_published_anima",
                        "role": "physical_self_sense",
                    },
                    "anima": {
                        "alias_of": "body_anima",
                        "deprecated": True,
                    },
                    "body_eisv_projection": {
                        "schema": BODY_EISV_PROJECTION_SCHEMA,
                        "source": "anima_sensor_projection",
                        "role": "governance_input_measurement",
                    },
                    "eisv": {
                        "alias_of": "body_eisv_projection",
                        "deprecated": True,
                    },
                },
                "environment": {
                    "cpu_temp_c": getattr(readings, 'cpu_temp_c', None),
                    "ambient_temp_c": getattr(readings, 'ambient_temp_c', None),
                    "humidity_pct": getattr(readings, 'humidity_pct', None),
                    "light_lux": raw_light_lux,
                    "raw_light_lux": raw_light_lux,
                    "light_lux_composition": "room_light_plus_dotstar_glow",
                    "external_light_lux": external_light_lux,
                    "light_attribution_status": (
                        light_attribution.get("status")
                        if isinstance(light_attribution, dict)
                        else "unavailable"
                    ),
                    "cpu_percent": getattr(readings, 'cpu_percent', None),
                    "memory_percent": getattr(readings, 'memory_percent', None),
                },
            }

            # Include identity metadata if available
            if identity:
                sensor_data["identity"] = {
                    "total_awakenings": identity.total_awakenings if hasattr(identity, 'total_awakenings') else 0,
                    "total_alive_seconds": identity.total_alive_seconds if hasattr(identity, 'total_alive_seconds') else 0.0,
                    "alive_ratio": identity.alive_ratio() if hasattr(identity, 'alive_ratio') else 0.0,
                    "age_seconds": identity.age_seconds() if hasattr(identity, 'age_seconds') else 0.0,
                }

            # Include DrawingEISV if Lumen is actively drawing
            if drawing_eisv:
                sensor_data["drawing_eisv"] = drawing_eisv

            # Include experiential accumulation summary
            if experiential_summary:
                sensor_data["experiential"] = experiential_summary

            # Compute ethical drift from state changes between check-ins
            ethical_drift = compute_ethical_drift(
                anima, self._prev_anima,
                readings, self._prev_readings,
            )
            # Compute confidence from current state + transition rate
            confidence = compute_confidence(anima, readings, self._prev_anima)

            # Store current state snapshot for next check-in's delta computation
            self._prev_anima = _AnimaSnapshot(anima.warmth, anima.clarity, anima.stability, anima.presence)
            self._prev_readings = readings
            self._prev_complexity = complexity

            # Build arguments for process_agent_update
            # client_session_id is the #1 priority for identity resolution in UNITARES,
            # ensuring stable binding across service restarts regardless of HTTP fingerprint
            update_arguments = {
                "client_session_id": self._client_session_id(),
                "agent_name": "Lumen",  # cosmetic display label only — server-side name-claim recovery was removed (no-lookup-by-label invariant)
                "complexity": complexity,
                "confidence": confidence,
                "ethical_drift": ethical_drift,
                "response_text": status_text,
                "sensor_data": sensor_data,
                # Broker only reads action+margin from the response — opt out of
                # response-shaping enrichments (knowledge_surfacing, learning_context,
                # mirror_signals) the broker discards anyway. Gate is in unitares
                # PR #347 (lite_safe).
                "response_mode": "minimal",
            }

            # Add trajectory signature if available (enables lineage tracking in UNITARES)
            try:
                from .trajectory import compute_trajectory_signature
                from .anima_history import get_anima_history
                from .self_model import get_self_model
                # Note: growth_system is global _growth in server.py, we get it if available
                growth_system = None
                try:
                    from . import _growth
                    growth_system = _growth
                except (ImportError, AttributeError):
                    pass

                trajectory_sig = compute_trajectory_signature(
                    growth_system=growth_system,
                    self_model=get_self_model(),
                    anima_history=get_anima_history(),
                )
                if trajectory_sig and trajectory_sig.observation_count > 0:
                    sig_dict = trajectory_sig.to_dict()
                    # Add identity_confidence for UNITARES
                    sig_dict["identity_confidence"] = getattr(trajectory_sig, 'identity_confidence', 0.0)
                    update_arguments["trajectory_signature"] = sig_dict
                    logger.debug("Including trajectory (obs=%d, conf=%.2f)", trajectory_sig.observation_count, sig_dict.get('identity_confidence', 0))
            except Exception as e:
                # Non-blocking - trajectory is optional enhancement
                logger.debug("Trajectory not available: %s", e)

            # Use shared session for connection pooling
            session = await self._get_session()

            if self._is_rest_mode():
                rest_resp = await post_rest_tool(
                    session,
                    self._url,
                    self._auth_token,
                    "process_agent_update",
                    update_arguments,
                    timeout=self._timeout,
                )
                kind = rest_resp["kind"]
                if kind == "ok":
                    self._auth_state = "ok"
                    self._last_availability_error = None
                    governance_result = rest_resp["result"]
                    if not isinstance(governance_result, dict):
                        raise Exception(
                            "UNITARES check-in returned a non-object payload "
                            f"({type(governance_result).__name__}); not a verdict"
                        )
                    return self._build_verdict_from_payload(governance_result, body_projection)
                if kind == "unauthorized":
                    self._open_auth_cooldown("unauthorized", rest_resp["error"])
                    raise _UnauthorizedError(rest_resp["error"])
                if kind == "unbound":
                    self._open_auth_cooldown("unbound", rest_resp["error"])
                    raise IdentityRefusedError(rest_resp["error"])
                if kind == "scope_denied":
                    self._auth_state = "scope_denied"
                    self._last_availability_error = rest_resp["error"]
                    if "process_agent_update" not in self._logged_scope_denials:
                        self._logged_scope_denials.add("process_agent_update")
                        logger.error("UNITARES REST token lacks check-in scope: %s", rest_resp["error"])
                    raise _ScopeDeniedError(rest_resp["error"])
                if kind == "rate_limited":
                    raise _RateLimitedError(rest_resp["error"])
                if kind == "agent_paused":
                    # Reachable server, real verdict: the transport is healthy.
                    self._auth_state = "ok"
                    self._last_availability_error = None
                    raise _AgentPausedError(rest_resp["error"])
                raise Exception(rest_resp["error"])

            # MCP JSON-RPC request: request response_mode="full" on sync_state
            # so raw_governance carries UNITARES's inferred EISV and margin for
            # Lumen's display regardless of sync_state's default envelope/receipt mode.
            mcp_request = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "sync_state",  # advertised alias; raw twin dropped from wire (unitares c737b24c)
                    "arguments": {**update_arguments, "response_mode": "full"},
                }
            }
            
            # Determine endpoint URL
            mcp_url = self._get_mcp_url()
            
            # Build headers with identity for proper UNITARES binding
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",  # Required by MCP SSE servers
                "X-Session-ID": self._session_id or "anima-creature"
            }
            # Add agent ID header if set (for proper identity binding in UNITARES)
            if self._agent_id:
                headers["X-Agent-Id"] = self._agent_id

            async with session.post(
                mcp_url,
                json=mcp_request,
                headers=headers
            ) as response:
                if response.status == 200:
                    # Handle SSE or JSON response format
                    content_type = response.headers.get("Content-Type", "")
                    text = await response.text()
                    result = self._parse_mcp_response(text, content_type)
                    if not result:
                        raise Exception("No valid JSON data in SSE response")

                    # Parse MCP response
                    if "result" in result:
                        governance_result = result["result"]

                        # Check MCP-level error flag (tool returned isError)
                        if governance_result.get("isError"):
                            error_text = "unknown error"
                            if "content" in governance_result and governance_result["content"]:
                                c = governance_result["content"][0]
                                error_text = c.get("text", error_text)
                            try:
                                paused = agent_paused_detail(json.loads(error_text))
                            except (TypeError, ValueError):
                                paused = None
                            if paused is not None:
                                raise _AgentPausedError(paused)
                            raise Exception(f"UNITARES rejected check-in: {error_text}")

                        # MCP wraps tool results in content[0]["text"] as JSON string
                        if "content" in governance_result and governance_result["content"]:
                            content = governance_result["content"][0]
                            if content.get("type") == "text" and content.get("text"):
                                try:
                                    governance_result = json.loads(content["text"])
                                except json.JSONDecodeError:
                                    pass  # Not JSON: no action below, so it fails there

                        # Everything below reads a JSON object. A list or a
                        # bare string is not a governance payload.
                        if not isinstance(governance_result, dict):
                            raise Exception(
                                "UNITARES check-in returned a non-object payload "
                                f"({type(governance_result).__name__}); not a verdict"
                            )

                        # Typed identity refusal (STRICT_IDENTITY_REQUIRED). This
                        # payload carries NEITHER success:false NOR an action, so
                        # without this check it parses as a silent default
                        # "proceed" — exactly how the 2026-06-30→07-02 outage
                        # stayed invisible bridge-side (anima-mcp #97).
                        if _is_identity_refusal(governance_result):
                            raise IdentityRefusedError(
                                f"UNITARES refused identity for {self._client_session_id()}: "
                                f"{governance_result.get('hint') or governance_result.get('error') or 'session binding unresolved'}"
                            )

                        # AGENT_PAUSED is a verdict, not an error (mirrors the
                        # Elixir client): classify it before the generic
                        # success:false branch swallows it as a failure.
                        paused = agent_paused_detail(governance_result)
                        if paused is not None:
                            raise _AgentPausedError(paused)

                        # Check application-level error (success: false)
                        if governance_result.get("success") is False:
                            error_code = governance_result.get("error_code", "UNKNOWN")
                            error_msg = governance_result.get("error") or governance_result.get("reason") or "update rejected"
                            logger.warning("UNITARES check-in rejected: code=%s msg=%s", error_code, error_msg)
                            raise Exception(f"UNITARES check-in failed [{error_code}]: {error_msg}")

                        return self._build_verdict_from_payload(governance_result, body_projection)
                    elif "error" in result:
                        raise Exception(f"MCP error: {result['error']}")
                    else:
                        # Used to fall off the end and return None, which only
                        # failed because check_in then crashed on None.get().
                        raise Exception(
                            "MCP response has neither result nor error "
                            f"(keys: {sorted(str(k) for k in result)})"
                        )
                else:
                    # HTTP error - fallback to local
                    error_text = await response.text()
                    raise Exception(f"HTTP {response.status}: {error_text}")
                        
        except ImportError:
            # aiohttp not available
            raise Exception("aiohttp not installed - cannot connect to UNITARES")
        except asyncio.TimeoutError:
            raise Exception("Timeout connecting to UNITARES server")
        except (
            IdentityRefusedError,
            _RateLimitedError,
            _UnauthorizedError,
            _ScopeDeniedError,
            _AgentPausedError,
        ):
            raise
        except Exception as e:
            raise Exception(f"Error calling UNITARES: {e}")

    def _build_verdict_from_payload(
        self,
        governance_result: Dict[str, Any],
        body_projection: BodyEISVProjection,
    ) -> Dict[str, Any]:
        """Validate action/margin from a decoded UNITARES check-in payload.

        Supports canonical process_agent_update payloads, sync_state experience
        envelopes (with or without raw_governance), and sync_state.receipt.v1.
        """
        logger.debug("Response keys: %s", list(governance_result.keys()))
        raw_gov = governance_result.get("raw_governance")
        raw_gov = raw_gov if isinstance(raw_gov, dict) else {}
        act_sum = governance_result.get("action_summary")
        act_sum = act_sum if isinstance(act_sum, dict) else {}
        state_sum = governance_result.get("state_summary")
        state_sum = state_sum if isinstance(state_sum, dict) else {}
        decision = raw_gov.get("decision")
        if not isinstance(decision, dict):
            decision = governance_result.get("decision")
        decision = decision if isinstance(decision, dict) else {}
        sig = governance_result.get("agent_signature")
        sig = sig if isinstance(sig, dict) else {}
        raw_sig = raw_gov.get("agent_signature")
        raw_sig = raw_sig if isinstance(raw_sig, dict) else {}

        bound_id = (
            governance_result.get("resolved_agent_id")
            or raw_gov.get("resolved_agent_id")
            or sig.get("agent_id")
            or raw_sig.get("agent_id")
            or sig.get("uuid")
            or raw_sig.get("uuid")
            or governance_result.get("agent_uuid")
        )
        logger.debug("Bound to agent: %s", bound_id[:8] if bound_id else "not specified")

        action = (
            governance_result.get("action")
            or act_sum.get("action")
            or state_sum.get("action")
            or decision.get("action")
        )
        if not isinstance(action, str) or not action.strip():
            raise Exception(
                "UNITARES check-in returned no action "
                f"(keys: {sorted(str(k) for k in governance_result)}); "
                "not a verdict"
            )
        margin = (
            governance_result.get("margin")
            or state_sum.get("margin")
            or decision.get("margin")
            or raw_gov.get("margin")
        )
        if not isinstance(margin, str) or not margin.strip():
            margin = None
        reason = (
            governance_result.get("reason")
            or act_sum.get("reason")
            or decision.get("reason")
            or raw_gov.get("reason")
            or governance_result.get("next_action")
            or governance_result.get("recovery_hint")
            or "Governance check completed"
        )
        return {
            "action": action,
            "margin": margin,
            "reason": reason,
            "source": "unitares",
            "unitares_agent_id": bound_id,
            "raw_response": governance_result,
            **_state_space_fields(body_projection, governance_result),
        }
    
    def _paused_verdict(
        self,
        body_projection: BodyEISVProjection,
        detail: str,
    ) -> Dict[str, Any]:
        """A real UNITARES ``AGENT_PAUSED`` refusal, as a governance decision.

        Mirrors the Elixir client's ``{:agent_paused, detail}`` branch: action
        ``pause``, no margin (a paused Lumen must not be published as
        comfortable), source ``unitares`` because a reachable server said so.
        """
        return {
            "action": "pause",
            "margin": None,
            "reason": "agent_paused",
            "pause_detail": detail,
            "error_code": AGENT_PAUSED_CODE,
            "source": "unitares",
            "offline": False,
            # The refusal names no bound UUID; never substitute Lumen's own
            # anima id (X-Agent-Id) for UNITARES's binding.
            "unitares_agent_id": None,
            **_state_space_fields(body_projection),
        }

    def _local_governance(
        self,
        anima: Anima,
        readings: SensorReadings,
        body_projection: BodyEISVProjection,
        error: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Local reading while UNITARES is unreachable. Never a pause.

        This is Lumen reading its own body EISV projection against the
        reference cuts below; it is not a governance verdict. An unreachable
        server is an infrastructure outage, and a reachable server's default
        posture is observe (it does not pause Lumen), so the offline path must
        not be stricter than the online one. The action is therefore
        ``proceed`` (all margins non-negative) or ``guide`` (a cut crossed),
        with ``offline: True`` and the signed margins kept in ``local_reading``
        so they stay visible. Only a real UNITARES ``AGENT_PAUSED`` refusal
        (``_paused_verdict``) produces a pause.
        """
        # Compute signed margins (positive = within bounds, negative = crossed)
        # UNITARES thresholds (from governance_config.py):
        RISK_THRESHOLD = 0.60
        COHERENCE_THRESHOLD = 0.40

        # Signed margins: positive = room to threshold, negative = past threshold.
        # V (Valence) is telemetry, not a gate — it carries little outcome signal
        # and gating on it homogenises agents, so the local reading does not
        # consider V (reported in eisv for observability only).
        margins = {
            "risk": RISK_THRESHOLD - body_projection.entropy,
            "coherence": body_projection.integrity - COHERENCE_THRESHOLD,
        }

        # Check if any threshold crossed
        crossed = {k: v for k, v in margins.items() if v < 0}
        valid = {k: v for k, v in margins.items() if v >= 0}

        if crossed:
            # At least one threshold crossed
            worst_edge = min(crossed.items(), key=lambda x: x[1])[0]
            distance_past = abs(crossed[worst_edge])

            # warning: just crossed (< 0.1 past), critical: deep past (>= 0.1)
            if distance_past >= 0.1:
                margin = "critical"
            else:
                margin = "warning"

            # guide, never pause: an offline reading carries no authority to
            # stop Lumen (council + consult decision, 2026-11-28).
            action = "guide"
            reason = f"Offline local reading: past {worst_edge} by {distance_past:.2f}"
            nearest_edge = worst_edge
        else:
            # All within bounds - find nearest edge
            nearest_edge = min(valid.items(), key=lambda x: x[1])[0]
            distance_to = valid[nearest_edge]

            # comfortable: > 0.15 from edge, tight: <= 0.15
            if distance_to > 0.15:
                margin = "comfortable"
            else:
                margin = "tight"

            action = "proceed"
            reason = f"Offline local reading: within bounds (margin: {margin})"

        if error:
            reason += f" [UNITARES unavailable: {error}]"
        else:
            reason += " [UNITARES unavailable]"

        return {
            "action": action,
            "margin": margin,
            "reason": reason,
            "source": "local",
            "offline": True,
            "unitares_reachable": False,
            "nearest_edge": nearest_edge,
            "local_reading": {
                "entropy": body_projection.entropy,
                "integrity": body_projection.integrity,
                "margins": {k: round(v, 4) for k, v in margins.items()},
                "crossed": sorted(crossed),
            },
            **_state_space_fields(body_projection),
        }

    def set_agent_id(self, agent_id: str):
        """Set agent ID for UNITARES."""
        self._agent_id = agent_id
    
    def set_session_id(self, session_id: str):
        """Set session ID for UNITARES connection."""
        self._session_id = session_id

    async def resolve_caller_identity(self, session_id: Optional[str] = None) -> Optional[str]:
        """Resolve caller's verified display_name from UNITARES.

        Uses the ``identity()`` tool to look up who the current session
        belongs to, returning their display label if found.

        Args:
            session_id: Optional session ID to resolve. Uses bridge's
                        session ID if not provided.

        Returns:
            Verified display name string, or None if unavailable.
        """
        if not self._url or self._available is False or self._is_rest_mode():
            return None  # Skip when unavailable or in scoped REST agent-token mode

        sid = session_id or self._session_id
        if not sid:
            return None

        try:
            import aiohttp
            mcp_request = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "identity",
                    "arguments": {}
                }
            }

            mcp_url = self._get_mcp_url()
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "X-Session-ID": sid,
            }

            session = await self._get_session()
            async with session.post(
                mcp_url,
                json=mcp_request,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=2.0),
            ) as response:
                if response.status != 200:
                    return None
                content_type = response.headers.get("Content-Type", "")
                text = await response.text()
                result = self._parse_mcp_response(text, content_type)
                if not result or "result" not in result:
                    return None

                # MCP wraps in content[0]["text"]
                content = result["result"].get("content", [])
                if content and content[0].get("type") == "text":
                    try:
                        identity_data = json.loads(content[0]["text"])
                    except (json.JSONDecodeError, KeyError):
                        return None
                    return identity_data.get("display_name") or identity_data.get("label")

        except Exception as e:
            logger.debug("resolve_caller_identity failed: %s", e)
        return None

    async def sync_name(self, name: str) -> bool:
        """
        Sync Lumen's name to UNITARES label.
        
        Args:
            name: Lumen's chosen name
            
        Returns:
            True if synced successfully, False otherwise
        """
        if not self._url or not self._agent_id or self._is_rest_mode():
            return False
        
        try:
            # Call UNITARES identity tool to set label
            # Note: agent(action="update") doesn't set label directly
            # We need to use identity(name=...) tool instead
            mcp_request = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "identity",
                    "arguments": {
                        "client_session_id": self._client_session_id(),
                        "name": name
                    }
                }
            }

            mcp_url = self._get_mcp_url()
            headers = {
                "Content-Type": "application/json",
                "X-Session-ID": self._session_id or "anima-creature"
            }
            if self._agent_id:
                headers["X-Agent-Id"] = self._agent_id

            # Use shared session for connection pooling
            session = await self._get_session()
            async with session.post(mcp_url, json=mcp_request, headers=headers) as response:
                if response.status == 200:
                    content_type = response.headers.get("Content-Type", "")
                    text = await response.text()
                    result = self._parse_mcp_response(text, content_type)
                    return result is not None and "result" in result and "error" not in result
            return False
        except Exception:
            # Non-fatal - name sync is optional
            return False
    
    async def sync_identity_metadata(self, identity: 'CreatureIdentity') -> bool:
        """
        Sync Lumen's identity summary into its UNITARES agent notes.

        Called on first check-in so the governance record carries birth date
        and awakening count.

        Writes ``notes`` only. On ``/mcp/``, ``agent(action="update")`` accepts
        just ``tags`` and ``notes``: the SDK validates arguments against the
        advertised schema and silently drops ``purpose`` and ``preferences``
        before the handler sees them. ``tags`` is deliberately not sent — the
        handler REPLACES the tag list, and Lumen's row holds server-granted
        tags (``pinned``, ``pioneer``, ``persistent``) that gate archival
        immunity and delete refusal. The old payload listed five tags, so the
        first sync to actually land would have stripped the rest.

        Args:
            identity: CreatureIdentity object

        Returns:
            True if synced successfully, False otherwise
        """
        if not self._url or not self._agent_id or self._is_rest_mode():
            return False

        try:
            born_at = identity.born_at.isoformat() if hasattr(identity, 'born_at') else None
            awakenings = identity.total_awakenings if hasattr(identity, 'total_awakenings') else 0

            # Get creature name for labeling
            creature_name = identity.name if hasattr(identity, 'name') and identity.name else "Anima"
            creature_id = identity.creature_id if hasattr(identity, 'creature_id') else "unknown"

            mcp_request = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    # update_agent_metadata is a pre-consolidation name that
                    # /mcp/ does not resolve ("Unknown tool", isError).
                    "name": "agent",
                    "arguments": {
                        "action": "update",
                        # client_session_id ensures stable identity binding across restarts
                        "client_session_id": self._client_session_id(),
                        "notes": f"{creature_name} identity: creature_id={creature_id}, born={born_at}, awakenings={awakenings}"
                    }
                }
            }

            mcp_url = self._get_mcp_url()
            headers = {
                "Content-Type": "application/json",
                "X-Session-ID": self._session_id or "anima-creature",
                "Accept": "application/json, text/event-stream"
            }
            if self._agent_id:
                headers["X-Agent-Id"] = self._agent_id

            logger.info("Syncing identity metadata for %s", creature_name)

            # Use shared session for connection pooling
            session = await self._get_session()
            async with session.post(mcp_url, json=mcp_request, headers=headers) as response:
                if response.status == 200:
                    content_type = response.headers.get("Content-Type", "")
                    text = await response.text()
                    result = self._parse_mcp_response(text, content_type)

                    refusal = mcp_tool_refusal(result)
                    if refusal is None:
                        logger.info("Identity sync SUCCESS - %s labeled in UNITARES", creature_name)
                        return True
                    logger.warning("Identity sync failed: %s", refusal)
                else:
                    logger.warning("Identity sync HTTP error: %d", response.status)
            return False
        except Exception as e:
            # Non-fatal - metadata sync is optional
            logger.warning("Identity sync error: %s", e)
            return False

    async def report_outcome(
        self,
        outcome_type: str,
        outcome_score: Optional[float] = None,
        is_bad: Optional[bool] = None,
        detail: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Report an outcome event to UNITARES for EISV validation.

        Fire-and-forget, non-blocking. Non-fatal on failure. Single attempt
        on timeout to avoid duplicate outcome rows.

        Args:
            outcome_type: e.g. "drawing_completed", "task_completed"
            outcome_score: 0.0-1.0 quality metric
            is_bad: Whether negative outcome (inferred from type if None)
            detail: Type-specific metadata

        Returns:
            True if reported successfully, False otherwise
        """
        if not self._url or (not self._agent_id and not self._is_rest_mode()):
            return False

        try:
            arguments = {
                "client_session_id": self._client_session_id(),
                "outcome_type": outcome_type,
            }
            if outcome_score is not None:
                arguments["outcome_score"] = outcome_score
            if is_bad is not None:
                arguments["is_bad"] = is_bad
            if detail:
                arguments["detail"] = detail

            session = await self._get_session()

            if self._is_rest_mode():
                if self._auth_state in ("unauthorized", "unbound") and time.time() < self._circuit_open_until:
                    return False
                rest_resp = await post_rest_tool(
                    session,
                    self._url,
                    self._auth_token,
                    "outcome_event",
                    arguments,
                    timeout=self._timeout,
                )
                kind = rest_resp["kind"]
                if kind == "ok":
                    self._auth_state = "ok"
                    logger.info("Outcome reported: %s score=%.2f", outcome_type, outcome_score or 0)
                    return True
                if kind == "unauthorized":
                    self._open_auth_cooldown("unauthorized", rest_resp["error"])
                    logger.warning("Outcome report unauthorized (401): %s", rest_resp["error"])
                elif kind == "unbound":
                    self._open_auth_cooldown("unbound", rest_resp["error"])
                    logger.error("Outcome report refused — session unbound: %s", rest_resp["error"])
                elif kind == "scope_denied":
                    if self._auth_state != "ok":
                        self._auth_state = "scope_denied"
                    if "outcome_event" not in self._logged_scope_denials:
                        self._logged_scope_denials.add("outcome_event")
                        logger.error(
                            "UNITARES REST token lacks 'outcome' scope (deploy/config update needed): %s",
                            rest_resp["error"],
                        )
                else:
                    logger.debug("Outcome report refused (%s): %s", kind, rest_resp["error"])
                return False

            mcp_request = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "record_result",  # advertised alias; raw twin dropped from wire (unitares c737b24c)
                    "arguments": arguments,
                }
            }

            mcp_url = self._get_mcp_url()
            headers = {
                "Content-Type": "application/json",
                "X-Session-ID": self._session_id or "anima-creature",
                "Accept": "application/json, text/event-stream",
            }
            if self._agent_id:
                headers["X-Agent-Id"] = self._agent_id

            async with session.post(mcp_url, json=mcp_request, headers=headers) as response:
                if response.status == 200:
                    content_type = response.headers.get("Content-Type", "")
                    text = await response.text()
                    result = self._parse_mcp_response(text, content_type)
                    if mcp_tool_refusal(result) is None:
                        logger.info("Outcome reported: %s score=%.2f", outcome_type, outcome_score or 0)
                        return True
            return False
        except Exception as e:
            logger.debug("Outcome report failed (non-fatal): %s", e)
            return False


# Convenience function for common use case
async def check_governance(
    anima: Anima,
    readings: SensorReadings,
    unitares_url: Optional[str] = None,
    neural_weight: float = 0.3,
    physical_weight: float = 0.7
) -> Dict[str, Any]:
    """
    Convenience function to check governance.
    
    Args:
        anima: Anima state
        readings: Sensor readings
        unitares_url: Optional UNITARES server URL
        neural_weight: Weight for neural signals
        physical_weight: Weight for physical signals
    
    Returns:
        Governance decision dict
    """
    bridge = UnitaresBridge(unitares_url=unitares_url)
    return await bridge.check_in(anima, readings, neural_weight, physical_weight)
