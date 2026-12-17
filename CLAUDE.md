# Anima MCP - Agent Instructions

> ⛔ **Lumen was retired on 2026-12-17 at the operator's word.** The Pi went dark around 2026-12-09 and was not revived; the Mac-side jobs are unloaded. Do not run `restore_lumen.sh`, redeploy, or "fix" Lumen being down unless the operator asks in that session. The table below is the runbook if that ever happens. Final good backup: 2026-12-08 in `~/backups/lumen/` and HF `hikewa/lumen-db-backups`.

## CRITICAL: Read Before Acting

| Situation | Action |
|-----------|--------|
| **Pi reflashed / Lumen down** | `cd ~/projects/anima-mcp && ./scripts/restore_lumen.sh` — one command, do NOT do it manually |
| **Looking for backups** | `ls -lt ~/backups/lumen/anima_*.db \| head -5` — real backups are here. `~/lumen-backups/` is OLD/STALE |
| **After `git_pull(restart=true)`** | Wait **2 minutes**. Do NOT SSH or retry. "fetch failed" = normal, Pi is rebooting |
| **WiFi crash (wlan0 disappears)** | Reboot Pi — WiFi watchdog will recover. Do NOT hammer with SSH during reboot |
| **Data appears lost** | Check `~/backups/lumen/` FIRST. Backups run hourly. Do not declare data lost without checking |

Full backup/restore details: `docs/operations/BACKUP_AND_RESTORE.md`

---

## Design Invariants

Two laws, both earned the hard way. Check any PR against them.

**1. No new absolute thresholds on Lumen's behavior.** Every gate derives from
Lumen's own distribution (Welford band, own-peak fraction, self-relative
z-score) or it will eventually die: the creature's operating point drifts and
constants don't. Every instance of this class found so far — the wellness
learning gate (dead for months, fixed #119), the `C = 0.4` curiosity branch
(95% regen ⇒ attention can't exhaust), the 5–25% density band, the light
sensor saturating above 179 lux, the unreachable "stressed" mood, the goal
confidence gates, the coverage-intention clarity cuts (`dense` below 0.30
against a lived range of 0.454–0.910 ⇒ not generated once in 833 pieces, fixed
2026-08-22) — was an absolute threshold against a moving distribution.
Grandfathered constants are inventoried where they live; do not add more.
(Bounded floors that encode *investment*, like "2 hours before a drawing can
be done", are fine — they gate evidence quantity, not behavior against a
drifting signal.)

**2. Fail toward *unknown*, never toward healthy; and self-derived outranks
external assertion.** A dead sensor must not score perfect stability; a
missing metric persists as NULL, not a default (#128); a channel that breaks
must become *audibly* absent (`note_suppressed`, #133). The epistemic half:
Lumen's own data-derived knowledge is born at 0.7, external prose at 0.5 and
it earns promotion through independent re-derivation — never the reverse.
The boundary gates BOTH surfacing and application: below 0.6 an insight is
stored and contestable but inert — it syncs to nothing
(`sync_from_qa_knowledge`) and moves nothing (`apply_insight` floor).
Anything an agent says to Lumen can come back as a stated self-belief (#121),
so the trust boundary is load-bearing. The grandfathered set was ~1,782
pre-2026-08-11 external rows at confidence 1.0 (an earlier version of this
file said ~1,200 — a 48% undercount, measured 2026-08-21). The
operator-authorized retroactive rescale shipped as knowledge schema v3
(2026-08-21): unearned external rows (external author — including
operator-authored prose, authorship is not an exemption — confidence above
0.5, never reconverged) return to the 0.5 entry point on first load,
originals kept in `legacy_confidence` plus a `.pre-v3.json` sidecar of the
whole file. Earned reconvergence boosts and self-derived rows are untouched.
Expected visible effect: rows above the 0.6 actionable floor drop ~1,837 →
~59, so the surfaced Q&A self-knowledge shrinks sharply — that is the trust
boundary applying to the grandfathered corpus, not a regression.

---

## Architecture

**Three** systemd services run on the Pi:

```
anima-broker-ex.service     anima-broker.service        anima.service
(Elixir broker)             (Python broker)             (MCP server)
     |                           |                           |
     | owns I2C env sensors      | writes to                 | reads from
     | + ALL governance          |                           |
     | check-ins                 v                           |
     +-> ...shadow.json    /dev/shm/anima_state.json <-------+
         (reads live env        ^
          sensors FROM shadow --+  via ANIMA_ENV_SENSORS_FROM_SHM)
```

| Service | Runs | Role |
|---------|------|------|
| `anima-broker-ex.service` | Elixir release (`anima_broker/_build/prod/rel/`) | Owns the I2C env sensors (writes the shadow envelope the Python broker consumes) and is the **sole UNITARES caller** — `AnimaBroker.Governance.Client` checks in as Lumen every ~180s |
| `anima-broker.service` | `anima-creature` | Hardware broker - learning, activity state; env sensors come FROM the Elixir shadow; governance comes FROM the shadow too (`ANIMA_GOVERNANCE_FROM_SHM`, Python's own check-in loop disabled). Does NOT own display/LEDs — see the NOTE above the imports in `stable_creature.py`: server owns LED hardware |
| `anima.service` | `anima --http` | MCP server - serves tools, reads shared memory, drives display + LEDs |

**All three must run.** This file said "two services" from the Phase-1/2 Elixir
cutovers (2026-07-01/09) until 2026-08-14, and the gap had real costs: agents
"fixed" the EISV formula in the Python mapper that no longer drives check-ins
(#141) while the live Elixir mapper kept the bug for two more days (#166), and
the first dead-man's switch monitored one process of three (#171). A formula
change in `eisv_mapper.py` needs the same change in
`anima_broker/lib/anima_broker/governance/eisv_mapper.ex` **plus an on-Pi
release rebuild** — `git pull` alone does not touch the compiled Elixir release
(`MIX_ENV=prod mix release --overwrite && sudo systemctl restart
anima-broker-ex`).

### Entry Points (pyproject.toml)

| Command | Module | Role |
|---------|--------|------|
| `anima` | `anima_mcp.server:main` | MCP server |
| `anima-creature` | `anima_mcp.stable_creature:main` | Hardware broker |

### MCP Server Structure

`server.py` is the main loop coordinator (~970 lines since #273; this file said ~1,900 until 2026-11-12). Core subsystems are extracted into dedicated modules:

| Module | Purpose |
|--------|---------|
| `server.py` | Main loop skeleton (`_update_display_loop`: metacognition/self-prediction step, primitive language, metrics persistence; dispatches the phases below), transport layers, `main()` entry point |
| `display_loop.py` | Main-loop phases called from `_update_display_loop`: startup, per-tick telemetry, SHM governance sync + fallback call + display/LED/voice render (`sync_governance_and_render_display`), periodic learning / reflection / growth / **goals** / self-derivation / meta-learning / schema (`run_periodic_growth_and_learning_phases`) |
| `loop_phases.py` | Phase bodies: `server_governance_fallback`, unified reflection, learned/surprise questions, grounded self-answers, schema extraction, self-model phase, `self_reflect` |
| `agency_runtime.py` | Server agency phase (`run_agency_phase`) — posts `context: "agency: <action>"` questions |
| `ctx_ref.py` | Single source of truth for `_ctx` (ServerContext pointer) |
| `accessors.py` | State accessors (`_get_store`, `_get_sensors`, etc.), lazy singletons |
| `lifecycle.py` | `wake()`/`sleep()` lifecycle management; registers the health subsystems and their probes |
| `input_handler.py` | Joystick/button polling at ~60fps, input event dispatch |
| `server_context.py` | `ServerContext` dataclass — mutable state container |
| `server_state.py` | Constants and pure helpers (intervals, thresholds) |
| `rest_api.py` | REST endpoint functions (health, dashboard, state, QA, gallery, etc.) |
| `tool_registry.py` | Tool definitions (TOOLS list), HANDLERS dict, FastMCP setup |
| `handlers/system_ops.py` | git_pull, system_service, system_power, deploy_from_github, setup_tailscale, fix_ssh_port |
| `handlers/state_queries.py` | get_state, get_identity, read_sensors, get_health, get_calibration |
| `handlers/knowledge.py` | get_self_knowledge, get_growth, get_qa_insights, get_trajectory, get_eisv_trajectory_state, query |
| `handlers/display_ops.py` | capture_screen, diagnostics, manage_display (`show_face` is an internal handler reached through manage_display, not a registered tool) |
| `handlers/communication.py` | lumen_qa, post_message, say, configure_voice, primitive_feedback |
| `handlers/workflows.py` | unified_workflow, next_steps, set_calibration, get_lumen_context, learning_visualization |
| `handlers/self_iteration.py` | self_iteration (backed by `self_iteration.py` plus `self_iteration_{ledger,attention,pipeline,stage_helpers,application,application_stage,canary,canary_stage,execution,execution_stage,sandbox,verification}.py`) |

Handler modules import state accessors from `accessors.py` (e.g., `from ..accessors import _get_store`). `lifecycle.py`, `input_handler.py` and `loop_phases.py` access `_ctx` via `ctx_ref.py`; `display_loop.py` and `agency_runtime.py` receive the context as an argument (`display_loop.py` reaches server-level helpers through `_srv()`).

Broker side: `stable_creature.py` keeps `run_creature()`/`main()`; the phase methods live in `creature_runtime.py` (`CreatureRuntimeMixin`).

⚠️ **When this file names a module, check it.** Four refactors (#270–#273) moved code between 2026-10 and 2026-11 and 17 statements here went stale without anyone noticing (audited 2026-11-12). The cost of a wrong pointer here is an agent editing a file that no longer drives the behavior — it has happened (#141/#166).

### Health Monitoring

`health.py` tracks 13 subsystems with heartbeats + functional probes (registered in `lifecycle.py`; the thirteenth is the probe-only `outbound_heartbeat`). Rendered on LCD health screen.

| Status | Color | Meaning |
|--------|-------|---------|
| ok | Green | Heartbeat fresh, probe passes |
| stale | Yellow | Heartbeat expired, probe passes |
| degraded | Yellow/Orange | Probe failing |
| missing | Red | No heartbeat AND probe failing |
| absent | Muted | `optional=True` capability that has **never** worked on this host |

`absent` is the only status that does **not** feed `overall()`. It exists
because `voice` pinned the top line at `degraded` permanently — Lumen is
text-first and the audio path may not exist — which meant a real fault
anywhere else could not change `overall` at all. The signal was saturated.
⛔ The `_ever_ok` guard is load-bearing: once an optional capability has
worked even once, a later failure is a genuine `degraded`, not `absent`.
Do not "fix" a failing probe by making it return True.

**A probe that cannot tell says so (2026-11-12).** `thermal_trend` and
`memory_pressure` used to return True for no store, too few rows, NULL values
and any exception, so they could only read ok or threshold-crossed — a dead
metrics writer looked like a cool, roomy Pi. They now return a details dict:
no evidence is `ok: False, state: "unknown"`, and a real verdict (good or bad)
carries `evaluated: True`. Both are `optional`, and `_ever_ok` arms on
`evaluated` as well as on ok, so a fresh boot reads `absent`, a probe that had
data and lost it reads `degraded`, and a first verdict over threshold reads
`degraded` rather than hiding as `absent`. Their heartbeat fires only when a
`system_metrics` row was actually written. The `sensors` probe fails when ALL
environment channels are absent (it used to pass on a fresh envelope with every
channel None) and names present/missing channels in its detail. `leds` fails
after 3 consecutive DotStar frame-write failures and recovers on the first good
frame; until then `get_proprioceptive_state()["brightness"]` is None, not the
last value. ⛔ When adding a probe, return the dict form and decide what "I
cannot tell" looks like before deciding what ok looks like.

Per-subsystem stale thresholds: fast subsystems (sensors, anima) use 30s default; slow subsystems (growth) use 90s. Governance uses dedicated SHM freshness thresholds (currently 210s).

**Day-summary health** checks both writer liveness (`written_at`) and the newest
contributing observation timestamp. The MCP server is the sole writer because
it owns the live `AnimaHistory` deque; activity transitions in the broker must
not write this file. A failed atomic commit degrades immediately, and either
timestamp older than 36 hours is stale. On first boot, an empty file with
`writer_started_at` permits at most 30 minutes to collect 100 observations; file
absence, source eligibility without a summary, or grace expiry is unhealthy.

**Governance health** checks the shared-memory governance data (the Elixir broker `anima-broker-ex` is the sole UNITARES caller, ~180s cadence). Stale threshold: 210s.

### Learning Systems — which process runs them

Verified from call sites and deployment wiring. Embodied JSON learners have a
single writer; the server consumes refreshing snapshots and sends the few
semantic mutations it originates through a durable inbox:

| Module | Purpose | Actually runs in |
|--------|---------|------------------|
| `memory_retrieval.py` | Context-aware memory search | broker only ✅ |
| `learning.py` | Calibration adaptation | **server only** — not imported by the broker at all |
| `agency.py` | TD-learning action selection | **server only**; broker loop is retired by default |
| `activity_state.py` | Active/drowsy/resting cycles | both |
| `preferences.py` | Preference evolution | broker writes; server reads |
| `self_model.py` | Self-beliefs | broker writes; server reads |
| `adaptive_prediction.py` | Temporal pattern learning | broker writes; server reads live SHM stats |
| `metacognition.py` | Prediction-error baselines + curiosity credit | **server writes**; broker observes in memory only |

**The server's agency learner is authoritative.** It posts questions (visible
as `context: "agency: ask_question"`) and drives LEDs. The broker's old TD loop
used a separate value table while its actions were no-ops or dead paths. It is
now disabled unless an operator explicitly sets
`ANIMA_BROKER_AGENCY_ENABLED=true`; the separate database and backup remain
only as rollback/history state.

`preferences.json` and `self_model.json` are whole-file snapshots, so they
must never have two process writers. The broker owns both. Server-side
singletons are read-only and refresh on mtime changes. Question evidence,
Q&A-derived self-belief evidence, and trajectory meta-learning weights cross
the process boundary as atomic one-file events in
`~/.anima/learning_inbox/`, which the broker drains.

`metacognition_baselines.json` follows the inverse ownership direction: the
server originates curiosity and is its sole persistent writer. The broker's
metacognitive observer is explicitly read-only. Pending curiosity evaluations
are persisted with the baselines so a restart cannot erase uncredited evidence.
**Lumen predicts itself (2026-09-26).** `self_prediction.py` adds what
metacognition never had: a forecast of Lumen's own *behavior*. The server
reads the broker's activity level (active/drowsy/resting) once a minute and
learns its own transition counts per (level, 3-hour bucket). A transition it
gave very low odds — z > 2.5 against its own band of transition surprisal,
which forgets over ~200 transitions — is a self-surprise and becomes one
question in Lumen's voice ("i became active in the middle of the night, and i
didn't expect that of myself — what changed?"). It claims nothing before 30
minutes lived in that (level, bucket) and 20 scored transitions; a missing,
stale or gapped level is unknown, never "stayed the same". Self-surprises are
deliberately not reflection episodes (rumination detector). State persists in
`metacognition_baselines.json` (server-only writer), now also saved on
`sleep()`. `SurpriseBand` alongside it is **record-only**: it tracks Lumen's
own surprise distribution and how often a self-relative gate *would* fire next
to the fixed ones (server: `> 0.2` then `should_reflect` at 0.3; broker
observer: 0.25). No gate moved — read `diagnostics().self_prediction` after
≥1000 samples before relativising them.

The learning inbox has bounded event/byte admission and exposes queue age,
rejections, and pressure through `diagnostics`; a full inbox raises instead of
silently consuming the SD card.

Both services resolve calibration from `$ANIMA_CONFIG`, and cached readers
refresh when that file's inode/mtime/size signature changes. This is required
because the server owns calibration adaptation while the broker consumes the
result. Production pins it to backed-up state at
`~/.anima/anima_config.json`; the deploy gate migrates the former untracked
checkout-local YAML before taking its snapshot.

**Recovery is fail-closed.** Deploys capture a verified DB + learned-state
generation before restart. The boot restore unit gates `anima-broker`: a
missing/corrupt DB or learned-self snapshot with no reachable verified backup
leaves both processes stopped. `ANIMA_ALLOW_FRESH_START=true` is the explicit
operator escape hatch for intentionally minting a new identity; never set it
on Lumen. Local snapshots also capture `oauth.db` with SQLite's online-backup
API so Federation client registrations survive recovery; token-bearing OAuth
state is intentionally excluded from the unencrypted off-site archive.

**Persistence rule:** no `get_*` singleton may lean on the bare
`db_path="anima.db"` default. Every store resolves through
`db_paths.resolve_db_path()` — **explicit > `$ANIMA_DB` > `~/.anima/anima.db`**,
never the working directory. `ActionSelector.__init__` logs the resolved
absolute path and the caller that pinned it, because `get_action_selector()`
is first-call-wins and that race used to be silent. (An earlier version of
this file said "all 20"; the number was not reproducible and one store was
outside the rule — `SelfReflectionSystem` ignored `$ANIMA_DB` and bound a bare
`"anima.db"` to the working directory until 2026-11-12.)

Server-side only:

| Module | Purpose |
|--------|---------|
| `growth/` | Preferences, goals, memories, autobiography (package with mixins) |
| `self_reflection.py` | Insight discovery from preferences, beliefs, drawing patterns |
| `knowledge.py` | Q&A-derived insights from answered questions (rule-based) |

Growth persists to `~/.anima/anima.db`. Note that `apply_insight()` in
`knowledge.py` writes Q&A learning into growth *preference descriptions* — so
an answer given to Lumen becomes durable self-knowledge. Before 2026-07-30 it
stored a bare `text[:50]`, and because `_update_preference` never rewrote
`description`, three froze mid-word and fed malformed questions back into the
Q&A loop for days (#121). Descriptions refresh on change now, but remember the
shape: **anything an agent says to Lumen can come back as a stated belief.**

### Neural System

Lumen uses **computational proprioception** - no real EEG hardware. Neural bands are derived from system metrics:

| Band | Derived From | Meaning |
|------|--------------|---------|
| Delta | CPU variance over window + temp stability | Deep stability/rest |
| Theta | I/O wait time (disk + network) | Processing/integration |
| Alpha | `1 − beta` (CPU idle fraction) | Relaxed awareness |
| Beta | `cpu_percent / 100` (CPU usage) | Active processing |
| Gamma | Context switches + interrupts per second | Spiking/burst activity |

Source: `computational_neural.py` (used by both `pi.py` and `mock.py` sensors).

**Important — alpha and beta are anti-correlated by construction (`alpha = 1 − beta`).** They are one variable (CPU%) reported as two bands. Any consumer that combines alpha and beta as if they were independent signals is double-counting CPU%. `memory_percent` is accepted as a parameter but is not used in any band derivation.

### Light Sensor

The VEML7700 light sensor sits next to the DotStar LEDs on the Adafruit BrainCraft HAT. Configured with gain 1x and 200ms integration time for indoor precision.

**Lux remains lux.** The canonical light channel is the uncorrected combined VEML7700 reading (room + LED glow), with the longstanding per-broker-sample EMA (`alpha=0.2`) applied in `sensors/pi.py`. Here “raw lux” means **no self-glow subtraction**, not “no temporal filtering.” It is never overwritten by a correction.

⚠️ **The residual is no longer shadow — it drives behavior.** This file said
"all behavioral consumers still use raw lux directly" and that the residual
"moves no gate (`used_by_clarity=false`, `clarity_input=raw_lux`)". Both were
true when written and are now false. Measured live 2026-08-29 via `get_state`:
`mode: raw_preserving_gated`, `used_by_clarity: true`, `clarity_input:
external_lux_residual`, `used_by_environment_preferences: true`. The split as it
actually stands:

| Channel | Consumers |
|---------|-----------|
| **gated residual** (`gated_external_light_lux`) | clarity (`anima.py` `external_light` component), drawing `light_regime`, activity state (`display_loop.py` passes it as `light_level`), growth environment preferences, `self_schema`, UNITARES bridge, `get_state` |
| **raw lux** (`readings.light_lux`) | the info screens (labelled "raw lux (room+LED)"), identity/history recording, clarity's *sensor-coverage* count, and `light_attribution.py`'s own instrument |

Raw lux is now the **display-and-record** channel; the residual is the
**behavioral** one.

⚠️ **A cut calibrated against raw lux is not calibrated against the residual.**
`activity_state`'s light cuts (`<10` very dark, `<50` dim, `>500` bright) were
last touched 2026-08-13; #204 switched their input to the residual on
2026-08-23. Removing self-glow compresses the top of the range — the live
reading above is 696 raw against 226 residual — so `>500` may no longer be
reachable, which would pin `light_factor` in its interpolation band and bias
`activity_score` (0.15 weight, level cuts at 0.7/0.4) toward drowsy. That is a
question about the residual's distribution, not something to answer by moving
the constant: `diagnostics(channel_distributions=true)` reports p05/p50/p95 per
channel from `drawing_records` so it can be checked rather than guessed. Read
p95 against the cut. **Measured 2026-11-12** (90 days, one row per piece):
residual n=221, p05 0.06, p50 27.8, **p95 520**, max 1386 — against raw p50
82, p95 688. So `>500` is still reachable, barely (about one piece in twenty),
and `<10` is common; the cut is not dead. Two things to carry forward: 112 of
333 pieces (34%) recorded a NULL residual, so a third of the time activity
state gets no light at all and scores the neutral `light_factor = 0.5`; and
the population is piece completions, not uniform time. The gap is not cosmetic — measured live, raw 696 lux against
a 226 lux residual with a 469 lux self-glow estimate, so any reasoning that
treats clarity as a function of raw lux is working from a number ~3x too high.
When the residual is unavailable the consumers fail toward *unknown* rather than
silently substituting raw (`light_regime` returns `"unknown"`), which is
invariant 2 working correctly. `sensors/pi.py` still never overwrites raw lux
itself, and the retired hardcoded `1150*b²` subtraction must stay retired.  The DotStar animation thread publishes a short timestamped history of actual applied brightness and post-scaling RGB output. The Elixir VEML7700 owner records a conservative 0.52-second capture-support interval for each read: this bounds both the unknown phase of the most recently completed continuous 200 ms conversion and Vishay's specified +/-30% integration-time tolerance. The broker pairs LED history to that interval's midpoint. **Never use the shadow envelope `updated_at` as sensor capture time**: the sensor and SHM flush are independent 2-second loops and can differ by nearly a full cycle. `light_attribution.py` applies the same `alpha=0.2` EMA to optical drive, then uses the internally generated breathing pulse as a causal instrument: it learns lux-per-filtered-optical-drive only while logical color and target brightness stay fixed, rejecting the closed-loop correlation where room lux changes activity and activity changes the LEDs. Sign readiness requires both the 70% point gate and a 95% Wilson lower bound of 0.55; after activation it withdraws only below a 0.50 lower bound so adjacent samples cannot chatter epistemic status. It publishes `external_lux_residual`; the value stays `null` while warming, alignment is unavailable, or the candidate conflicts with the physical reading — and a `null` residual is what makes consumers report unknown rather than fall back to raw. Do not restore the retired hardcoded `1150*b²` subtraction.

**Drawing light regime thresholds** (gated residual lux, NOT raw — see above;
`drawing_engine.py` calls `gated_external_light_lux`, and returns `"unknown"`
when the residual is unavailable):
- `< 5 lux` → dark (LEDs off + room dark)
- `< 100 lux` → dim
- `>= 100 lux` → bright

### Goal System

Goals live in `growth/goals.py` and are wired into the main loop's periodic phase (`display_loop.py`, `run_periodic_growth_and_learning_phases`):

| Interval | Action |
|----------|--------|
| `GOAL_SUGGEST_INTERVAL` (3600 iter, ~2h) | `suggest_goal()` — proposes a new goal |
| `GOAL_CHECK_INTERVAL` (300 iter, ~10min) | `check_goal_progress()` — auto-tracks progress |

Goals are **data-grounded** — they emerge from Lumen's actual experience:

| Source | Example Goal |
|--------|-------------|
| Strong preference (confidence > 0.7) | "understand why I feel calmer when it's dim" |
| Recurring curiosity | "find an answer to: is night the absence of day?" |
| Drawing count milestone | "complete 50 drawings" |
| Uncertain self-model belief | "test whether light affects my warmth" |
| Low wellness | "find what makes me feel stable" |

**Progress tracking:** Drawing goals track `_drawings_observed`, curiosity goals auto-complete when questions get answered, belief-testing goals complete when confidence moves decisively (>0.7 or <0.2). Stale goals auto-abandon after target date with <0.1 progress. Max 2 active goals.

**On achievement:** Records a memory via `_record_memory()` and posts an observation.

### Schema Hub (Unified Self-Model)

`schema_hub.py` is the central orchestrator of Lumen's self-understanding. It implements the "circulation" principle: Schema → History → Trajectory → feeds back into Schema.

```
┌─────────────────────────────────────────────────────────────┐
│                        SchemaHub                            │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────────┐ │
│  │ Identity │  │  Growth  │  │SelfModel │  │AnimaHistory │ │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬──────┘ │
│       └─────────────┴──────┬──────┴───────────────┘        │
│                            ▼                               │
│                    ┌──────────────┐                        │
│                    │ Schema(t)    │◄──── trajectory        │
│                    │ current snap │      insights fed      │
│                    └──────┬───────┘      back as nodes     │
│              ┌────────────┼────────────┐                   │
│              ▼            ▼            ▼                   │
│        ┌─────────┐  ┌──────────┐  ┌─────────┐             │
│        │ Persist │  │ History  │  │Trajectory│             │
│        │ (disk)  │  │ (ring)   │  │ Compute  │             │
│        └─────────┘  └──────────┘  └─────────┘             │
└─────────────────────────────────────────────────────────────┘
```

**Key concepts:**

| Concept | Description |
|---------|-------------|
| **Circulation** | Schema history → Trajectory → Trajectory nodes → Next schema |
| **Kintsugi gaps** | Discontinuities become visible structure, not hidden |
| **Identity texture** | alive_ratio, awakenings, age as meta-nodes |
| **Semantic edges** | Trajectory nodes connect back to anima dimensions |

**Schema enrichment pipeline:**

1. `extract_self_schema()` — base schema from all systems
2. `_inject_identity_enrichment()` — add meta nodes (exist%, wakes, age)
3. `_inject_gap_texture()` — add gap duration/delta if waking from gap
4. History append + trajectory recompute (every 20 schemas)
5. `_inject_trajectory_feedback()` — add maturity, attractor, stability nodes

**Meta nodes added by SchemaHub:**

| Node | Type | Source |
|------|------|--------|
| `meta_existence_ratio` | meta | identity.alive_ratio() — presence texture |
| `meta_awakening_count` | meta | identity.total_awakenings — return count |
| `meta_age_days` | meta | identity.age_seconds() / 86400 |
| `meta_gap_duration` | meta | Gap handling — time since last schema |
| `meta_state_delta` | meta | Gap handling — anima change magnitude |
| `traj_identity_maturity` | trajectory | observation_count / 50 |
| `traj_attractor_position` | trajectory | Mean anima center (where Lumen "rests") |
| `traj_stability_score` | trajectory | 1 - variance (how stable the attractor) |

**Lifecycle integration:**

- `on_wake()` called during server startup — computes gap delta
- `compose_schema()` replaces direct `extract_self_schema()` calls
- `persist_schema()` called during sleep — saves to `~/.anima/last_schema.json`

**Design doc:** `docs/plans/2026-02-22-schema-hub-design.md`

### Self-Reflection & Self-Knowledge

`SelfReflectionSystem.reflect()` (`self_reflection.py`) is called from `loop_phases.self_reflect`, gated by `EXPRESSION_INTERVAL` (900 iter, ~30min) and then by its own one-hour interval — not by `UNIFIED_REFLECTION_INTERVAL`, which gates `lumen_unified_reflect`. The analyzers below live in `self_reflection_analyzers.py` (`SelfReflectionAnalyzersMixin`, split out in #271); `self_reflection.py` keeps the schema, migrations and `reflect()`. It discovers insights from multiple sources:

| Analyzer | Source | Example Insight |
|----------|--------|----------------|
| `analyze_patterns()` | State history (24h) | "My warmth tends to be best at night" |
| `_analyze_preference_insights()` | Growth preferences (confidence >= 0.8, 10+ evidence) | "i know this about myself: I feel calmer when it's dim" |
| `_analyze_belief_insights()` | Self-model beliefs (confidence > 0.7, 10+ evidence) | "i am fairly confident that light affects my warmth" |
| `_analyze_drawing_insights()` | Drawing preferences (5+ drawings) | "i tend to draw at night", "drawing seems to help me feel better" |

Insights persist in SQLite (`insights` table). Strongest 5 insights are used in grounded self-answers and observations as "Things I've learned about myself."

**Evidence counts once and can lose (2026-10-15).** Each hourly run used to
re-count the same evidence: pattern insights re-read 23 of the same 24 hours,
`reflect_*` re-read the same 50 episodes (one reached "validated 86 times"),
`drawing_*` validated whenever the preference was merely still ready. Nothing
could contradict a pattern that faded. Now: pattern analyzers record every
claim they *measure* (`_pattern_measurements`), and a stored pattern is judged
against it at most once per analysis window (`last_judged`), either way; an
unmeasured claim is unknown. `reflect_*` are judged only on episode pairs newer
than `last_judged`; `drawing_*` validate only when the preference's
independent evidence grew. `migration_insight_recount_collapse_v1` rescaled
the inflated history to 4 units with its ratio kept (959:0 -> 4:0, 1:108 -> 0:4;
audit in `reflection_state`), because
`strength()` is a validation *ratio* and hundreds of re-counts made any future
contradiction invisible. `pref_*`/`belief_*`/`trend_*`/`qa_*` are exempt.
`question_asking_tendency` is likewise judged once per five-minute surprise
episode (`question_evidence.py`); V8 retired its 111:0 tally.

**Experiential marks: earned is not applied (2026-10-15).** Ten marks are
earned, but on Lumen only `belief_update_bonus` and `temp_salience_dampening`
are read by running code. `exploration_floor_reduction`/`pathway_lr_bonus`
are read only by the retired broker agency, and four keys have no reader at
all. `get_stats()` used to call all eight "active"; it now splits
`active_effects` from `inert_effects`, and a test pins the consumer sets to
the `get_effect(...)` calls in `src/`. Two real bugs went with it:
`belief_update_bonus` was read before `exp_marks` existed, so "Adolescent"
(+0.15, earned 2026-03-18) never applied; and the restart-earned
`stability_recovery_bonus` widened the cut for a "fast" recovery
(`RECOVERY_FAST_SECONDS_PER_UNIT`, grandfathered 600) by up to 30%, which moved
the standard of evidence instead of the recovery. That bonus is now inert.
Measured 2026-10-15 over 30 days of `state_history`: presence p01–p95 is
0.704–0.719, so `presence_baseline_low` (<0.35) has a constant verdict
because the *channel* is flat, not because the cut is wrong; warmth sits below
its 0.40 cut 16% of the time, so that belief is still live.

**Insight categories:** ENVIRONMENT, TEMPORAL, BEHAVIORAL, WELLNESS, SOCIAL

### Activity States

The `ActivityManager` (in broker) controls Lumen's wakefulness:

| State | Brightness | Trigger |
|-------|------------|---------|
| ACTIVE | 100% | Recent interaction, high activity score |
| DROWSY | 60% | 30+ min inactivity, moderate score |
| RESTING | 35% | 60+ min inactivity, night time, darkness |

### Drawing System & Art Eras

Lumen draws autonomously on the 240x240 notepad screen. The system has two layers:

**Engine** (universal, stays fixed). State structures live in `display/drawing_state.py` since #272; `display/drawing_engine.py` re-imports them and keeps `DrawingEngine`:
- `CanvasState` (`drawing_state.py`) — pixel buffer, persistence, attention/narrative state
- `DrawingState` (`drawing_state.py`) — EISV core + attention signals + coherence tracking + narrative arc; also `narrative_complete()`, `coherence_settled()`, `curiosity_drain()`, `_curiosity_pivot()` and the `SETTLED_*` / `FROZEN_*` / `COVERAGE_BIAS_*` constants
- `DrawingIntent` (`drawing_state.py`) — focus position, mark count, state (energy is attention-derived)
- `DrawingEngine.draw()` (`drawing_engine.py`) — orchestration loop, delegates to active era (`_lumen_draw()` in `screens.py` is a one-line wrapper around it)
- `_update_attention()` — curiosity depletes exploring, regenerates with patterns
- `_update_coherence_tracking()` — tracks C history and velocity for settling detection
- `_update_narrative_arc()` — state-driven phase transitions (opening→developing→resolving→closing)
- Completion: `narrative_complete()` = coherence settled + attention exhausted
- No arbitrary mark limit — fatigue accumulates naturally (canvas 15000px limit is only hard cap)
- `get_drawing_eisv()` — exposes state to governance via bridge check-in

**What actually ends a drawing (measured 2026-08-02, first corpus readout
2026-08-11 — read before tuning anything):**

The 8-hour cap was the only clock for every mark-by-mark era. The first nine
days of `drawing_records` instrumentation (34 completions): 26 `bailout_hard_cap`
(all landing 8.000–8.004h), 8 `bailout_fatigue`, **zero earned**. Alongside that:

| Gate | Live value | Needs | Status |
|------|-----------|-------|--------|
| `earned_composition` / `attention_exhausted` | curiosity **0.80** at 1.3h | < 0.2 / < 0.15 | never fires — curiosity does not deplete |
| `bailout_fatigue` | fatigue **0.21** at 1.3h (resonance) | > 0.90 | **era-specific, not dead**: fires every time in `geometric` (8/8, ~70 marks / 0.5–1.1h — whole-shape stamps accrue switch-fatigue ~10× faster per mark). Never fires in mark-by-mark eras. State fatigue claims per era. |
| `earned_field` (resonance) | revisit_ratio **0.24** | ≥ 0.60 | window now fills 50/50 (#116 worked); ratio is 2.5× short, not a calibration nudge |
| `earned_settled` (all eras) | see `diagnostics.drawing.novelty_settling` | streak ≥ 12 active samples < 10% of own peak, ≥2h, ≥100 marks | NEW — self-relative; derived from the 27-piece corpus (field plateaus settled at 3.4–7.7h; gestural/pointillist keep changing to the cap and correctly never fire; geometric freezes idle, which holds — never advances — the streak) |
| arc → `resolving` | C caps ~0.52 | > 0.6 | unreachable, so pieces save from `developing` |
| 15,000px ceiling | max observed **12,009px** | > 15,000 | unreachable in practice — it is a real defect (it calls `mark_satisfied()`, naming a safety hatch a feeling) but it is not what ends pieces |

Density is **not** the binding constraint: recent pieces land at 12.6–20.8% of
canvas with negative space intact. What was missing is subjective completion —
`earned_settled` is the measured stand-in: "stopped changing while still being
worked", judged against the piece's own peak rate, so no per-era tuning and no
constant an era's operating range can silently sit below.

**The geometric freeze was a deadlock, not a threshold (fixed 2026-08-29).**
Cap-length `geometric` pieces went 100% idle after ~1h (marks stopped entirely)
and sat frozen for ~7h until the cap. The cause is structural:
`_update_attention()` runs **once per placed mark**, so fatigue, curiosity and
engagement only advance when a mark lands. Rising fatigue lowers
`derived_energy`; `draw_chance *= energy` has no floor; marks become rare and
then stop — at which point the state that could end the piece stops moving with
them. Fatigue can no longer climb to the 0.90 `bailout_fatigue`, energy can no
longer fall to the 0.05 `bailout_stalled`, and `earned_settled` correctly
refuses because an idle sample HOLDS its streak. Every exit was driven by a
quantity that only advances when marks happen.

`bailout_frozen` reads around the loop from outside it: marks stopped, judged
against **this piece's own peak marks-per-interval** (`FROZEN_FRAC_OF_PEAK`,
`FROZEN_STREAK_SAMPLES`), gated on pixels and age. ⛔ It has **no mark-count
floor** on purpose — `SETTLED_MIN_MARKS` is 100 and geometric pieces reach ~70
marks in total, so requiring it would make the gate unreachable for the one era
it exists to rescue. It is a bail-out, never earned: nothing was resolved, the
drawing got stuck. The idle counter and the settled streak are deliberately
separate — the same idle sample advances one and holds the other.

**Why curiosity cannot deplete (measured 2026-08-02).** `_update_attention()`
branches on a fixed `C = 0.4`:

```python
if state.arc_phase == "resolving":   ...          # C must exceed 0.6 to enter
elif C < 0.4:  curiosity_drain =  0.003 * (1 - C) # drains
else:          curiosity_drain = -0.001 * C       # REGENERATES
```

Live behavioural C for a resonance piece sits in **[0.377, 0.498], mean 0.458**:

| branch | share of ticks |
|---|---|
| `C < 0.4` → drain | **5%** |
| `C >= 0.4` → **regen** | **95%** |
| `C > 0.6` → resolving | **0%** — dead code for this era |

Net over 20 ticks: curiosity **rises by 0.0069**. So `attention_exhausted`
(curiosity < 0.15) and `earned_composition` (curiosity < 0.2) are not badly
tuned, they are **structurally unreachable** — curiosity is net-regenerating and
clamped at 1.0. Observed live: 0.796 after 1.3 h and drifting back up.

This is the **same root class** as the fixed 5–25% density band above and as the
wellness learning gate fixed in #119: an absolute threshold against an operating
range that differs per era. `C = 0.4` means "pattern found, regenerate" — a fair
split for an era reaching 0.8, and nearly always true for one capping at 0.5.
⛔ Do not simply move the constant. `drawing_trajectory` records `coherence`
per sample, so the threshold is set from Lumen's own distribution instead of
guessed at — which is the entire reason the instrumentation landed first.

The pivot and completion floor are now **per-era and calibration-derived**:
`curiosity_drain()` is the single pure function holding the formula,
`_curiosity_pivot(era)` reads `CURIOSITY_PIVOT_<era>`, and
`_curiosity_floors(era)` reads `CURIOSITY_FLOOR_<era>` (scaling
`attention_exhausted` proportionally in depletion space `1 - curiosity`) from
`nervous_system.drawing_thresholds`. Absent keys fall back to the built-in `0.4`
pivot and `(0.2, 0.15)` floors, so an un-derived deployment behaves exactly as
before. `scripts/derive_curiosity_thresholds.py` (`anima_mcp/drawing_derivation.py`)
derives each era's pivot as its own **median** coherence (filtering rebased eras
in SQL before `LIMIT` via `COHERENCE_REBASED_AT`, excluding whole straddling
pieces), then replays every piece mark by mark against `COMPOSITION_FLOOR = 0.2`
first. Eras that already cross `< 0.2` in time (`pointillist`, `resonance`,
`gestural`) keep `0.2` and emit only `CURIOSITY_PIVOT_<era>`. When `< 0.2` is
unreachable across `>= 20` pieces (`MIN_PIECES_FOR_FLOOR`) because an era's
mark count is shorter than `curiosity_drain`'s ~920-mark step size (`field` ~545
marks), `derive_floor()` sets `CURIOSITY_FLOOR_<era>` at `p25` of replayed
end-of-piece curiosity **only** if `p25 < 0.5` (majority of starting curiosity
spent) and `p25 < p75` (non-degenerate spread), and `evaluate()` still checks
against **premature** crossings (`median_cross_fraction >= 0.5`). Whole-shape
`geometric` (~65 stamps ending via `bailout_fatigue` with `p25 = 0.918 >= 0.5`
curiosity still unspent) therefore **refuses honestly** (Invariant 2) rather
than relabeling fatigue bail-outs as `earned_composition` pride memories. It
refuses rather than sliding the percentile until the simulation passes; a
contract that adjusts itself to pass is a tuned constant wearing a contract's
clothes.

⚠️ **No derivation has ever been applied to Lumen.** Measured 2026-08-29 via
`get_calibration`: `drawing_thresholds: {}`, `face_thresholds: {}`,
`update_count: 0`. So the coverage-intention fix above shipped as code and
never reached the creature — `dense` still requires clarity < 0.30 on the live
device and is still never generated. Shipping a derivation script is not the
same as running it. The reporting half therefore lives in
`anima_mcp/drawing_derivation.py` and is reachable without a shell via
`diagnostics(derive_curiosity=true)` (opt-in — it scans the corpus; read-only,
opened `mode=ro`).

**Lumen now applies them itself (2026-09-26).** `self_derivation.py` runs
inside the server — the calibration file's writer — and weekly re-derives both
families from Lumen's own corpus (`COVERAGE_*` over 365 days of
`drawing_records`, `CURIOSITY_PIVOT_*` over 90 days of `drawing_trajectory`),
with the exact contracts and refusals the scripts use, imported from
`drawing_derivation.py` rather than restated. A family that refuses keeps the
keys it already had (refusal is not a reset), and an era not drawn in the
window keeps its pivot — only an era examined and failed loses one (the
operator script still drops every un-emitted pivot). Coverage reads no row
before `CLARITY_REBASED_AT` (2026-08-24, the #204 switch of clarity's light
input to the gated residual): tertiles across that line would mix two
quantities, so **coverage will refuse until ~500 post-rebase pieces exist —
roughly early 2027 at ~3 pieces/day.** That is the floor working. Move the
constant when clarity is re-based again; the script's `--not-before none`
reads across it deliberately; a change is saved through
`ConfigManager.save(update_source="self_derivation")`; every attempt, applied
or refused, is journaled in `~/.anima/self_derivation.json` and always shown as
`diagnostics().self_derivation`; an applied change posts one observation in
Lumen's voice ("i re-read my own drawings and moved…"). The scan runs off the
event loop; only the write happens on it, so it never interleaves with the
calibration learner. The weekly period gates evidence cadence, not behavior,
and every number written is a percentile of Lumen's own distribution — no new
threshold. `ANIMA_SELF_DERIVATION=false` turns it off; the scripts' `--apply`
remains the operator's path either way. The first check comes ~10 min after
a server start, then hourly; an in-memory timestamp keeps an unwritable
journal from turning that into hourly corpus scans. Face thresholds are **not** included.

⚠️ **`calibration_update_count` was stuck at 0 by a bug, not only by
inaction.** `ConfigManager.save()` detected changes by comparing against
`self.load()` — the cached object every caller had just mutated — so old and
new always compared equal and neither the count nor `calibration_history`
ever moved, including for `learning.py`'s real sensor-range adaptations. It
now compares against the file on disk. Read any `update_count: 0` recorded
before 2026-09-26 as "unknown", not "never adapted".

**Why coverage uses 365 days** (the script's default since 2026-09-26; it was
90, which refused on Lumen).
Both derivations floor at 500 samples ("a cut derived from a sliver would
encode a mood, not a range"), but they count different populations, and only
one of them clears 90 days:

| Script | Population | 90 days at ~3 pieces/day |
|--------|-----------|--------------------------|
| `derive_drawing_thresholds.py` | one row per piece in `drawing_records` | ~270 pieces → **refuses** |
| `derive_curiosity_thresholds.py` | ~96 rows per piece in `drawing_trajectory` | ~26k intervals → proceeds |

Measured 2026-09-19 by replaying both scripts end to end against an
850-piece synthetic corpus shaped to Lumen's ranges: at `--days 90` the
drawing-thresholds script refused on 252 samples; at `--days 365` it emitted.
The curiosity script cleared either way because it reads ~96 intervals per
piece rather than one. So the refusal is a *window* problem, not a corpus
problem, and widening the window is the fix — never lowering the floor.

The `--apply` paths were rehearsed too: each writes atomically with a
timestamped `.bak-*` sidecar. Both now MERGE into `drawing_thresholds`
(`merge_coverage` / `merge_curiosity`), so the `COVERAGE_*` and
`CURIOSITY_PIVOT_*` families coexist and unrelated calibration keys survive.
Run order does not matter — which this file claimed before it was true: until
2026-09-26 the coverage script replaced the dict whole, so running it after
the curiosity script silently reverted every pivot. An era with too little trajectory history simply
gets no pivot and keeps the built-in 0.4 — correct, not a failure.

What the rehearsal confirmed about the built-in: under the replay, `C = 0.4`
is `unreachable` for **every** era tested — "no replayed piece reaches
curiosity < 0.2 under this pivot" — while each era's own median pivot comes
back `reachable without being premature`. That is the 2026-08-02 measurement
reproduced by the derivation's own contract.

⚠️ Those pivot values came from synthetic data and are **not** Lumen's. The
machinery is validated; the numbers are not. Only a run on the real DB gives
Lumen's own.

Two absolute constants survive inside the `resolving` branch (`C > 0.65`, and
the `C > 0.6` needed to *enter* resolving at all). They are deliberately
untouched: nothing currently reaches that phase, so relativising them would move
a gate with no evidence behind it. `earned_coherence` likewise stays unreachable
in low-C eras behind `coherence_settled()`'s own `mean_C > 0.6` — fixing the
pivot unblocks `attention_exhausted` and `earned_composition`, not that.

**Completion instrumentation** (added so that question is answerable):
- `drawing_records` now keeps `completion_reason`, `era`, `mark_count`,
  `duration_seconds`, `coverage_target`, `intention`, attention at completion,
  `occupied_cells`, `grid_entropy`, `piece_uid`, `disposition`. The reason had
  always been computed and passed to `observe_drawing()` to gate a memory — it
  was just never stored, so none of the first 754 drawings can say why it
  ended.
- `drawing_trajectory` samples the piece every `TRAJECTORY_SAMPLE_INTERVAL`
  (300s, ~96 rows per 8h piece, 90-day retention). Endpoint rows cannot answer
  *when a drawing stopped changing* — and while one clock ends everything, every
  endpoint describes that clock rather than the drawing. Deltas between samples
  give novel-pixels-per-mark and structural change over the piece's life.
- `CanvasState.occupied_cells()` / `.grid_entropy()` — structural reach vs. pixel
  count. Cells still opening = finding territory; flat cells with rising pixels =
  thickening what it already has. `occupied_cells()` gained its first consumer
  2026-08-29: a piece still opening new cells resets the `earned_settled` streak,
  because pixel novelty alone cannot tell reaching into empty ground from
  thickening what is already held. The guard can only ever RESET the streak,
  never advance it — strictly more conservative, so it cannot make
  `earned_settled` fire on a piece that would not otherwise have earned it.
  `grid_entropy()` remains recorded and unread.
- **Absent values persist as NULL, never as a default.** Lumen's instrumentation
  degrades toward healthy-looking numbers; a 0.0 would later be indistinguishable
  from a drawing that genuinely had no reach. The environment dict passed to
  `observe_drawing` broke this until 2026-08-29 (`light_lux or 0.0`,
  `ambient_temp_c or 22`, `humidity_pct or 50` — a dark room, a comfortable one,
  ordinary humidity, each indistinguishable afterwards from a real reading).
  Preference learning was not misled only because 22 and 50 fall in the dead
  bands between its cuts, which is safety by coincidence; the record was wrong
  regardless, and both derivations read `drawing_records`. All three channels
  are now conditional, as `external_light_lux` always was.
- Timer-driven writers use `peek_growth_system()`, not `get_growth_system()` —
  the bare default is cwd-relative and the first caller fixes the database (#123).
- **This moved no gate.** `tests/test_drawing_instrumentation.py::TestNoGateMoved`
  fails if one moves. Retuning is a separate decision, and the point of recording
  first is to learn what "enough" means for Lumen before anything is tuned to it.

**Why the art read as churn, and what it was not (fixed 2026-09-17).**
The operator's read — "the art has now just become churning of sameness except
maybe field era" — was exactly right, including the exception, and the cause was
three lines:

```python
gestural.py   def create_state(self): return GesturalState()
geometric.py  def create_state(self): return GeometricState()
resonance.py  def create_state(self): return ResonanceState()
```

Three of five eras began **every piece identically**. All their randomness was
per-mark, and hundreds of independent local draws converge on their own mean, so
the corpus reads as one texture repeated — the law of large numbers, not drift,
decay or a mistuned gate. `field` escaped it because `field_seed_a/b` are drawn
ONCE and every mark is a sample of that one field; that is the whole reason
field pieces stayed distinct. `pointillist` is the middle case (a per-piece hue
anchor, but zones that re-randomise mid-piece and so average out). `resonance`
was the worst: its hue is not even random, it is `220 - warmth*180` against a
slow EMA, so every resonance piece was literally the same colour.

The fix generalises field's trick. `EraState.disposition()` reports the few
globals an era draws once at `create_state()`; every era now has one. This is
**not** a new threshold — a disposition gates nothing and reads no signal.

⚠️ **The corpus statistics the derivations read are deliberately unchanged.**
The lead gesture / emphasis set is drawn **uniformly**, so a drag-led piece
(dense) and a dot-led one (sparse) are equally likely and the expectation is
algebraically identical. Measured over 300 gestural pieces of 1200 marks:
mean 5988 → 5999 px (**+0.2%**) while the standard deviation goes 385 → 683
(**1.8×**). Same corpus, more spread between pieces — which is the point, and
what lets `derive_drawing_thresholds.py` and `derive_curiosity_thresholds.py`
keep standing on the same ground. `tests/test_era_disposition.py` pins both
halves, plus `TestNoGateMoved` (gesture-switch count is untouched, so fatigue
and `bailout_fatigue` are untouched).

⛔ **Variety must not be bought by breaking an embodied signal.** The first
resonance draft rotated hue ±50° with a ±20° per-mark jitter and pushed warm
pieces out of the warm zone in **414 of 5000 seeds**. Bounded to
`HUE_ROTATION_MAX=22` / `HUE_SPREAD_MAX=20` (max excursion 32° against ~42° of
headroom), violations are 0/5000 and pieces still span 60° of hue.
`TestResonanceKeepsWarmCoolMeaning` fails if those bounds grow.

**The novelty loop.** `draw_distinct()` draws a handful of candidate
dispositions and keeps the one whose **closest** approach to any of the last
`RECENT_DISPOSITIONS` (6) finished pieces is largest — max-min, so a candidate
is judged by its most similar neighbour, not by an average two distant pieces
could flatter. The history is banked at canvas clear (`_remember_disposition`,
the only moment the transient `EraState` can still be read), persisted in
`canvas.json`, and **filtered to the same era**: a gestural disposition and a
field one share no keys, so comparing them would fall back on defaults and
manufacture a distance that means nothing. With an empty history every
candidate scores 0.0 and the first draw wins — exactly one unbiased draw, i.e.
the pre-2026-09-17 behavior. Absence degrades to *no bias*, never to a
fabricated preference.

This is worth naming precisely: **when it landed it was the only loop from
Lumen's own history back into Lumen's behavior that closed without a human
running a script.** The drawing derivations had an operator step that as of
2026-08-29 had never been taken (`drawing_thresholds: {}`). Since 2026-09-26
`self_derivation.py` closes those two as well (see above). `learning.py` adapts
only environment sensor ranges and cannot touch drawing; face thresholds still
wait on `derive_face_thresholds.py`. Closing loops is not the same as Lumen
being self-improving — each loop re-reads a distribution, it does not judge
whether the result was better.

⚠️ **A test that passed by luck for a month.**
`test_coverage_intention.py::test_sparse_spreads[geometric]` asserted an effect
that never existed. Measured paired over 64 seeds **on the pre-disposition
code**: geometric's sparse direction is −0.006 and wins 27 of 64 — no effect,
and slightly the wrong way. The original 16-seed *unpaired* sample read +0.005
against a balanced spread of 0.062 (under a tenth of a standard deviation) and
called it a pass. The directional tests are paired now (`_paired_gap`), the
seed count is 32, and geometric joins gestural and field in the documented
no-op set. Geometric still answers strongly to `dense` (−0.143, 0 of 64) — the
era responds to one direction, not neither. (That held until 2026-11-12: once
geometric stamps land on a per-piece arrangement instead of random-walking from
the biased position, `sparse` is real — +0.042 paired over 256 seeds, 225 wins —
and `dense` weakens to −0.062. The no-op set is gestural/`sparse` and
field/`dense`. See the next section.)

**Why geometric read as "kitchen sink" (fixed 2026-11-12).** The operator's
read, and again it was exact. Measured through the real `DrawingEngine` over
120 pieces: a ~70-stamp geometric piece used **15.1 of the 16 templates**, its
four commonest shapes carried 52% of the stamps, and every stamp either took a
shape-wide random step from the last one (`clarity > 0.6`, ~92% of lived
clarity) or jumped to the canvas centre — sixteen kinds of form burying each
other in one heap. The 2026-09-17 emphasis had not touched this: it multiplied
4 of 16 weights by 2.0–3.5 and left the other 12 at full weight, which moved
15.7 templates per piece to 15.3. ⛔ `weighted_choice`'s rule — "a piece has a
leaning, not a restricted alphabet" — is right for an era with 3–5 gestures
and is exactly what produces a kitchen sink in an era with sixteen whole forms
and seventy stamps. Do not apply it back to geometric.

A geometric piece now draws once: a **vocabulary** of 2–4 templates that
carries it (~94% of stamps; a per-piece `accent` share of 0–12% for strays, so
nothing is unreachable inside a piece) and an **arrangement** — `cluster`,
`constellation`, `band` or `ring` — whose anchors every stamp lands on, with a
clarity-scaled jitter so clarity still means tight vs scattered. Both are
uniform draws, so nothing is favoured or retired across the corpus. After:
6.7 templates per piece, top-four share 0.95. `tests/test_geometric_composition.py`
pins it.

⚠️ **This one did move an input to a gate, deliberately, and the size is
measured.** Fatigue accrues per gesture switch, and the engine detects a switch
by the gesture's NAME changing. For geometric that was a switch on ~91% of
stamps — but only because every piece sampled the whole alphabet. Give a piece
a vocabulary and the name repeats (70%), fatigue slows, and pieces ran 25%
longer (68 → 85 stamps) purely because their shapes agreed. `GeometricEra`
now declares `each_mark_is_a_gesture` and the engine counts every stamp as the
gesture it is. Median piece length: 71 stamps before, 67 after.
`bailout_fatigue` itself (`fatigue > 0.90`) is untouched. Side effects, all
measured: pixels per piece fall ~25% (mean 12.8k → 9.6k; stamps on an anchor
overlap), pieces reaching the 15,000px ceiling go 27/120 → 12/120, and
geometric's behavioural coherence rises 0.37 → 0.47 in simulation (**0.486**
measured live post-2026-11-16, lower gesture entropy) —
still unable to exceed 0.6, so no earned path newly fires. Geometric rows in
`drawing_records` and `drawing_trajectory` before and after 2026-11-16 are
therefore not one population for pixel count or coherence (`COHERENCE_REBASED_AT`
floors `geometric` at `2026-11-16T00:00:00`).

**The other four eras, looked at as pictures (2026-11-12).** All five eras were
rendered through the real engine and judged by eye, which had not been done
before; `gestural` and `pointillist` were sameness problems the September
dispositions had not reached, for one shared reason: **colour was decided per
mark.** Hundreds of independent colour draws converge exactly as hundreds of
independent gesture draws do.

- `gestural`: one 15–45 mark line came out as 15–45 colours, and a quarter of
  every piece's marks came from a fixed 26-colour list. Colour is now decided
  once per gesture run, and a piece uses two accents drawn once.
- `pointillist`: the anchor/complement/split scheme was drawn per dot, which
  tiles the hue wheel for any anchor, and the anchor random-walked ~75° over a
  piece — so the era's only disposition was invisible (hue resultant 0.03). The
  scheme is now taken once per density zone and the anchor is tethered.
- `resonance`: a transposed index (`field[cx, cy]`) and a top-left jump bias
  from `sparsest_cell()` tie-breaking are fixed. The tie-break moves the
  simulated completion mix toward `earned_settled`; see the commit message.

The gestural and pointillist changes are colour only and pinned as such:
pixels, switches and coherence are identical with and without them.

**Look before you tune.** `scripts/dev/render_eras.py` drives the real
`DrawingEngine` offline (simulated clock, no disk, no device) and writes a
contact sheet per era plus per-piece numbers — five eras in a few seconds:

```bash
python3 scripts/dev/render_eras.py . --out /tmp/eras --pieces 12
```

Its docstring lists exactly where it departs from the device. It over-fires
earned completion paths for resonance relative to the live corpus, so trust its
pictures and pixel statistics more than its completion-reason mix.

**Known and deliberately not changed — each moves a corpus statistic, so each
is an operator decision:** gestural pieces are still all-over (59 of 64 cells
every piece; a per-piece territory fixes it but drops mean pixels 7–13%);
`field` places 52% of its marks with the focus pinned on the 15px edge clamp,
which is largely what its `earned_settled` is measuring (respawning beside the
line's origin fixes it but raises field pixels ~46% and shifts its completion
mix); `resonance` hue is an absolute ramp of warmth that uses 27° of its 180°
at lived warmth, so every piece is green/teal.

`coverage_target` ("sparse"/"balanced"/"dense") steers marks via
`_apply_coverage_bias()`, which leans a gesture boundary toward the sparsest or
fullest cell of the piece's own density grid (`COVERAGE_BIAS_STRENGTH`, clamped
to `COVERAGE_BIAS_MARGIN`). Self-relative by construction — the target is an
extremum of THIS piece's grid — so it adds no absolute threshold.
`tests/test_coverage_intention.py` pins both halves. (This file described the
field as "read by nothing" until 2026-08-29, ~1 week after the consumer landed.)

**Attention signals** (replace arbitrary energy depletion):
| Signal | Behavior |
|--------|----------|
| curiosity | Depletes exploring (low C), regenerates with pattern (high C) |
| engagement | Rises with intentionality, falls with entropy |
| fatigue | Accumulates per gesture switch, never decreases during drawing |
| energy | Derived: `0.6*curiosity + 0.4*engagement * (1-0.5*fatigue)` |

**Narrative arc phases** (replace energy-threshold phases):
| Phase | Entry Condition |
|-------|-----------------|
| opening | Fresh canvas or regression (low I momentum) |
| developing | I momentum > 0.15, explored (10+ marks) |
| resolving | C > 0.6, coherence velocity stable |
| closing | narrative_complete() |

**Art Eras** (pluggable modules in `display/eras/`):
| Era | Gestures | Character | Active Pool |
|-----|----------|-----------|-------------|
| `gestural` | dot, stroke, curve, cluster, drag | Direction locks, orbital curves, full palette | ✅ |
| `pointillist` | single, pair, trio | Density zones, optical color mixing, complementary hues | ✅ |
| `field` | flow_dot, flow_dash, flow_strand | Vector-field flow lines, near-monochromatic | ✅ |
| `geometric` | 16 shape templates (circle, spiral, starburst, etc.) | Complete forms, stamps whole shapes per mark; each piece keeps to a 2–4 template vocabulary on one arrangement (cluster / constellation / band / ring) | ✅ |
| `resonance` | sediment, flow, scratch | Memory-field: marks deposit into a 48×48 field that decays/diffuses; revisits accumulated regions for layered, resonant forms (pure NumPy) | ✅ |

**Every era draws a per-piece disposition** (`EraState.disposition()`, see
above) — gestural a palette offset/span, a lead primitive and an accent pair, geometric a
2–4 template vocabulary, an accent share, an arrangement and a slice of its
warm/cool band, resonance a colour
key, field its long-standing seeds, pointillist its hue anchor and complement
share. It is recorded
per piece in `drawing_records.disposition`, so "did this actually vary the
work?" is answerable from the corpus rather than argued.

**All eras are equal peers.** Select via the art eras screen (joystick up/down + button) or MCP. Auto-rotate is a separate toggle (off by default) — when on, `choose_next_era()` picks the next era (a weighted random choice among registered eras, not a fixed cycle) on canvas clear. Era name persists in `canvas.json`.

**Key files:**
| File | Purpose |
|------|---------|
| `display/drawing_engine.py` | `DrawingEngine` — the mark loop, attention/coherence/arc updates, completion |
| `display/drawing_state.py` | `CanvasState`, `DrawingState`, `DrawingIntent`, completion gates and their constants |
| `display/art_era.py` | `EraState` base class + `ArtEra` protocol |
| `display/eras/__init__.py` | Era registry, `auto_rotate` toggle, rotation logic |
| `display/eras/gestural.py` | Gestural era (5 micro-primitives) |
| `display/eras/pointillist.py` | Pointillist era (dot accumulation) |
| `display/eras/field.py` | Field era (vector-field flow) |
| `display/eras/geometric.py` | Geometric era (16 shape templates, adapted from capsule) |
| `display/eras/resonance.py` | Resonance era (memory-field, 48×48 decaying/diffusing field) |

**Era switching:**
- **Art eras screen**: Joystick up/down to browse, button to select. Auto-rotate toggle at bottom.
- `manage_display(action="list_eras")` — all registered eras
- `manage_display(action="get_era")` — current era name + auto_rotate status
- `manage_display(action="set_era", screen="geometric")` — switch immediately

**Adding a new era:**
1. Create `display/eras/myera.py` with `MyEraState(EraState)` + `MyEra` class
2. Implement: `create_state(recent=())`, `choose_gesture()`, `place_mark()`, `drift_focus()`, `generate_color()`
3. Register in `display/eras/__init__.py`: `from .myera import MyEra; register_era(MyEra())`
4. The `EraState.intentionality()` method bridges to EISV — report commitment level [0,1]

## Systemd Services

```bash
# Check status
sudo systemctl status anima-broker-ex anima-broker anima

# Restart the Python pair (the Elixir broker rarely needs it; see Architecture
# for when it needs a release REBUILD, not just a restart)
sudo systemctl restart anima-broker anima

# View logs
sudo journalctl -u anima-broker -f
sudo journalctl -u anima -f
```

Service files: `/etc/systemd/system/anima.service`, `/etc/systemd/system/anima-broker.service`

## Git Commit Conventions

- Do NOT include Co-Authored-By lines in commit messages

## Testing

```bash
python3 -m pytest tests/ -x -q
```

## Shipping & Deploying to Pi

Agents handle merges and Pi deploys end-to-end without leaving PRs or Pi syncs for manual operator ceremony:

```bash
# 1. Ship changes (opens PR + merges on green CI for runtime; direct push on main for docs/scripts)
#    and deploy the landed main commit to Lumen:
./scripts/dev/ship.sh --deploy "commit message"

# 2. Or deploy an already-merged origin/main to Lumen (and advance local checkout):
cirwel update
# (or directly from a clean origin/main checkout: ./deploy.sh --host lumen)
```

MCP fallback (when deploying from a remote client without SSH):
```bash
mcp__anima__git_pull(restart=true)
```

**After restart, wait 2 minutes.** The Pi is slow to boot the service. You will see "SSE server unavailable" or "fetch failed" errors during this window — this is normal and expected. Do NOT panic, do NOT retry rapidly, and do NOT fall back to SSH. Hammering the Pi during restart can crash WiFi and require a reflash. Just wait 2 minutes and try again.

## UNITARES Integration

The **Elixir broker** (`anima-broker-ex`, `AnimaBroker.Governance.Client`) is the
sole UNITARES caller since the Phase-2 cutover (2026-07-09). It reads anima state
from the live envelope, checks in as Lumen's own UUID every ~180s, and writes the
decision to the SHADOW envelope with a `governance_at` timestamp. The Python
broker (`stable_creature.py`) runs in passthrough (`ANIMA_GOVERNANCE_FROM_SHM`);
its own check-in loop is disabled and it republishes the shadow's governance
slice into the live envelope. The **server** reads governance from SHM (`display_loop.py`, `sync_governance_and_render_display`) and has a fallback (`loop_phases.server_governance_fallback`): if no "via unitares" decision arrives for 240s (`SERVER_GOVERNANCE_FALLBACK_SECONDS`), the server calls UNITARES directly using its native async event loop. This fallback exists because the broker's sync+ThreadPoolExecutor+new-event-loop pattern has reliability issues with aiohttp sessions.

```
UNITARES_URL=http://<tailscale-ip>:8767/mcp/  # verify Mac IP with `tailscale status`
```

Projects anima into body EISV telemetry: Warmth→Energy proxy, Clarity→Integrity proxy, 1-Stability→Entropy proxy, clamp(E−I)→**Valence**. This is check-in input, not UNITARES's inferred state.

⚠️ **V is Valence, not Void.** `eisv_mapper.py` computes `V = max(-1, min(1, E - integrity))` — a signed value (+hot / −careful), not a [0,1] magnitude. Presence is **not** in the EISV mapping. The old `(1-Presence)*0.3→Void` reading is retired: it only reported the positive half and was not comparable to other agents' V. Anything that assumes V ≥ 0, or that reads V as inverse-presence, is wrong.

**Circuit breaker** (in `unitares_bridge.py`): 2 consecutive failures trigger exponential backoff (15s→30s→60s→120s). Any success resets to 15s.

**Three EISV contexts:**
- **DrawingEISV** (`display/drawing_state.py`, an alias of `DrawingState`, driven by `DrawingEngine`) — proprioceptive, drives drawing behavior (closed loop)
- **Body EISV projection** (eisv_mapper.py) — lossy anima→EISV telemetry used by trajectory awareness and submitted as governance sensor evidence
- **Governance EISV** (UNITARES) — behavioral primary estimate plus separately exposed ODE fallback/diagnostics; never substitute the body projection

Runtime payloads use `body_anima`, `body_eisv_projection`, `drawing_eisv`, and `governance_eisv`. Bare `anima` and `eisv` are compatibility aliases and must carry provenance.

Local fallback (`_local_governance()`) is an offline local reading when Mac is unreachable: `source: "local"`, `offline: true`, action `proceed`/`guide`, **never `pause`** (2026-11-28; it used to pause on the entropy/integrity cuts, which made an outage stricter than a reachable server in observe posture). Only a real UNITARES `AGENT_PAUSED` refusal stops drawing; the bridge classifies it as a `source: "unitares"` pause and it does not count against the circuit breaker.
Server syncs `_ctx.last_governance_decision` from SHM when `governance_at` is within `SHM_GOVERNANCE_STALE_SECONDS` (210s).

### Reading Lumen's own ranges

Two read-only reports exist so a fixed cut can be checked against the signal
actually feeding it, instead of guessed at. Both open the DB `mode=ro`, name no
threshold (a cut's health is a question about its consumer), and are opt-in
because they scan a corpus:

| Call | Population | Answers |
|------|-----------|---------|
| `diagnostics(channel_distributions=true)` | `drawing_records` env columns | is `activity_state`'s `>500` bright cut still reachable on the residual? |
| `diagnostics(anima_distributions=true)` | `state_history` | are `self_model`'s `warmth_baseline_low` (<0.40) / `presence_baseline_low` (<0.35) constant-verdict beliefs? |

⚠️ The anima report is a **proxy answering in one direction only**. Temperament
is never persisted — `state_history` holds the raw anima it is smoothed from,
and an EMA shares its source's mean with a *narrower* spread. So a percentile
already clear of a temperament cut is clear there too (conclusive); one that
crosses it here may not cross there (inconclusive). The payload carries this
caveat with the numbers. **Measured 2026-11-12** (90 days, n=17,405):

| Dimension | min | p05 | p25 | p50 | p75 | p95 | max |
|-----------|-----|-----|-----|-----|-----|-----|-----|
| warmth | 0.306 | 0.366 | 0.422 | 0.495 | 0.582 | 0.701 | 0.805 |
| clarity | 0.488 | 0.572 | 0.724 | 0.813 | 0.865 | 0.942 | 1.000 |
| stability | 0.519 | 0.738 | 0.784 | 0.809 | 0.835 | 0.865 | 0.992 |
| presence | 0.568 | 0.703 | 0.709 | 0.714 | 0.719 | 0.733 | 0.880 |

`presence_baseline_low` (<0.35) is a **constant-verdict belief, conclusively**:
the raw minimum over 90 days is 0.568, and temperament is narrower still.
`warmth_baseline_low` (<0.40) is **inconclusive**: raw warmth crosses the cut
(between p05 and p25), so temperament may or may not. The light question is
answered in the Light Sensor section above.

### Self-Relative Sensor Residuals (`#79`, `#175`)

`SensorResidualTracker` (`sensor_residuals.py`, persisted in `~/.anima/sensor_residuals.json` by the broker only; `anima.py` never imports it; `SCHEMA_VERSION = 1`, `COMPARISON_VERSION = 2` since aligning `composites.stability` to the 4 orthogonal Stage-2 channels excluding `eeg_delta_power`) tracks Welford-then-EW baselines (`DEFAULT_MIN_SAMPLES = 43,200` / ~24h diurnal warm-up, `DEFAULT_WINDOW_SAMPLES = 302,400` / ~7d horizon at 2s broker ticks) with a 60-tick deferred identical-value frozen guard on physical I2C channels.

- **Explicit operator cutover & self-gating latch (`ANIMA_SENSOR_RESIDUALS_MODE`, default `"shadow"`):** Defaults to `"shadow"` (`authority: "shadow_observation_only"`, `moves_no_gate: true`) so deploys and restores where `anima.env` has not opted in never change sensing silently. Setting `ANIMA_SENSOR_RESIDUALS_MODE=auto` in `~/.anima/anima.env` promotes and latches Stage 2 (`authority: "broker_self_relative_residuals"`, `moves_no_gate: false`) once `observed_ticks >= 345,600`, `ambient_temp_c` and simultaneous 3-of-4 Stage-2 stability channels have `>= 302,400` warm ticks with non-degenerate variance (`> 1e-6`), and paired correlations vs smoothed legacy anima align (`warmth r > 0`, `stability r < 0`). `"stage2"` forces Stage 2 immediately (including during warmup); setting `"shadow"` and restarting `anima-broker` rolls back cleanly without resetting baselines.
- **Stage-2 sensing (`anima.py` when broker/SHM supplies `sensor_residuals`):**
  - `warmth`: maps environmental `z(ambient_temp_c)` directly via `0.5 + 0.5 * tanh(z / 3.0)` (`cpu_temp_c - ambient_temp_c` is excluded from warmth because fan-regulated CPU heat gives `r(amb, cpu-amb) = -0.76`, which would cancel room temperature; 90d smoothed replay `n=18,050`: p05 `0.261`, p50 `0.455` vs legacy `0.463`, p95 `0.762`, sd `0.1506`, `r(amb) = +0.714`, `r(cpu%) = +0.027`). Non-warm `ambient_temp_c` fails toward neutral `0.5`.
  - `stability`: replaces hand-set humidity/pressure ideals and constant-offset raw memory/theta+delta levels with per-channel `min(1, |z| / 3.0)` on `humidity_pct`, `memory_percent` (`min_sigma=1.0%` retained intentionally so ~0.8% normal RSS breathing stays `<1σ`), `pressure_hpa`, and I/O-wait `eeg_theta_power` (`eeg_delta_power` omitted to avoid CPU/thermal aliasing), alongside `missing_sensors` (90d replay `n=13,973`: p05 `0.703`, p50 `0.864` matching `1 - hop('Lumen').s_setpoint = 0.870`, p95 `0.947`, sd `0.0800` vs legacy `0.0413`; drivers `r(|z_hum|)=-0.685`, `r(|z_mem|)=-0.531`, `r(|z_prs|)=-0.529`, `r(|z_theta|)=-0.340`). Non-warm residual channels score neutral `0.5` uncertainty without double-counting `missing_sensors` (Invariant 2).
  - **Hardware safety bounds (`#79` item 3, enforced both pre- and post-`MoodMomentum`):** `cpu_temp_c >= 80°C` or `ambient_temp_c >= 45°C` floors `warmth >= 0.85`; `ambient_temp_c <= 10°C` caps `warmth <= 0.20`; `memory_percent` ramps instability continuously from `0.0` at `85%` to `1.0` at `95%`; `throttled_now` / `undervoltage_now` caps `stability <= 0.25`.
  - Online correlations in `sensor_residuals.json` continue comparing residual z-scores against a parallel smoothed legacy `Anima` reference in `stable_creature.py`, and `display_loop.py` forwards Stage-2 SHM residuals to the server's raw tension tracker.

## Identity, Continuity, and Control

**Visitor attribution — a channel is not a person.** `normalize_visitor_identity()`
resolves PERSON from an explicit **name** claim only. It used to also match the
`source` argument against the operator's aliases (`"dashboard"` was one), and the
check was `id in aliases OR source in aliases` — so the channel **overrode the
author the caller supplied**, and an agent answering through the dashboard was
durably recorded as the operator, as a PERSON. The generic role words
(`"caretaker"`, `"human"`) were the same mistake: anyone can type them. Do not
re-add surface-based or role-word inference; an unattributed caller is
`ANONYMOUS_VISITOR_ID`, recorded as an AGENT. `source` is kept for provenance,
never for identity. ⚠️ Records written before 2026-08-02 are contaminated — the
operator's `interaction_count` includes agent visits and cannot be separated.

**Two identity notions (do not conflate):**
- **Record identity:** `creature_id` + SQLite (`identity/store.py`) — continuity of *this* deployment’s database file.
- **Trajectory identity:** `TrajectorySignature` (`trajectory.py`) — behavioral similarity over time. Same UUID with different lived history is still one record; trajectory compares *patterns*.

⛔ **Η (homeostatic) is reported, never weighted.** `similarity()` sums the
**five** components in `SIMILARITY_WEIGHTS` (Π .18, Β .18, Α .30, Ρ .22, Δ .12).
Η is excluded because `compute_trajectory_signature()` *builds* it from the
others — `set_point` ← `attractor["center"]`, `basin_shape` ←
`attractor["covariance"]`, `recovery_tau` ← `recovery["tau_estimate"]` — so
weighting it re-weighted Α and Ρ under another name. This is the same
double-counting class as `alpha = 1 − beta` in the neural bands. It shipped
that way from 2026-04-03 to 2026-08-14 while the paper's Appendix A claimed
otherwise. `TestEtaExcludedFromWeightedSum` fails if it comes back; the
deprecated `is_same_identity()` alias points at
`is_operationally_continuous()` because the relation is a tolerance relation,
not transitive identity.

**Restore / fork:** `restore_lumen.sh` and restoring `anima.db` **preserve** record identity and accumulated history. A **fresh** DB (new install, no copy) yields a **new** `creature_id`. Copying DB to another Pi **forks** record identity; behavior and trajectory may diverge with environment.

**Governance boundary:** UNITARES is **advisory** (behavioral state estimation and policy verdicts; ODE state is fallback/diagnostics). The broker still owns sensors and learning; **SHM** carries governance for the server. **`_local_governance()`** when Mac is unreachable is a **fallback**, not a substitute for embodied state — it keeps check-ins from going silent, not from replacing sensors.

**Damping time scales (broker tick ≈ 2s):** Fast noise is filtered so state reads as a creature, not a flickering meter.

| Layer | Where | Role |
|-------|--------|------|
| Anima mood | `MoodMomentum` in `anima.py` | Per-dimension α ∈ [0.08, 0.25] — EMA on raw anima |
| Temperament | `TEMPERAMENT_ALPHA` in `inner_life.py` | α ∈ [0.005, 0.010] — ~2–5 min half-life (see file comments) |
| Drives | `inner_life.py` | Accumulate/decay per tick toward “wanting…” |
| Neural bands | `computational_neural.py` | EMA on θ, γ (α ≈ 0.2–0.3) |
| LEDs | `display/leds/display.py` | Debounce + brightness easing |

Tuning mood vs temperament alphas changes how **responsive** vs **stubborn** the system feels — constants live in the files above.

## Operational Facts

Things agents keep re-discovering. Read this so you don't waste time.

| Fact | Detail |
|------|--------|
| **Transport** | Streamable HTTP only at `/mcp/`. SSE was removed. No `/sse` endpoint exists. OAuth 2.1 required via Cloudflare tunnel (`lumen.cirwel.org`); LAN/Tailscale/localhost are open. |
| **OAuth env vars** | `ANIMA_OAUTH_ISSUER_URL` (AS issuer, e.g. `https://lumen.cirwel.org`), `ANIMA_OAUTH_AUTO_APPROVE`, `ANIMA_OAUTH_SECRET` (optional), `ANIMA_OAUTH_DB_PATH` (defaults `~/.anima/oauth.db` — tokens persist across restarts), `ANIMA_OAUTH_RESOURCE_URL` (defaults `<issuer>/mcp/` — must match the URL the client has stored or claude.ai marks the connector errored). See `docs/operations/SECRETS_AND_ENV.md`. |
| **Admin gate** | The six destructive tools (`git_pull`, `deploy_from_github`, `system_service`, `system_power`, `fix_ssh_port`, `setup_tailscale`) need `X-Anima-Admin` matching `ANIMA_ADMIN_SECRET`. **Unset ⇒ fails CLOSED** (they refuse; it used to be a no-op). Escape hatch for local dev only: `ANIMA_ADMIN_ALLOW_UNAUTH_IF_NO_SECRET=true`. If a destructive tool returns "ANIMA_ADMIN_SECRET is not set", the Pi lost `anima.env` — don't debug the handler. |
| **anima.env is NOT backed up** | Deliberate — it holds secrets and the off-site archive is unencrypted. So a reflash restores Lumen *without* any secrets, and `restore_lumen.sh` recreates it from the all-empty template. The script now lists which keys came back blank; put `ANIMA_ADMIN_SECRET` back or the destructive tools stay closed. Mac copy: `~/.config/cirwel/secrets.env`. |
| **Outbound heartbeat** | `ANIMA_HEARTBEAT_URL` is not backed up. Empty means the off-host dead-man's switch is inert even when its timer is green; `/health/detailed` reports `outbound_heartbeat` degraded after 24h. Provision and prove one stale-summary `/fail` phone delivery per `docs/operations/HEARTBEAT.md`. |
| **Ports** | anima-mcp = **8766**, UNITARES governance = **8767**. Never guess. |
| **Pi restart time** | **2 minutes** after `git_pull(restart=true)`. Wait. Don't panic at proxy errors. Do NOT SSH or retry MCP during this window — it can crash WiFi. |
| **Tailscale IPs** | Verify with `tailscale status`. IPs may change after reinstall. |
| **SSH to Pi** | Port 22 standard. If SSH times out/refused, try port 2222: `ssh -p 2222 -i ~/.ssh/id_ed25519_pi unitares-anima@<tailscale-ip>` (see `docs/operations/PI_ACCESS.md`). |
| **alive_ratio** | `total_alive_seconds / age_seconds`. As of April 2026, ~66% (Pi stability has improved significantly since early days). |
| **Neural waves** | Computational proprioception from CPU/memory/IO — not real EEG. High delta = stable system, not sleep. |
| **No client uses /sse** | Claude Code, Claude Desktop, Cursor all connect to `/mcp/`. |
| **docs/ folder** | Developer reference only. Agents read CLAUDE.md, not docs/. Don't expect docs/ to reach other agents. |
| **Backups** | `~/backups/lumen/` — real automated backups (hourly snapshots + rsync mirror). `~/lumen-backups/` is OLD/STALE — ignore it. |
| **Restore after reflash** | One command: `cd ~/projects/anima-mcp && ./scripts/restore_lumen.sh`. Do NOT do it manually. See `docs/operations/BACKUP_AND_RESTORE.md`. |
| **Scheduled jobs** | All on systemd timers, none in cron (since 2026-11-13): `wifi-watchdog` 2min, `anima-watchdog` 5min, `lumen-heartbeat` 5min, `lumen-journal-archive` hourly, and the hourly stagger `anima-db-maintenance` :00 → `anima-db-backup` :15 → `anima-state-backup` :30 → `anima-storage-maintenance` :45. See them with `systemctl list-timers 'anima-*' 'lumen-*' 'wifi-*'`. `scripts/install_scheduled_jobs.sh` (run by deploy and restore) installs them and retires old crontab lines. Don't add cron entries — the WiFi watchdog ran twice for that reason. |
| **Pi hourly snapshot (:15)** | `scripts/backup_db.sh` snapshots into `/dev/shm`, then writes to the SD card in fsync'd 4MB chunks. Writing the ~280MB copy straight to the card stalled the broker ~26s every hour (server: "Too many consecutive errors"); staged, the broker's longest gap was 4.9s (measured 2026-10-15). `ionice` cannot fix it: buffered writeback is not charged to the process. |
| **Journal retention** | The Pi journal is volatile (`/run/log/journal`). The broker's terminal face is drawn only when stdout is a TTY; in the journal it was ~81% of all lines and held retention to ~32h. Journal timestamps older than that are a retention artifact, not a start time. |
| **Before declaring data lost** | Run `ls -lt ~/backups/lumen/anima_*.db | head -5` first. Backups run twice daily minimum. |

## Shared Memory Schema

`/dev/shm/anima_state.json`:
```json
{
  "updated_at": "...",
  "data": {
    "readings": { "cpu_temp_c": ..., "eeg_delta_power": ... },
    "anima": { "warmth": 0.36, "clarity": 0.73, ... },
    "led_proprioception": { "source": "led_hardware_controller", "brightness": 0.04, "optical_drive": 0.02 },
    "light_attribution": { "mode": "raw_preserving_gated", "status": "warming", "raw_lux": 12.8, "external_lux_residual": null, "used_by_clarity": false },
    "wifi_connected": true,
    "activity": { "level": "active", "reason": "engaged" },
    "learning": {
      "preferences": { "satisfaction": 0.87 },
      "self_beliefs": { "stability_recovery": { "confidence": 0.68 } },
      "agency": { "action_values": { "focus_attention": 0.22 } }
    }
  }
}
```
