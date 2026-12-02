"""Executable contracts for the pre-deploy snapshot transaction."""

import argparse
import importlib.util
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "anima_sync_state_under_test", ROOT / "scripts" / "sync_state.py"
)
assert SPEC and SPEC.loader
sync_state = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sync_state)


def _valid_db(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE continuity (id INTEGER PRIMARY KEY)")


def _args(backup_dir: Path) -> argparse.Namespace:
    return argparse.Namespace(
        host="lumen.test",
        user="anima",
        port=22,
        identity_file=None,
        remote_db="~/.anima/anima.db",
        remote_oauth_db="~/.anima/oauth.db",
        backup_dir=backup_dir,
        snapshot=None,
        yes=False,
        keep=2,
    )


def test_verify_sqlite_rejects_non_database(tmp_path):
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_text("not sqlite")

    with pytest.raises(sync_state.SyncError):
        sync_state._verify_sqlite(corrupt)


def test_verify_learned_state_requires_all_authoritative_files(tmp_path):
    (tmp_path / "preferences.json").write_text("{}")

    with pytest.raises(sync_state.SyncError, match="learned-state mirror is incomplete"):
        sync_state._verify_learned_state(tmp_path)


def test_verify_learned_state_rejects_malformed_json(tmp_path):
    for name in (
        "anima_config.json",
        "preferences.json",
        "self_model.json",
        "patterns.json",
        "metacognition_baselines.json",
    ):
        (tmp_path / name).write_text("{}")
    (tmp_path / "patterns.json").write_text("{")

    with pytest.raises(sync_state.SyncError, match="patterns.json"):
        sync_state._verify_learned_state(tmp_path)


def test_pull_publishes_only_after_db_and_learned_state_verify(tmp_path, monkeypatch):
    backup_root = tmp_path / "predeploy"
    args = _args(backup_root)
    remote_commands: list[str] = []

    def fake_remote(_args, command, **_kwargs):
        remote_commands.append(command)
        return SimpleNamespace(
            stdout="oauth=1" if command.startswith("python3 -c ") else ""
        )

    def fake_run(command, **_kwargs):
        assert command[0] == "scp"
        _valid_db(Path(command[-1]))

    def fake_mirror(_args, destination):
        destination.mkdir(parents=True)
        for name in (
            "anima_config.json",
            "preferences.json",
            "self_model.json",
            "patterns.json",
            "metacognition_baselines.json",
        ):
            (destination / name).write_text("{}")

    monkeypatch.setattr(sync_state, "_remote", fake_remote)
    monkeypatch.setattr(sync_state, "_run", fake_run)
    monkeypatch.setattr(sync_state, "_mirror_learned_state", fake_mirror)

    snapshot = sync_state.sync_pull(args)

    assert sync_state._verify_sqlite(snapshot / "anima.db") is None
    assert sync_state._verify_sqlite(snapshot / "oauth.db") is None
    assert (snapshot / "anima_data" / "preferences.json").exists()
    assert (snapshot / "manifest.json").exists()
    assert (backup_root / "latest").resolve() == snapshot.resolve()
    assert any("src.backup(dst)" in command for command in remote_commands)
    assert any(command.startswith("rm -f /tmp/anima-predeploy-") for command in remote_commands)
    assert not list(backup_root.glob(".staging-*"))


def test_failed_pull_keeps_previous_latest_and_removes_staging(tmp_path, monkeypatch):
    backup_root = tmp_path / "predeploy"
    previous = backup_root / "20260810T120000.000000Z"
    previous.mkdir(parents=True)
    (previous / "manifest.json").write_text("{}")
    (backup_root / "latest").symlink_to(previous.name, target_is_directory=True)
    args = _args(backup_root)

    attempts: list[str] = []
    sleeps: list[float] = []

    def always_fails(command, **_kwargs):
        attempts.append(command[0])
        raise sync_state.SyncError("transfer failed")

    monkeypatch.setattr(sync_state, "_remote", lambda *_a, **_k: None)
    monkeypatch.setattr(sync_state, "_run", always_fails)
    monkeypatch.setattr(sync_state.time, "sleep", sleeps.append)

    with pytest.raises(sync_state.SyncError, match="transfer failed"):
        sync_state.sync_pull(args)

    # Bounded: one try plus one per configured delay, then fail closed.
    assert attempts == ["scp"] * (len(sync_state.TRANSFER_RETRY_DELAYS) + 1)
    assert sleeps == list(sync_state.TRANSFER_RETRY_DELAYS)
    assert os.readlink(backup_root / "latest") == previous.name
    assert not list(backup_root.glob(".staging-*"))


def test_pull_survives_a_transfer_cut_mid_copy(tmp_path, monkeypatch, capsys):
    """2026-12-02: a tailnet path change cut the DB scp 49s in and aborted a deploy."""
    backup_root = tmp_path / "predeploy"
    args = _args(backup_root)
    scp_calls: list[str] = []

    def fake_remote(_args, command, **_kwargs):
        return SimpleNamespace(stdout="oauth=1" if command.startswith("python3 -c ") else "")

    def flaky_scp(command, **_kwargs):
        assert command[0] == "scp"
        destination = Path(command[-1])
        first_try = destination.name not in {Path(c).name for c in scp_calls}
        scp_calls.append(command[-1])
        # Every attempt starts with no file left by an earlier one.
        assert not destination.exists()
        if first_try:
            destination.write_bytes(b"SQLite format 3\x00 truncated")
            raise sync_state.SyncError("scp failed (255): Connection closed")
        _valid_db(destination)

    def fake_mirror(_args, destination):
        destination.mkdir(parents=True)
        for name in (
            "anima_config.json",
            "preferences.json",
            "self_model.json",
            "patterns.json",
            "metacognition_baselines.json",
        ):
            (destination / name).write_text("{}")

    monkeypatch.setattr(sync_state, "_remote", fake_remote)
    monkeypatch.setattr(sync_state, "_run", flaky_scp)
    monkeypatch.setattr(sync_state, "_mirror_learned_state", fake_mirror)
    monkeypatch.setattr(sync_state.time, "sleep", lambda _s: None)

    snapshot = sync_state.sync_pull(args)

    assert [Path(c).name for c in scp_calls] == ["anima.db", "anima.db", "oauth.db", "oauth.db"]
    assert sync_state._verify_sqlite(snapshot / "anima.db") is None
    assert sync_state._verify_sqlite(snapshot / "oauth.db") is None
    assert (backup_root / "latest").resolve() == snapshot.resolve()
    err = capsys.readouterr().err
    assert "database copy interrupted (attempt 1/3)" in err
    assert "oauth database copy interrupted (attempt 1/3)" in err


def _completed(returncode: int, stderr: str = "") -> SimpleNamespace:
    return SimpleNamespace(returncode=returncode, stdout="", stderr=stderr)


def test_mirror_accepts_rsync_exit_24_without_retrying(tmp_path, monkeypatch):
    """Exit 24 (an inbox event the broker consumed mid-scan) is success, through the real _run."""
    calls: list[str] = []

    def fake_subprocess_run(command, **_kwargs):
        calls.append(command[0])
        return _completed(24)

    monkeypatch.setattr(sync_state.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(
        sync_state.time, "sleep", lambda _s: pytest.fail("exit 24 must not be retried")
    )

    sync_state._mirror_learned_state(_args(tmp_path), tmp_path / "anima_data")

    assert calls == ["rsync"]


def test_nonzero_exit_is_retried_through_the_real_run(tmp_path, monkeypatch):
    codes = iter([255, 0])
    calls: list[str] = []

    def fake_subprocess_run(command, **_kwargs):
        calls.append(command[0])
        return _completed(next(codes), "Connection closed by remote host")

    monkeypatch.setattr(sync_state.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(sync_state.time, "sleep", lambda _s: None)

    result = sync_state._run_transfer(["scp"], label="database copy", timeout=240)

    assert result.returncode == 0
    assert calls == ["scp", "scp"]


@pytest.mark.parametrize(
    "failure",
    [
        sync_state.subprocess.TimeoutExpired(cmd="scp", timeout=240),
        FileNotFoundError("scp"),
    ],
    ids=["timeout", "not-startable"],
)
def test_timeout_and_launch_failure_are_not_retried(monkeypatch, failure):
    """A slow link that reaches the timeout would only restart the copy from byte 0."""
    calls: list[str] = []

    def fake_subprocess_run(command, **_kwargs):
        calls.append(command[0])
        raise failure

    monkeypatch.setattr(sync_state.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(
        sync_state.time, "sleep", lambda _s: pytest.fail("must not wait to retry")
    )

    with pytest.raises(sync_state.SyncNotRetryable):
        sync_state._run_transfer(["scp"], label="database copy", timeout=240)
    assert calls == ["scp"]


def test_pruning_never_deletes_newly_published_snapshot_if_clock_moved(tmp_path):
    names = [
        "20260809T120000.000000Z",
        "20260810T120000.000000Z",
        "20260811T120000.000000Z",
    ]
    snapshots = []
    for name in names:
        path = tmp_path / name
        path.mkdir()
        (path / "manifest.json").write_text("{}")
        snapshots.append(path)

    sync_state._prune_snapshot_generations(
        tmp_path,
        2,
        preserve=snapshots[0],
    )

    assert snapshots[0].exists()
    assert not snapshots[1].exists()
    assert snapshots[2].exists()


def test_retried_mirror_starts_from_an_empty_directory(tmp_path, monkeypatch):
    """A file copied by a cut attempt and gone from the Pi must not survive the retry."""
    destination = tmp_path / "anima_data"
    seen_before_attempt: list[list[str]] = []

    def flaky_rsync(command, **_kwargs):
        assert command[0] == "rsync"
        seen_before_attempt.append(sorted(p.name for p in destination.iterdir()))
        if len(seen_before_attempt) == 1:
            (destination / "consumed-event.json").write_text("{}")
            raise sync_state.SyncError("rsync failed (12): connection unexpectedly closed")
        (destination / "preferences.json").write_text("{}")

    monkeypatch.setattr(sync_state, "_run", flaky_rsync)
    monkeypatch.setattr(sync_state.time, "sleep", lambda _s: None)

    sync_state._mirror_learned_state(_args(tmp_path), destination)

    assert seen_before_attempt == [[], []]
    assert sorted(p.name for p in destination.iterdir()) == ["preferences.json"]
