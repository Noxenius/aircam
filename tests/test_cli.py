from __future__ import annotations

from pathlib import Path

import pytest

from aircam import cli


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--version"])
    assert excinfo.value.code == 0
    assert "aircam" in capsys.readouterr().out


def test_bare_invocation_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_run(args):
        seen["command"] = args.command
        seen["backend"] = args.backend
        return 0

    monkeypatch.setattr(cli, "cmd_run", fake_run)
    assert cli.main(["--backend", "dry-run"]) == 0
    assert seen == {"command": "run", "backend": "dry-run"}


def test_keys_name(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["keys", "--name", "dot"]) == 0
    assert capsys.readouterr().out.strip() == "52"


def test_keys_unknown_name(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["keys", "--name", "nope"]) == 1
    assert "unknown key" in capsys.readouterr().err


def test_config_save_and_show(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "config.toml"
    assert cli.main(["-c", str(path), "init"]) == 0
    assert path.exists()
    assert cli.main(["-c", str(path), "config", "show"]) == 0
    assert "[zones]" in capsys.readouterr().out


def test_download_model_writes_a_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aircam import tracker

    payload = b"fake model bytes"

    class FakeResponse:
        def __init__(self) -> None:
            self._done = False

        def read(self, size: int) -> bytes:
            if self._done:
                return b""
            self._done = True
            return payload

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(tracker.urllib.request, "urlopen", lambda *a, **k: FakeResponse())
    target = tmp_path / "model.task"
    # The default model is pinned by checksum, so a wrong payload is rejected...
    assert cli.main(["download-model", "--model", str(target)]) == 1
    assert not target.exists()
    assert not target.with_suffix(".task.part").exists()

    # ...while a matching checksum is accepted.
    import hashlib

    monkeypatch.setattr(tracker, "DEFAULT_MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    assert cli.main(["download-model", "--model", str(target)]) == 0
    assert target.read_bytes() == payload
