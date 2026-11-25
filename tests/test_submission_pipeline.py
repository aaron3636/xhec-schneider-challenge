"""Exercise the launcher without installing packages or running expensive models."""

import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

import main


def make_inputs(data_dir, repo_dir):
    files = [data_dir / name for name in main.WORKBOOKS]
    files += [data_dir / "data" / "energy_prices_monthly_wide.csv"]
    files += [repo_dir / "external" / name for name in main.SNAPSHOTS]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic input", encoding="utf-8")
    return files


def test_preflight_lists_missing_inputs_and_requires_bundled_equities(tmp_path):
    data_dir, repo_dir = tmp_path / "Data", tmp_path / "repo"
    files = make_inputs(data_dir, repo_dir)
    assert main.check_inputs(data_dir, repo_dir) == files
    (repo_dir / "external" / "equities_monthly.csv").unlink()
    (data_dir / main.WORKBOOKS[0]).write_text("", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        main.check_inputs(data_dir, repo_dir)
    assert "equities_monthly.csv" in str(exc.value)
    assert main.WORKBOOKS[0] in str(exc.value)


@pytest.mark.parametrize(
    ("system", "suffix"), [("nt", "Scripts/python.exe"), ("posix", "bin/python")]
)
def test_virtualenv_paths_on_windows_and_macos(tmp_path, system, suffix):
    assert main.environment_python(tmp_path, system) == tmp_path / suffix


def test_setup_installs_then_relaunches_with_space_safe_arguments(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(main, "HERE", tmp_path)
    calls = []
    environments = []
    monkeypatch.setattr(
        main.venv,
        "EnvBuilder",
        lambda **kw: SimpleNamespace(create=environments.append),
    )
    monkeypatch.setattr(
        main.subprocess,
        "run",
        lambda cmd, **kw: calls.append((cmd, kw)) or SimpleNamespace(returncode=0),
    )
    args = Namespace(
        mode="submission",
        data_dir=tmp_path / "challenge data",
        outputs_dir=tmp_path / "results folder",
        seed=7,
        reuse_cache=True,
    )
    assert main.setup_environment(args) == 0
    assert environments == [tmp_path / ".venv-submission"]
    install, launch = calls
    assert install[0][1:4] == ["-m", "pip", "install"]
    assert install[1]["check"] is True
    assert str(main.REQUIREMENTS) in install[0]
    assert str(args.data_dir) in launch[0]  # One argument, despite containing spaces.
    assert "--skip-setup" in launch[0] and "--reuse-cache" in launch[0]
    assert "--seed" in launch[0] and "7" in launch[0]


@pytest.mark.parametrize("reuse_cache", [False, True])
def test_pipeline_order_cache_policy_and_data_download_block(
    tmp_path, monkeypatch, reuse_cache
):
    calls = []
    args = Namespace(
        data_dir=tmp_path / "Data",
        outputs_dir=tmp_path / "outputs",
        seed=42,
        reuse_cache=reuse_cache,
    )
    monkeypatch.setattr(main, "REQUIREMENTS", tmp_path / "requirements.txt")
    main.REQUIREMENTS.write_text("pandas==2.3.3", encoding="utf-8")
    monkeypatch.setattr(
        main.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw))
    )
    monkeypatch.setitem(
        sys.modules,
        "models",
        SimpleNamespace(CHRONOS_MODEL="test", CHRONOS_REVISION="pinned"),
    )
    monkeypatch.setattr(main.importlib.metadata, "distributions", lambda: [])
    monkeypatch.setattr(main.platform, "platform", lambda: "synthetic-platform")

    def fake_export(outputs_dir):
        assert len(calls) == 2  # Both prior stages must have succeeded.
        output = outputs_dir / "team_03_forecast_202609.csv"
        output.write_text("synthetic submission", encoding="utf-8")
        return output

    monkeypatch.setattr(main, "create_submission", fake_export)
    main.run_submission(args, [])
    assert [Path(c[0][2]).name for c in calls] == ["run_backtest.py", "margin.py"]
    assert calls[0][0][3:] == ([] if reuse_cache else ["--rerun", "all"])
    env = calls[0][1]["env"]
    assert env["SCHNEIDER_OFFLINE_DATA"] == "1"
    assert env["SCHNEIDER_SEED"] == env["PYTHONHASHSEED"] == "42"
    assert env["SCHNEIDER_DATA_DIR"] == str(args.data_dir)
    manifest = json.loads(
        (args.outputs_dir / "submission_run.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "complete" and manifest["chronos_revision"] == "pinned"
    assert len(manifest["output_sha256"]["team_03_forecast_202609.csv"]) == 64


def test_training_failure_stops_before_costs_or_export(tmp_path, monkeypatch):
    calls = []

    def fail(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(main.subprocess, "run", fail)
    args = Namespace(data_dir=tmp_path, outputs_dir=tmp_path, seed=0, reuse_cache=False)
    with pytest.raises(subprocess.CalledProcessError):
        main.run_submission(args, [])
    assert len(calls) == 1
    assert not (tmp_path / "submission_run.json").exists()


def test_offline_data_guard_prevents_even_attempting_a_download(tmp_path, monkeypatch):
    import fetch_external

    monkeypatch.setattr(fetch_external, "RAW", tmp_path)
    monkeypatch.setenv("SCHNEIDER_OFFLINE_DATA", "1")
    with pytest.raises(FileNotFoundError, match="downloads are disabled"):
        fetch_external.download("https://example.invalid/data", "missing.csv")
