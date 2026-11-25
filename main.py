"""Launch the submission pipeline or the local decision web app.

Uses only the standard library until dependencies have been installed into a
dedicated virtual environment. Data snapshots remain local; only Python packages
and pinned public Chronos weights may need downloading. No API keys are needed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import venv
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUIREMENTS = HERE / "requirements-submission.txt"
WORKBOOKS = (
    "Copia de Europe Steel INDEXES.xlsx",
    "LME_Copper_Aluminium_EU_Monthly_2016_2026.xlsx",
    "RM_Prices_XHEC_Challenge_v1.xlsx",
    "benchmark-modules-fonctionnels-rm6-ne-iqi-3-fonctions-400a-appareillage-"
    "isolement-et-coupure-dans-le-gaz-sf6.xlsx",
    "RMU_IQI_EU_Price_Benchmark_2017-2026_Synthetic (1).xlsx",
    "Epoxy for student.xlsx",
)
SNAPSHOTS = (
    "external_monthly.csv", "futures_monthly.csv", "equities_monthly.csv",
    "raw/estat_hicp_fr.csv", "raw/estat_hicp_hu.csv",
    "raw/estat_lci_manuf_fr.csv", "raw/estat_lci_manuf_hu.csv",
)


def environment_python(directory: Path, system: str | None = None) -> Path:
    """Choose the venv executable without shell activation or OS-specific commands."""
    return directory / ("Scripts/python.exe" if (system or os.name) == "nt" else "bin/python")


def check_inputs(data_dir: Path, repo_dir: Path = HERE) -> list[Path]:
    paths = [data_dir / name for name in WORKBOOKS]
    paths += [data_dir / "data" / "energy_prices_monthly_wide.csv"]
    paths += [repo_dir / "external" / name for name in SNAPSHOTS]
    missing = [str(p) for p in paths if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise ValueError(
            "Missing or empty pipeline inputs:\n- " + "\n- ".join(missing)
            + "\nPlace the challenge files in --data-dir (default: the repo's parent). "
            "Keep the bundled external/ snapshots in the repo. No data refresh is performed."
        )
    return paths


def setup_environment(args: argparse.Namespace) -> int:
    directory = HERE / ".venv-submission"
    python = environment_python(directory)
    if not python.is_file():
        print(f"Creating isolated environment: {directory}", flush=True)
        venv.EnvBuilder(with_pip=True).create(directory)
    print("Installing pinned submission dependencies...", flush=True)
    subprocess.run(
        [str(python), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(REQUIREMENTS)],
        cwd=HERE, check=True,
    )
    # A fresh interpreter must import the installed packages, on both operating systems.
    command = [str(python), "-u", str(HERE / "main.py"), "--mode", args.mode,
               "--data-dir", str(args.data_dir), "--outputs-dir", str(args.outputs_dir),
               "--seed", str(args.seed), "--skip-setup"]
    if args.reuse_cache:
        command.append("--reuse-cache")
    return subprocess.run(command, cwd=HERE).returncode


def pipeline_environment(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "SCHNEIDER_DATA_DIR": str(args.data_dir),
        "SCHNEIDER_OUTPUT_DIR": str(args.outputs_dir),
        "SCHNEIDER_OFFLINE_DATA": "1",
        "SCHNEIDER_SEED": str(args.seed),
        "PYTHONHASHSEED": str(args.seed),
        "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    return env


def run_stage(label: str, script: str, arguments: list[str], env: dict[str, str]) -> float:
    print(f"\n{label}", flush=True)
    start = time.monotonic()
    subprocess.run([sys.executable, "-u", str(HERE / script), *arguments],
                   cwd=HERE, env=env, check=True)
    return round(time.monotonic() - start, 2)


def create_submission(outputs_dir: Path) -> Path:
    from generate_submission import generate

    frame, issues = generate(outputs_dir)
    if issues:
        raise ValueError("Final CSV not written:\n- " + "\n- ".join(issues))
    stamp = frame.origin_month.max().replace("-", "")
    output = outputs_dir / f"team_03_forecast_{stamp}.csv"
    frame.to_csv(output, index=False, encoding="utf-8", float_format="%.10f")
    print(f"Validated submission: {output} ({len(frame)} rows)", flush=True)
    return output


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_submission(args: argparse.Namespace, inputs: list[Path]) -> Path:
    env = pipeline_environment(args)
    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    stages = {}
    stages["backtest_and_evaluation_seconds"] = run_stage(
        "[1/3] Ingest local data, build features, fit models, backtest, evaluate and select models",
        "run_backtest.py", [] if args.reuse_cache else ["--rerun", "all"], env,
    )
    stages["total_cost_seconds"] = run_stage(
        "[2/3] Calculate both products' total costs and forecast bounds",
        "margin.py", [], env,
    )
    print("\n[3/3] Generate and validate the submission CSV", flush=True)
    output = create_submission(args.outputs_dir)

    from models import CHRONOS_MODEL, CHRONOS_REVISION

    manifest = {
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "seed": args.seed,
        "cache_policy": "reuse existing model caches" if args.reuse_cache else "retrain all model groups",
        "data_policy": "local snapshots only; no market data downloads or API keys",
        "chronos_model": CHRONOS_MODEL,
        "chronos_revision": CHRONOS_REVISION,
        "stage_timings": stages,
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "input_sha256": {str(p): file_hash(p) for p in inputs},
        "code_sha256": {p.name: file_hash(p) for p in sorted(HERE.glob("*.py"))},
        "requirements_sha256": file_hash(REQUIREMENTS),
        "output_sha256": {p.name: file_hash(p) for p in [*sorted(args.outputs_dir.glob("*.parquet")), output]},
    }
    (args.outputs_dir / "submission_run.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(f"Run manifest: {args.outputs_dir / 'submission_run.json'}", flush=True)
    return output


def run_web(args: argparse.Namespace) -> int:
    """Reuse the submission environment and serve already-generated outputs."""
    if args.check_inputs or args.reuse_cache:
        raise ValueError("--check-inputs and --reuse-cache apply to submission mode.")
    python = Path(sys.executable)
    if not args.skip_setup:
        submission_python = environment_python(HERE / ".venv-submission")
        if submission_python.is_file():
            python = submission_python
    command = [
        str(python), "-u", str(HERE / "web-v2" / "serve.py"),
        "--data-dir", str(args.data_dir), "--outputs", str(args.outputs_dir),
        "--port", str(args.port),
    ]
    if not args.no_browser:
        command.append("--open")
    return subprocess.run(command, cwd=HERE, env=pipeline_environment(args)).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("submission", "web"), required=True)
    parser.add_argument("--data-dir", type=Path,
                        default=Path(os.environ.get("SCHNEIDER_DATA_DIR", HERE.parent)))
    parser.add_argument("--outputs-dir", type=Path,
                        default=Path(os.environ.get("SCHNEIDER_OUTPUT_DIR", HERE / "outputs")))
    parser.add_argument("--port", type=int, default=8512, help="Local web app port")
    parser.add_argument("--no-browser", action="store_true", help="Print the web URL without opening a browser")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reuse-cache", action="store_true",
                        help="Explicitly reuse existing model caches instead of retraining all groups")
    parser.add_argument("--skip-setup", action="store_true",
                        help="Use the current Python environment; do not create a venv or install packages")
    parser.add_argument("--check-inputs", action="store_true",
                        help="Check required local files without installing packages or training")
    args = parser.parse_args(argv)
    args.data_dir = args.data_dir.resolve()
    args.outputs_dir = args.outputs_dir.resolve()
    try:
        if args.mode == "web":
            return run_web(args)
        if not (3, 12) <= sys.version_info[:2] <= (3, 13):
            raise ValueError("The pinned submission stack requires Python 3.12 or 3.13.")
        if sys.platform == "darwin" and platform.machine().lower() != "arm64":
            raise ValueError(
                "The pinned PyTorch stack requires native Apple Silicon Python on macOS. "
                "Intel/Rosetta Python is unsupported by current PyTorch wheels; use an "
                "Apple Silicon interpreter or run this pipeline on Windows/Linux."
            )
        if not 0 <= args.seed < 2**32:
            raise ValueError("--seed must be between 0 and 4294967295.")
        inputs = check_inputs(args.data_dir)
        print(f"Verified {len(inputs)} local input files; API-key data refresh is disabled.", flush=True)
        if args.check_inputs:
            return 0
        if not args.skip_setup:
            return setup_environment(args)
        run_submission(args, inputs)
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError, ImportError) as exc:
        print(f"{args.mode.capitalize()} command failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
