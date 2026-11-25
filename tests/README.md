# Tests and GitHub Actions

Run commands from the repository root (`benchmark/`). These tests use synthetic,
in-memory data. They need no Schneider workbooks, API keys, generated outputs,
network requests, Torch, or Chronos downloads.

## Run locally

Activate your virtual environment, then run:

```bash
python -m pip install -r requirements-test.txt
python -m pytest tests -v
python -m ruff check .
python -m ruff check tests --select E4,E7,E9,F,I
python -m ruff format --check tests
```

On Windows you can replace `python` with `.venv\Scripts\python.exe` without
activating the environment. `requirements-test.txt` intentionally installs just
the dependencies this suite imports, rather than the full model-training stack.
Pytest and Ruff are pinned so local and CI checks use the same tool versions;
the scientific dependencies use bounded ranges rather than a full lockfile.

## What is covered

- Monthly and quarterly targets for all three horizons, including missing future
  observations and the final months where outcomes are unknown.
- Publication lags and protection against future information changing past features.
- Per-material held-out windows and validation/test assignment by delivery month,
  including the exact cutoff and deliveries crossing into a new year.
- Scoring on matching naive/model forecasts, price-space percentage error, skill,
  direction, and interval coverage.
- Diebold-Mariano safeguards for too few observations or identical losses.
- Submission launcher preflight, Windows/macOS venv paths, isolated dependency
  setup/relaunch, fresh-versus-cached training policy, stage order, offline data
  enforcement, failure propagation, and provenance manifest generation.

These are unit tests of feature engineering, evaluation, and pipeline control.
They do not validate model accuracy, workbook ingestion, the UI, or the entire
training pipeline. The submission-platform CI jobs additionally install and
import the pinned training stack on Windows and Apple Silicon macOS, without
accessing licensed data or running full training.

## Enable GitHub Actions

The workflow is already in `.github/workflows/ci.yml`. Commit and push that file,
`pyproject.toml`, `requirements-test.txt`, and `tests/` to GitHub. The workflow path
is relative to the Git repository root, not its parent `Data/` directory.

GitHub runs it on pushes and pull requests. You can also open **Actions → Python
CI → Run workflow** after the workflow is on the default branch. The independent
jobs run unit tests on Python 3.11 and 3.13 and run lint/format checks on Python
3.11. Failed assertions and nonzero Ruff exits fail their jobs; lint annotations
are shown on GitHub. No repository secrets are required.

To require these checks before merging, open **Settings → Rules → Rulesets**,
create or edit a rule for your default branch, enable required status checks,
and select both Python test jobs and **Ruff lint and formatting** after the first
workflow run. Enforce pull requests in the same rule if desired. Repository admin
access is needed for that setting.

## Lint versus formatting versus tests

Pytest executes code and checks behavior. Ruff is the linter: `ruff check` finds
code issues; `ruff format --check` checks layout without modifying files. A
separate Flake8 job is unnecessary for this setup.

The current application predates Ruff. The repository-wide configuration initially
enforces E9, F63, F7, and F82 (syntax errors, invalid control flow, and undefined
names), excluding the historical `v1_archive/`. New tests additionally use the
standard E4/E7/E9/F rules and import sorting. Formatting currently covers `tests/`
only; this workflow does not claim that all existing application code is formatted.

To fix test formatting locally:

```bash
python -m ruff check tests --select E4,E7,E9,F,I --fix
python -m ruff format tests
```

To adopt stricter checks across the application later, change `select` in
`pyproject.toml` to `["E4", "E7", "E9", "F", "I"]`, address the findings, format
the application, and change the workflow's format step to
`python -m ruff format --check .`. Review those application-wide changes separately.

Reference: [GitHub's Python CI guide](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)
and [Ruff's integrations guide](https://docs.astral.sh/ruff/integrations/).
