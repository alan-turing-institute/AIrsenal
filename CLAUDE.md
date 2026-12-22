# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is AIrsenal

AIrsenal is a machine learning package for optimizing Fantasy Premier League (FPL) team
selection and transfer decisions. It uses statistical models to predict player/team
performance, a tree search over each gameweek's transfers to optimize them, and a DEAP
genetic algorithm for initial whole-squad selection — all under FPL constraints (budget,
squad size, position limits, chips, etc.).

## Read these first

The durable documentation is in the repository, written for anyone working here rather
than for an agent. Prefer it to anything restated below:

- **[docs/where-to-look.md](docs/where-to-look.md)** — where to start from a command, a
  task, a log line or a failing guardrail test.
- **[docs/architecture.md](docs/architecture.md)** — where code goes: the package
  chain, what each package owns, which contracts enforce it, and a file-by-file map.
- **[docs/adding-a-model.md](docs/adding-a-model.md)** — the eight pluggable component
  kinds, a worked example of adding one, and how to find out whether it is any better.
- **[docs/how-it-works.md](docs/how-it-works.md)** — the database schema and how points
  predictions are built.
- **[docs/xg-models.md](docs/xg-models.md)** — where every number in the two default
  models came from, and which ideas measured worse. Read it before changing one of
  them: most of the obvious improvements have been tried and rejected.
- **[CodingConventions.md](CodingConventions.md)** — branch naming, names, argument order,
  docstring style.

## Commands

Always run Python with `uv run` or inside the virtual environment (`source .venv/bin/activate`).

**Install (including dev tools):**
```bash
uv sync
```

**Run tests:**
```bash
uv run pytest tests
# Single test file:
uv run pytest tests/db/test_queries.py
# Single test:
uv run pytest tests/db/test_queries.py::test_function_name
```

Offline is enforced (`--disable-socket`), and `slow` and `live` tests are deselected by
default. Coverage has a floor: see `[tool.coverage.report]` in `pyproject.toml`.

**Lint and format:**
```bash
uv run ruff check --fix .
uv run ruff format .
```

**Type checking:**
```bash
uv run ty check
```

**Check the package layering:**
```bash
uv run lint-imports
```

All of these also run as pre-commit hooks, so this is mostly for running them directly.
`ty` checks `src/airsenal` and `tools`; `lint-imports` always checks the whole package.

**Pre-commit hooks:**
```bash
pre-commit install
pre-commit run --all-files
```

**Run the full pipeline (typical usage):**
```bash
uv run airsenal run
```

## Data flow

1. **Database init** (`ingest/init_db.py`) — loads historical season data from
   `src/airsenal/data/` into a local SQLite database
2. **Database update** (`ingest/update.py`) — fetches current-season fixtures, results,
   and player attributes from the FPL API via `curl_cffi`
3. **Prediction** (`prediction/predict.py`) — fits the points model (by default a team,
   player and minutes model plus point components) and predicts points; writes to the
   `PlayerPrediction` table
4. **Optimization** (`optimization/run_transfers.py`) — searches for optimal transfers;
   writes to `TransferSuggestion` table
5. **Apply** (`apply/transfers.py`, `apply/lineup.py`) — optionally posts transfers and
   lineup to the FPL API

`airsenal run` is the top-level orchestrator for steps 1-5.

## Rules for working here

**Never run `airsenal apply`, `make_transfers` or `set_lineup` while testing changes.**
They write irreversibly to the real AIrsenal FPL entry. Use `--dry-run`, which builds the
payload and posts nothing, or assert on what `build_transfer_payload` returns.

**Prediction is single-threaded by design.** Don't add multi-threading or multiprocessing
to `prediction/predict.py`, or to any code that calls a jax-based model: jax deadlocks under
multi-threading. Prediction is fast enough without it.

**The transfer search must fork,** and can only fork before jax has been initialised — see
`core/concurrency.py`.

**Adding a model should only need a new class and a line in a table.** If it seems to
need changes anywhere else, fix the design rather than adding a special case. See
[docs/adding-a-model.md](docs/adding-a-model.md).

## Conventions worth knowing before you edit

Full versions in [CodingConventions.md](CodingConventions.md). The machine-checked ones:

- **Positions and chips:** use the `Position` and `Chip` enums from `game/enums.py`, not
  bare strings (`"all"` is still a plain string where a position filter accepts it).
  Enforced by `tests/test_naming_conventions.py`.
- **Gameweek naming:** `gameweek`, `gameweeks`, `n_gameweeks`, and the word is
  always written out - `gameweek_start`, `bench_boost_gameweek`, never `gw` or
  `week`. Same test, over every name a module introduces.
- **Counts:** `n_` and what is counted, in the plural (`n_transfers`, `--n-threads`),
  never `num_`. Same test.
- **Argument order:** four groups — what it is about (`player_id`/`player`, `position`,
  `team`), which run (`tag`), when (`gameweek`, `season`), what it connects to
  (`fpl_team_id`, `fetcher`, `dbsession`), then `verbose`. Anything unlisted goes first.
  `tests/test_argument_order.py` enforces it for every function, with no exemptions.
  Where an optional argument ranks above a required one, the tail is keyword-only from
  that point rather than reordered.
- **Notebook imports** must resolve against the package: `tests/test_notebooks.py`.
- **Docstrings:** [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings),
  usually one line, and the first line is a summary and only that. An
  `Args:`/`Returns:`/`Raises:` section is for what the signature does not already say — a
  unit, a sentinel value's meaning, a side effect — not a restatement of it.
- Document what the code does now. Rationale belongs in a docstring only when it
  constrains future work; why the code changed belongs in the commit message.
- **Season strings:** `"2122"` for the 2021/22 season.
- **Branch naming:** `feature/<issue>-<description>` or `bugfix/<issue>-<description>`,
  from `develop`, and pull requests merge into `develop`.
