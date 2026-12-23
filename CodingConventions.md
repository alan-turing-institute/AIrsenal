# Code conventions for AIrsenal

These are guidelines rather than strict rules, but following them keeps the code
consistent. Additions and corrections are welcome.

## Git branches

The `alan-turing-institute/AIrsenal` repo has two long-running branches. `main` is always
functional and is where new users should start. `develop` should also be functional, but
merging a new feature could break it briefly.

Branch off `develop` and open pull requests against `develop`. Name branches
`feature/<github_issue_number>-<brief-description>` or
`bugfix/<github_issue_number>-<brief-description>`, so there should be an issue for each
one.

## Developer dependencies

Everything needed to develop but not to run AIrsenal is in the `dev` dependency group,
which `uv sync` installs by default:
```
uv sync
```

## Code style, formatting, code quality

We follow [PEP-8][link_pep8] for class, function and variable names, and
[Google style][link_google_docstrings] for docstrings.

Most docstrings should be one line. Add an `Args:` or `Returns:` section only for
what isn't clear from the name, type hint and default, such as units (`budget` is in
tenths of a million), values with a special meaning (`None` means bench boost), side
effects, or the exceptions raised. Leave out anything that only repeats the signature,
as it is easily forgotten when the code changes.

We use type hints, and [ty](https://docs.astral.sh/ty/) checks `src/airsenal` and `tools`
(`uv run ty check`). If it can't handle an untyped third-party library (deap, bpl,
numpyro) or dynamic code, ignore the error on that line with `# ty: ignore[rule-name]`,
rather than changing the configuration. Ignores that are no longer needed are errors
(`unused-ignore-comment`).

For formatting and linting we use [ruff](https://docs.astral.sh/ruff/), which covers
formatting, import sorting and linting in one tool:
```
ruff check --fix .  # Linting with automatic fixes
ruff format .       # Code formatting
```

[pre-commit](https://pre-commit.com/) runs formatting, linting, type checking and the
package layering checks on every commit, and on every file in CI:
```
pre-commit install
pre-commit run --all-files
```

## Where to put the code

The package is in `src/airsenal`. Its subdirectories form a one-way dependency chain,
with the most general at the bottom:

```
cli            command definitions and argument parsing
pipeline       orchestration: `run` and `replay`
apply          the only code that writes to the real FPL entry
optimization   the transfer search and the whole-squad builder
export         writing data back out
ingest         filling the database from packaged data and the FPL API
reporting      rendering results: tables, plots, Discord posts
entry          the state of the user's own FPL entry: bank, chips, transfer history
squad          the Squad class, and the rules a squad has to follow
prediction     the models, and predicting points with them
db             the tables, the queries and the session
remote         everything that uses the internet
core           general utilities: logging, caching, the console, date parsing
game           the rules of FPL
```

A module can import from the packages below it, but never from those above. This is
checked by the first import-linter contract in `pyproject.toml`, and new packages must be
added to it. The pre-commit hook runs the check, but also run `uv run lint-imports`
yourself after moving code between packages, as an import in the wrong direction still
works at runtime.

To decide where new code goes, ask:

1. **Is it part of the rules of Fantasy Premier League?** For example, what a goal is
   worth, what the positions are, how season strings work, or what other data sources
   call a club. That goes in `game/`, which can't import other airsenal packages or
   third-party libraries. If it needs a logger or a dataframe, it doesn't belong there.
2. **Is it generic Python code with no airsenal imports?** That goes in `core/`.
3. **Otherwise**, put it in the package from the list above whose job it is. If it seems
   to belong to two packages, put it in the lower one, or split it into two functions.

Prefer adding a module to an existing package over creating a new subdirectory with one
file in it.

`src/airsenal/data` has the historical CSV and JSON files used to fill the database. Get
their paths with `airsenal.core.data_files.data_file()` rather than from `__file__`, which
breaks if the module is moved.

`tests/` is outside the package, and mostly has the same layout. When adding
functionality, add a test, and run all the tests to check nothing else broke:
`uv run pytest tests`.

`notebooks/` has Jupyter notebooks used to develop, test or demonstrate bits of
AIrsenal, and can be a good place to start experimenting. `tests/test_notebooks.py`
checks that their imports still work. `tools/` has one-off development scripts that are
not part of the package; install their dependencies with the `tools` extra. They are
type-checked along with the package.

For more on the dependency chain and what each file is for, see
[docs/architecture.md](docs/architecture.md). For the database schema and how points
predictions are calculated, see [docs/how-it-works.md](docs/how-it-works.md). For adding
your own model or algorithm, see [docs/adding-a-model.md](docs/adding-a-model.md).

## Order of function arguments

Many AIrsenal functions take a lot of arguments. Order them in these four groups:
what the function is about, which run of the model it refers to, when, and what it
connects to. Anything not listed goes first.

**What it is about**

* *player_id* (the player_id in the database for that player) or *player* (an instance of the Player class)
* *position* (`Position` from `game/enums.py`; `"all"` is still a plain string where a position filter accepts one)
* *team* (str, 3-letter identifier for team, e.g. "ARS, MUN", or "all")

**Which run**

* *tag* (str, a unique identifier for a set of entries (e.g. points predictions) in the database)

**When**

* *gameweek* (int - one gameweek), or *gameweeks* (list of ints). A count is *n_gameweeks*. `tests/test_naming_conventions.py` enforces those three names, and that a parameter called `gameweek` is not a list.
* Always write out "gameweek" in full, not `gw` or `week`, including in longer names such as `gameweek_start`, `gameweek_end`, `root_gameweek` and `bench_boost_gameweek`. The same test checks this for every name defined in the package, including database columns, as the other checks (such as the argument order below) only look for `gameweek`.
* *season* (str, e.g. "2122" for the 2021/2022 season, often has a default value "CURRENT_SEASON")

**What it connects to**

* *fpl_team_id* (str, the ID of the squad in the FPL API - can be seen on the FPL website by looking at the URL after clicking on "View gameweek history").
* *fetcher* (instance of FPLDataFetcher - usually defaulting to None and resolved with `get_fetcher()` from `remote/fpl_api.py`)
* *dbsession* (database session - usually defaulting to None and resolved with `dbsession = get_session(dbsession)` from `db/session.py`)

and *verbose* (boolean, if True, print out extra information) last of all.

`tests/test_argument_order.py` enforces this for every function in the package,
with no exemptions.

`tag` is before `gameweek` and `season` because it is usually required, whereas `season`
usually defaults to `CURRENT_SEASON`, and required arguments can't come after optional
ones.

If this order puts an optional argument (`position`, `tag`, `gameweek`) before a
required one, make the arguments from that point on keyword-only with `*`, rather than
reordering them or adding a default. For example, `def get_predicted_points(gameweeks,
*, position="all", team="all", tag, season=CURRENT_SEASON, dbsession=None)`.

[link_google_docstrings]: https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings
[link_pep8]: https://www.python.org/dev/peps/pep-0008/
