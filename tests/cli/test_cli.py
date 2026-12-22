from importlib import import_module

import pytest
import typer
from typer.testing import CliRunner

from airsenal.cli.main import app

# Use a wide terminal, so that Rich doesn't split long option names over two lines in
# the help output.
runner = CliRunner(env={"COLUMNS": "200"})


def test_run_help():
    runner = CliRunner()

    result = runner.invoke(app, ["run", "--help"])

    assert result.exit_code == 0
    assert "Run the full AIrsenal pipeline." in result.stdout
    assert "--n-gameweeks" in result.stdout


def test_db_help():
    runner = CliRunner()

    result = runner.invoke(app, ["db", "--help"])

    assert result.exit_code == 0
    assert "create" in result.stdout
    assert "update" in result.stdout


def test_db_clean_help():
    result = runner.invoke(app, ["db", "clean", "--help"])

    assert result.exit_code == 0
    assert "--all" in result.stdout
    assert "--my-transactions" in result.stdout
    assert "--yes" in result.stdout


@pytest.fixture
def clean_calls(monkeypatch):
    """Record what 'db clean' would delete for team 42, without deleting anything."""
    calls = []

    def fake_clean_generated_data(keep_team_id=None):
        calls.append(("generated data", keep_team_id))
        return {"player_prediction": 3, "transfer_suggestion": 2, "transaction": 1}

    monkeypatch.setattr(
        "airsenal.cli.db.clean_generated_data", fake_clean_generated_data
    )
    monkeypatch.setattr(
        "airsenal.cli.db.clean_database", lambda: calls.append("everything")
    )
    monkeypatch.setattr("airsenal.cli.db.env.FPL_TEAM_ID", 42)
    return calls


@pytest.mark.parametrize(
    ("options", "expected", "message"),
    [
        ([], ("generated data", 42), "Deleted 1 rows from transaction."),
        (
            ["--my-transactions"],
            ("generated data", None),
            "Deleted 1 rows from transaction.",
        ),
        (["--all"], "everything", "Use 'airsenal db create' to fill the database"),
        (
            ["--all", "--my-transactions"],
            "everything",
            "Use 'airsenal db create' to fill the database",
        ),
    ],
)
def test_db_clean_options(clean_calls, options, expected, message):
    """The default team's transactions are kept unless an option deletes them."""
    result = runner.invoke(app, ["db", "clean", "--yes", *options])

    assert result.exit_code == 0
    assert clean_calls == [expected]
    assert message in _flatten(result.stdout)


def test_db_clean_without_a_default_team(clean_calls, monkeypatch):
    """There is no team to keep, so every transaction is deleted."""
    monkeypatch.setattr("airsenal.cli.db.env.FPL_TEAM_ID", None)

    result = runner.invoke(app, ["db", "clean"], input="y\n")

    prompt = "all predictions, transfer suggestions, and every transaction. Continue?"
    assert prompt in _flatten(result.stdout)
    assert clean_calls == [("generated data", None)]


@pytest.mark.parametrize(
    ("options", "prompt"),
    [
        ([], "suggestions, and the transactions of every team but 42. Continue?"),
        (["--my-transactions"], "suggestions, and every transaction. Continue?"),
        (["--all"], "everything in the database, including the FPL data. Continue?"),
    ],
)
def test_db_clean_asks_for_confirmation(clean_calls, options, prompt):
    declined = runner.invoke(app, ["db", "clean", *options], input="n\n")

    assert prompt in _flatten(declined.stdout)
    assert declined.exit_code != 0
    assert clean_calls == []

    accepted = runner.invoke(app, ["db", "clean", *options], input="y\n")

    assert accepted.exit_code == 0
    assert len(clean_calls) == 1


def test_predict_help():
    runner = CliRunner()

    result = runner.invoke(app, ["predict", "--help"])

    assert result.exit_code == 0
    assert "Predict player scores for a gameweek range." in result.stdout
    assert "--team-model" in result.stdout


def test_optimize_help():
    runner = CliRunner()

    result = runner.invoke(app, ["optimize", "--help"])

    assert result.exit_code == 0
    assert "transfers" in result.stdout
    assert "squad" in result.stdout


def test_env_help():
    runner = CliRunner()

    result = runner.invoke(app, ["env", "--help"])

    assert result.exit_code == 0
    assert "delete" in result.stdout
    assert "names" in result.stdout


def test_apply_help():
    runner = CliRunner()

    result = runner.invoke(app, ["apply", "--help"])

    assert result.exit_code == 0
    assert "transfers" in result.stdout
    assert "lineup" in result.stdout


def test_dump_help():
    runner = CliRunner()

    result = runner.invoke(app, ["dump", "--help"])

    assert result.exit_code == 0
    assert "transfermarkt" in result.stdout
    assert "attributes" in result.stdout


def test_replay_help():
    runner = CliRunner()

    result = runner.invoke(app, ["replay", "--help"])

    assert result.exit_code == 0
    assert "Replay a historical FPL season." in result.stdout
    assert "--resume" in result.stdout


def test_plot_help():
    runner = CliRunner()

    result = runner.invoke(app, ["plot", "--help"])

    assert result.exit_code == 0
    assert "Plot a mini-league metric by gameweek." in result.stdout


class TestModelSelection:
    """Models and optimizers can be chosen with these options."""

    @pytest.mark.parametrize(
        ("command", "option"),
        [
            (["predict"], "--player-model"),
            (["predict"], "--team-model"),
            (["predict"], "--epsilon"),
            (["run"], "--player-model"),
            (["run"], "--team-model"),
            (["run"], "--epsilon"),
            (["replay"], "--player-model"),
            (["replay"], "--team-model"),
            (["replay"], "--epsilon"),
            (["optimize", "squad"], "--num-generations"),
            (["optimize", "squad"], "--population-size"),
            (["optimize", "transfers"], "--save-plans"),
            (["optimize", "transfers"], "--num-iterations"),
        ],
    )
    def test_option_is_offered(self, command, option):
        result = runner.invoke(app, [*command, "--help"])
        assert result.exit_code == 0
        assert option in _flatten(result.stdout)


ALL_COMMANDS = [
    ["run"],
    ["predict"],
    ["replay"],
    ["plot"],
    ["db", "create"],
    ["db", "update"],
    ["db", "check"],
    ["db", "clean"],
    ["optimize", "transfers"],
    ["optimize", "squad"],
    ["apply", "transfers"],
    ["apply", "lineup"],
    ["env", "get"],
    ["env", "set"],
    ["env", "names"],
    ["dump", "transfermarkt"],
]


class TestFlagSpelling:
    """
    Boolean options are named after what they turn on.

    Typer adds `--no-X` for each parameter, so a parameter called `no_bonus` would give
    `--no-bonus` and `--no-no-bonus`.
    """

    @pytest.mark.parametrize("command", ALL_COMMANDS, ids=" ".join)
    def test_no_double_negative_options(self, command):
        result = runner.invoke(app, [*command, "--help"])
        assert result.exit_code == 0
        assert "no-no-" not in _flatten(result.stdout)

    @pytest.mark.parametrize(
        ("command", "positive"),
        [
            (["predict"], "--bonus"),
            (["predict"], "--cards"),
            (["predict"], "--saves"),
            (["predict"], "--def-con"),
            (["run"], "--current-season"),
            (["run"], "--subs"),
            (["optimize", "squad"], "--subs"),
            (["optimize", "transfers"], "--subs"),
        ],
    )
    def test_positive_and_negative_options_are_offered(self, command, positive):
        result = runner.invoke(app, [*command, "--help"])
        text = _flatten(result.stdout)
        assert positive in text
        assert f"--no-{positive.removeprefix('--')}" in text

    def test_apply_asks_for_confirmation_by_default(self):
        """The confirmation can only be skipped with `--yes`."""
        text = _flatten(runner.invoke(app, ["apply", "transfers", "--help"]).stdout)
        assert "--yes" in text
        assert "--confirm" not in text

    def test_run_can_apply_transfers_without_prompt(self):
        """Otherwise `run --apply-transfers` would wait for an answer forever."""
        text = _flatten(runner.invoke(app, ["run", "--help"]).stdout)
        assert "--apply-transfers" in text
        assert "--yes" in text

    def test_is_replay_is_not_an_option(self):
        """`is_replay` is only used internally by `replay`."""
        for command in (["optimize", "transfers"], ["optimize", "squad"]):
            text = _flatten(runner.invoke(app, [*command, "--help"]).stdout)
            assert "--is-replay" not in text


class TestUserFacingSettings:
    """There are flags for settings that users may want to change."""

    @pytest.mark.parametrize(
        ("command", "option"),
        [
            # run again without updating the database
            (["run"], "--no-refresh-database"),
            # used for automated runs
            (["run"], "--on-stale"),
            (["run"], "--gameweek-start"),
            (["predict"], "--no-def-con"),
            (["replay"], "--wildcard-gameweek"),
            (["run"], "--each-chip-once"),
            (["optimize", "transfers"], "--each-chip-once"),
            (["replay"], "--each-chip-once"),
        ],
    )
    def test_option_is_offered(self, command, option):
        result = runner.invoke(app, [*command, "--help"])
        assert result.exit_code == 0
        assert option in _flatten(result.stdout)


@pytest.mark.parametrize(
    ("module", "command"),
    [
        ("optimize", ["optimize", "transfers"]),
        ("run", ["run"]),
        ("replay", ["replay", "--season", "2425"]),
    ],
)
def test_each_chip_once_is_passed_to_pipeline(monkeypatch, module, command):
    """It is off by default, so a chip can be played in both halves of the season."""
    built = []

    def pipeline(**components):
        built.append(components["constraints"])
        raise typer.Exit

    monkeypatch.setattr(
        import_module(f"airsenal.cli.{module}"), "AIrsenalPipeline", pipeline
    )
    runner.invoke(app, command)
    runner.invoke(app, [*command, "--each-chip-once"])

    assert [constraints.each_chip_once for constraints in built] == [False, True]


def test_env_names_prints_one_key_per_line():
    """One key per line, not a Python list repr."""
    result = runner.invoke(app, ["env", "names"])
    assert result.exit_code == 0
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert "FPL_TEAM_ID" in lines
    assert all("[" not in line for line in lines)


def _flatten(text: str) -> str:
    """Join up the lines of the help output, as Rich wraps it."""
    return " ".join(text.split())
