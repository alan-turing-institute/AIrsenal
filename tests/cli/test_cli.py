import pytest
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
    assert "--all-transactions" in result.stdout
    assert "--yes" in result.stdout


def test_db_clean_aborts_without_confirmation():
    """A bare 'db clean' asks first, and declining deletes nothing."""
    result = runner.invoke(app, ["db", "clean"], input="n\n")

    assert result.exit_code != 0


def test_db_clean_keeps_the_default_team_by_default(monkeypatch):
    """Without --all-transactions, the configured team is protected."""
    called = {}

    def fake_clean(keep_team_id=None, dbsession=None):
        called["keep_team_id"] = keep_team_id
        return {"player_prediction": 0, "transfer_suggestion": 0, "transaction": 0}

    monkeypatch.setattr("airsenal.cli.db.clean_generated_data", fake_clean)
    monkeypatch.setattr("airsenal.cli.db.env.FPL_TEAM_ID", 42)

    result = runner.invoke(app, ["db", "clean", "--yes"])

    assert result.exit_code == 0
    assert called == {"keep_team_id": 42}


def test_db_clean_all_transactions_deletes_every_team(monkeypatch):
    """--all-transactions passes keep_team_id=None, so nothing is protected."""
    called = {}

    def fake_clean(keep_team_id="unset", dbsession=None):
        called["keep_team_id"] = keep_team_id
        return {"player_prediction": 0, "transfer_suggestion": 0, "transaction": 0}

    monkeypatch.setattr("airsenal.cli.db.clean_generated_data", fake_clean)
    monkeypatch.setattr("airsenal.cli.db.env.FPL_TEAM_ID", 42)

    result = runner.invoke(app, ["db", "clean", "--all-transactions", "--yes"])

    assert result.exit_code == 0
    assert called == {"keep_team_id": None}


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
        ],
    )
    def test_option_is_offered(self, command, option):
        result = runner.invoke(app, [*command, "--help"])
        assert result.exit_code == 0
        assert option in _flatten(result.stdout)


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
