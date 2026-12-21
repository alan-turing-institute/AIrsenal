import pytest
from typer.testing import CliRunner

from airsenal.cli.main import app

# Rich wraps help output to the terminal width, and a long option name wraps
# mid-word - so ask for a terminal wide enough that a flag stays one token.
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
    """The model tables reach the user through these options."""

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
    Every boolean option reads as the thing it turns on.

    Typer derives `--no-X` from the parameter name, so a parameter named for the
    negative produces `--no-bonus --no-no-bonus`. The parameter has to be the
    positive.
    """

    @pytest.mark.parametrize("command", ALL_COMMANDS, ids=" ".join)
    def test_no_option_is_a_double_negative(self, command):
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
    def test_the_positive_and_its_negation_are_both_offered(self, command, positive):
        result = runner.invoke(app, [*command, "--help"])
        text = _flatten(result.stdout)
        assert positive in text
        assert f"--no-{positive.removeprefix('--')}" in text

    def test_apply_asks_before_acting_unless_told_not_to(self):
        """The flag that skips the prompt is `--yes`, and it reads that way."""
        text = _flatten(runner.invoke(app, ["apply", "transfers", "--help"]).stdout)
        assert "--yes" in text
        assert "--confirm" not in text

    def test_an_unattended_run_can_apply_without_a_prompt(self):
        """`run --apply-transfers` must be skippable, or an unattended run hangs."""
        text = _flatten(runner.invoke(app, ["run", "--help"]).stdout)
        assert "--apply-transfers" in text
        assert "--yes" in text

    def test_the_internal_persistence_mode_is_not_offered(self):
        """`--is-replay` is how `replay` stores suggestions, not a user choice."""
        for command in (["optimize", "transfers"], ["optimize", "squad"]):
            text = _flatten(runner.invoke(app, [*command, "--help"]).stdout)
            assert "--is-replay" not in text


class TestUserFacingSettings:
    """Settings a user chooses between each have a flag."""

    @pytest.mark.parametrize(
        ("command", "option"),
        [
            # "re-optimise without re-fetching"
            (["run"], "--no-refresh-database"),
            # the mode that exists for an unattended run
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
    """Rich wraps help output, so join it back up before searching for a flag."""
    return " ".join(text.split())
