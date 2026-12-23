"""Tests for options that are shared by several commands."""

import inspect
from dataclasses import dataclass, fields

import pytest

from airsenal.cli._components import build_pipeline
from airsenal.cli._option_groups import (
    OptionGroup,
    PredictionOptions,
    TransferOptions,
    expand_option_groups,
)
from airsenal.cli.optimize import transfers
from airsenal.cli.predict import predict
from airsenal.cli.replay import replay
from airsenal.cli.run import run
from airsenal.optimization.moves import ChipGameweeks
from airsenal.pipeline import PipelineSettings
from airsenal.prediction.points_models import POINTS_MODELS


@pytest.mark.parametrize(
    ("command", "group"),
    [
        (run, PredictionOptions),
        (run, TransferOptions),
        (replay, PredictionOptions),
        (replay, TransferOptions),
        (predict, PredictionOptions),
        (transfers, TransferOptions),
    ],
)
def test_command_has_every_option_in_group(command, group):
    assert {f.name for f in fields(group)} <= set(inspect.signature(command).parameters)


def test_options_are_passed_in_their_group():
    @dataclass(frozen=True, kw_only=True)
    class Group(OptionGroup):
        a: int = 1
        b: int = 2

    received = []

    @expand_option_groups
    def command(*, group: Group, c: int = 3) -> None:
        received.append((group, c))

    command(b=5, c=6)

    assert list(inspect.signature(command).parameters) == ["a", "b", "c"]
    assert received == [(Group(a=1, b=5), 6)]


def test_transfer_options_are_used():
    pipeline = build_pipeline(
        PipelineSettings(),
        transfers=TransferOptions(
            n_free_transfers=3,
            max_hit=4,
            wildcard_gameweek=7,
            squad_optimizer="genetic",
            n_generations=11,
        ),
    )
    assert pipeline.settings.n_free_transfers == 3
    assert pipeline.settings.chips == ChipGameweeks(wildcard=7)
    assert pipeline.constraints.max_total_hit == 4
    assert pipeline.squad_optimizer.config.n_generations == 11


def test_points_components_are_used():
    pipeline = build_pipeline(PipelineSettings(), PredictionOptions(bonus=False))
    assert not pipeline.points_model.points.bonus
    assert pipeline.points_model.points.cards


def test_model_without_components_can_be_used(monkeypatch):
    """Models like this raise an error if given a choice of points components."""

    class OtherModel:
        pass

    monkeypatch.setitem(POINTS_MODELS, "other", OtherModel)
    pipeline = build_pipeline(
        PipelineSettings(), PredictionOptions(points_model="other")
    )
    assert isinstance(pipeline.points_model, OtherModel)
