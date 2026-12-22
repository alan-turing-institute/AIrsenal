"""
Splitting a player's actual FPL score into the components that predict it.

This gives each component's expected points something to be scored against. The
components sum to `PlayerScore.points` exactly for every performance in 2425 and
2526, so this also acts as a check on the scoring rules.
"""

from airsenal.db.models import PlayerScore
from airsenal.game.enums import Position
from airsenal.game.scoring import (
    MIN_MINUTES_FULL,
    def_cons_required,
    get_appearance_points,
    points_for_assist,
    points_for_cs,
    points_for_def_cons,
    points_for_goal,
    points_for_own_goal,
    points_for_penalty_miss,
    points_for_penalty_save,
    points_for_red_card,
    points_for_yellow_card,
    saves_for_point,
)

# Points from own goals and from saved or missed penalties, which no component
# predicts. They are about 0.5% of all points awarded, and are reported separately
# rather than attributed to another component.
RESIDUAL = "residual"


def actual_component_points(score: PlayerScore, position: str) -> dict[str, float]:
    """
    The points a player actually earned from each component in one performance.

    Keyed by the same names the components use, plus `RESIDUAL`. Sums to
    `score.points`.

    Raises:
        ValueError: For a position AIrsenal does not model
    """
    if position not in points_for_goal:
        msg = f"{position} is not a position with scoring rules"
        raise ValueError(msg)
    minutes = score.minutes
    is_defensive = position in (Position.GKP, Position.DEF)
    components = {
        "appearance": get_appearance_points(minutes),
        "attacking": float(
            points_for_goal[position] * (score.goals or 0)
            + points_for_assist * (score.assists or 0)
        ),
        "defending": float(
            (
                points_for_cs[position]
                if score.clean_sheets and minutes >= MIN_MINUTES_FULL
                else 0
            )
            - ((score.conceded or 0) // 2 if is_defensive else 0)
        ),
        "bonus": float(score.bonus or 0),
        "cards": float(
            points_for_yellow_card * (score.yellow_cards or 0)
            + points_for_red_card * (score.red_cards or 0)
        ),
        "saves": float(
            (score.saves or 0) // saves_for_point if position == Position.GKP else 0
        ),
        RESIDUAL: float(
            points_for_own_goal * (score.own_goals or 0)
            + points_for_penalty_save * (score.penalties_saved or 0)
            + points_for_penalty_miss * (score.penalties_missed or 0)
        ),
    }
    # Defensive contribution points were introduced in 25/26. Performances from
    # earlier seasons have no def_con entry, rather than one worth zero.
    if score.defensive_contribution is not None:
        components["def_con"] = float(
            points_for_def_cons
            if score.defensive_contribution >= def_cons_required[position]
            else 0
        )
    return components
