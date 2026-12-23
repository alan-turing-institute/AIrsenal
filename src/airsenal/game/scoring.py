"""FPL points for goals, assists, clean sheets etc., and squad and transfer rules."""

from airsenal.game.enums import Position

points_for_goal: dict[str, int] = {
    Position.GKP: 10,
    Position.DEF: 6,
    Position.MID: 5,
    Position.FWD: 4,
}

points_for_cs: dict[str, int] = {
    Position.GKP: 4,
    Position.DEF: 4,
    Position.MID: 1,
    Position.FWD: 0,
}

points_for_assist = 3

points_for_yellow_card = -1

points_for_red_card = -3

points_for_own_goal = -2

# We don't predict penalty saves or misses, but they are needed to calculate the
# points a player actually scored.
points_for_penalty_save = 5

points_for_penalty_miss = -2

saves_for_point = 3

def_cons_required: dict[str, int] = {
    Position.GKP: 999,
    Position.DEF: 10,
    Position.MID: 12,
    Position.FWD: 12,
}

points_for_def_cons = 2


def get_appearance_points(minutes: float) -> float:
    """Points for playing, with more for playing at least 60 minutes."""
    app_points = 0.0
    if minutes > 0:
        app_points = 1
        if minutes >= 60:
            app_points += 1
    return app_points


# Match and modelling limits.
MAX_GOALS = 10
MIN_MINUTES_SHORT = 30
MIN_MINUTES_FULL = 60
MAX_MINUTES_MATCH = 90


# Squad and transfer rules.
SQUAD_SIZE = 15
MAX_PLAYERS_PER_CLUB = 3
MAX_FREE_TRANSFERS = 5  # from 2425; a replay of an earlier season still uses 5
POINTS_HIT_COST = 4  # points lost per transfer beyond the free ones


def free_transfers_after(
    n_transfers: int,
    prev_free_transfers: int,
    max_free_transfers: int = MAX_FREE_TRANSFERS,
    rebuilds_squad: bool = False,
) -> int:
    """
    How many free transfers are available the gameweek after making `n_transfers`.

    One is added each gameweek, up to `max_free_transfers`, and there is always at
    least one.

    Args:
        rebuilds_squad: True for a wildcard or free hit, which don't change the number
            of free transfers.
    """
    if rebuilds_squad:
        return prev_free_transfers
    return max(1, min(max_free_transfers, 1 + prev_free_transfers - n_transfers))
