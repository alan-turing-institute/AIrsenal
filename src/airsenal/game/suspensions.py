"""When yellow cards lead to a suspension."""

# (yellow cards, the last gameweek to get them by) for each suspension
YELLOW_CARD_SUSPENSIONS = ((5, 19), (10, 32))


def one_yellow_from_suspension(n_yellow_cards: int, gameweek: int) -> bool:
    """Whether a yellow card in `gameweek` would lead to a suspension."""
    return any(
        n_yellow_cards == limit - 1 and gameweek <= last_gameweek
        for limit, last_gameweek in YELLOW_CARD_SUSPENSIONS
    )
