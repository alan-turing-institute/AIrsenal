"""Points for playing in a match."""

from sqlalchemy.orm import Session

from airsenal.game.scoring import get_appearance_points
from airsenal.prediction.protocols import ComponentRequest


class AppearanceComponent:
    """One point for playing, and a second for playing 60 minutes or more."""

    name = "appearance"

    def fit(
        self,
        gameweek: int,  # noqa: ARG002
        season: str,  # noqa: ARG002
        dbsession: Session,  # noqa: ARG002
    ) -> "AppearanceComponent":
        """Nothing to fit: appearance points depend only on minutes played."""
        return self

    def expected_points(self, request: ComponentRequest) -> float:
        return get_appearance_points(request.minutes)
