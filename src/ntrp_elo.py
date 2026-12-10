"""Online NTRP rating updates driven by pre-match game-difference predictions."""

from collections.abc import Mapping
from math import isfinite
from numbers import Integral


class NTRPMarginElo:
    """Update NTRP-scale ratings from predicted and actual game differences."""

    def __init__(
        self,
        initial_ratings: Mapping[str, float],
        *,
        k_base: float = .45,
        max_rating_change: float = 0.15,
    ) -> None:
        if not initial_ratings:
            raise ValueError("Provide an initial NTRP rating for each player.")
        if not isfinite(k_base) or k_base <= 0:
            raise ValueError("k_base must be a positive finite number.")
        if not isfinite(max_rating_change) or max_rating_change <= 0:
            raise ValueError("max_rating_change must be a positive finite number.")

        self.ratings: dict[str, float] = {}
        for player, rating in initial_ratings.items():
            if not player:
                raise ValueError("Player identifiers cannot be empty.")
            if not isfinite(rating) or not 1.0 <= rating <= 7.0:
                raise ValueError(f"Initial rating for {player!r} must be between 1 and 7.")
            self.ratings[player] = float(rating)

        self.matches_played = {player: 0 for player in self.ratings}
        self.k_base = k_base
        self.max_rating_change = max_rating_change
        self.history: list[dict[str, float | int | str]] = []

    def k_factor(self, matches_played: int) -> float:
        """Return a diminishing update factor in NTRP points."""
        return self.k_base / ((matches_played + 5) ** 0.4)

    def record_match(
        self,
        player1: str,
        player2: str,
        *,
        predicted_game_difference: float,
        games_player1: int,
        games_player2: int,
    ) -> dict[str, float | int | str]:
        """Record a match after prediction and update both players' ratings.

        ``predicted_game_difference`` is the model's pre-match prediction:
        expected games for player1 minus expected games for player2.
        """
        if player1 == player2:
            raise ValueError("A player cannot play against themselves.")
        if player1 not in self.ratings or player2 not in self.ratings:
            raise KeyError("Both players must have initial ratings before the match.")
        if not isfinite(predicted_game_difference):
            raise ValueError("predicted_game_difference must be finite.")
        if (
            isinstance(games_player1, bool)
            or isinstance(games_player2, bool)
            or not isinstance(games_player1, Integral)
            or not isinstance(games_player2, Integral)
            or games_player1 < 0
            or games_player2 < 0
        ):
            raise ValueError("Game counts must be non-negative integers.")

        games_player1 = int(games_player1)
        games_player2 = int(games_player2)
        total_games = games_player1 + games_player2
        if total_games == 0:
            raise ValueError("Match has no games recorded; exclude walkovers.")

        rating1_before = self.ratings[player1]
        rating2_before = self.ratings[player2]
        matches1_before = self.matches_played[player1]
        matches2_before = self.matches_played[player2]
        actual_game_difference = games_player1 - games_player2

        k = (
            self.k_factor(matches1_before) + self.k_factor(matches2_before)
        ) / 2
        normalized_error = (
            actual_game_difference - predicted_game_difference
        ) / total_games
        proposed_change = max(
            -self.max_rating_change,
            min(self.max_rating_change, k * normalized_error),
        )

        # Keep the update zero-sum while ensuring neither rating leaves [1, 7].
        minimum_change = max(1.0 - rating1_before, rating2_before - 7.0)
        maximum_change = min(7.0 - rating1_before, rating2_before - 1.0)
        change = max(minimum_change, min(maximum_change, proposed_change))

        self.ratings[player1] = rating1_before + change
        self.ratings[player2] = rating2_before - change
        self.matches_played[player1] += 1
        self.matches_played[player2] += 1

        result: dict[str, float | int | str] = {
            "player1": player1,
            "player2": player2,
            "predicted_game_difference": float(predicted_game_difference),
            "actual_game_difference": actual_game_difference,
            "rating_change_player1": change,
            "player1_rating_before": rating1_before,
            "player2_rating_before": rating2_before,
            "player1_rating_after": self.ratings[player1],
            "player2_rating_after": self.ratings[player2],
            "player1_matches_before": matches1_before,
            "player2_matches_before": matches2_before,
        }
        self.history.append(result)
        return result
