from pathlib import Path

import pandas as pd

from src.ntrp_elo import NTRPMarginElo


root = Path(__file__).resolve().parents[1]
input_path = root / "data" / "raw" / "SinglesResults_DaytonJan2024.xlsx"
output_path = root / "data" / "processed" / "singles_elo_replay.csv"
final_path = root / "data" / "processed" / "singles_elo_final_ratings.csv"

df = pd.read_excel(input_path)

required = [
    "Date",
    "Player name",
    "Player before rating",
    "Opponent 1 name",
    "Opponent 1 before rating",
    "Player games won",
    "Player games lost",
    "Player new rating",
]
missing = set(required) - set(df.columns)
if missing:
    raise ValueError(f"Workbook is missing columns: {sorted(missing)}")

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
for column in [
    "Player before rating",
    "Opponent 1 before rating",
    "Player games won",
    "Player games lost",
    "Player new rating",
]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(
    subset=[
        "Date",
        "Player name",
        "Opponent 1 name",
        "Player before rating",
        "Opponent 1 before rating",
        "Player games won",
        "Player games lost",
    ]
).copy()

# Collect each player's pre-match rating observations from both sides of a match.
player_ratings = df[
    ["Date", "Player name", "Player before rating"]
].rename(
    columns={
        "Player name": "player",
        "Player before rating": "rating",
    }
)
opponent_ratings = df[
    ["Date", "Opponent 1 name", "Opponent 1 before rating"]
].rename(
    columns={
        "Opponent 1 name": "player",
        "Opponent 1 before rating": "rating",
    }
)

rating_observations = pd.concat(
    [player_ratings, opponent_ratings],
    ignore_index=True,
)
rating_observations["player"] = (
    rating_observations["player"].astype(str).str.strip()
)
rating_observations = rating_observations.sort_values(
    "Date",
    kind="mergesort",
)

first_rating_dates = (
    rating_observations.drop_duplicates("player", keep="first")
    .set_index("player")["Date"]
)
initial_rating_series = (
    rating_observations.drop_duplicates("player", keep="first")
    .set_index("player")["rating"]
)
initial_ratings: dict[str, float] = {
    str(player).strip(): float(rating)
    for player, rating in initial_rating_series.items()
}

# Uses the k_base default configured in src/ntrp_elo.py.
elo = NTRPMarginElo(initial_ratings)
seen_matches = set()
player_order: dict[str, int] = {}
duplicates_skipped = 0

for _, row in df.sort_values("Date", kind="mergesort").iterrows():
    player1 = str(row["Player name"]).strip()
    player2 = str(row["Opponent 1 name"]).strip()
    games1 = int(row["Player games won"])
    games2 = int(row["Player games lost"])

    # Normalize orientation so mirrored records of the same score share a key.
    match_key = (
        row["Date"],
        tuple(sorted((player1, player2))),
        tuple(sorted((games1, games2))),
    )
    if match_key in seen_matches:
        duplicates_skipped += 1
        continue
    seen_matches.add(match_key)

    # Keep players in the order they first appear in chronological matches.
    for player in (player1, player2):
        if player not in player_order:
            player_order[player] = len(player_order)

    match_record = elo.record_match(
        player1,
        player2,
        predicted_game_difference=0.0,  # Replace with the model's prediction later.
        games_player1=games1,
        games_player2=games2,
    )
    match_record["date"] = row["Date"].isoformat()

# Give each player a row for every match they played.
# A unique match therefore appears once in each player's group.
player_history_rows = []
for match in elo.history:
    player1 = str(match["player1"])
    player2 = str(match["player2"])
    predicted_difference = float(match["predicted_game_difference"])
    actual_difference = int(match["actual_game_difference"])
    rating_change = float(match["rating_change_player1"])
    matches1_before = int(match["player1_matches_before"])
    matches2_before = int(match["player2_matches_before"])

    player_history_rows.append(
        {
            "date": match["date"],
            "player": player1,
            "opponent": player2,
            "predicted_game_difference": predicted_difference,
            "actual_game_difference": actual_difference,
            "rating_change": rating_change,
            "player_rating_before": float(match["player1_rating_before"]),
            "opponent_rating_before": float(match["player2_rating_before"]),
            "player_rating_after": float(match["player1_rating_after"]),
            "opponent_rating_after": float(match["player2_rating_after"]),
            "player_matches_before": matches1_before,
            "opponent_matches_before": matches2_before,
        }
    )
    player_history_rows.append(
        {
            "date": match["date"],
            "player": player2,
            "opponent": player1,
            "predicted_game_difference": -predicted_difference,
            "actual_game_difference": -actual_difference,
            "rating_change": -rating_change,
            "player_rating_before": float(match["player2_rating_before"]),
            "opponent_rating_before": float(match["player1_rating_before"]),
            "player_rating_after": float(match["player2_rating_after"]),
            "opponent_rating_after": float(match["player1_rating_after"]),
            "player_matches_before": matches2_before,
            "opponent_matches_before": matches1_before,
        }
    )

player_history = pd.DataFrame(player_history_rows)
player_history["date"] = pd.to_datetime(
    player_history["date"],
    errors="raise",
)
player_history["player_order"] = player_history["player"].map(player_order)
player_history = player_history.sort_values(
    ["player_order", "date"],
    kind="mergesort",
)
player_history = player_history.drop(columns="player_order")
player_history.round(2).to_csv(output_path, index=False)

# Find each player's latest recorded USTA rating and its match date.
latest_records = (
    df.dropna(subset=["Player new rating"])
    .sort_values("Date", kind="mergesort")
    .drop_duplicates("Player name", keep="last")
    .set_index("Player name")
)
latest_records.index = latest_records.index.astype(str).str.strip()

latest_usta = latest_records["Player new rating"]
last_rating_dates = latest_records["Date"]

final_ratings = pd.DataFrame(
    [
        {"player": player, "calculated_rating": rating}
        for player, rating in elo.ratings.items()
    ]
)
final_ratings["first_rating_date"] = final_ratings["player"].map(
    first_rating_dates
)
final_ratings["player"] = final_ratings["player"].astype(str).str.strip()
final_ratings["latest_recorded_usta_rating"] = final_ratings["player"].map(
    latest_usta
)
final_ratings["last_rating_date"] = final_ratings["player"].map(
    last_rating_dates
)
final_ratings["absolute_error"] = (
    final_ratings["calculated_rating"]
    - final_ratings["latest_recorded_usta_rating"]
).abs()
final_ratings.round(2).to_csv(final_path, index=False)

print(f"Replayed unique matches: {len(elo.history)}")
print(f"Repeated rows skipped: {duplicates_skipped}")
print(f"Player-perspective rows saved to: {output_path}")
print(f"Final ratings saved to: {final_path}")