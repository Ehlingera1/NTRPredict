from pathlib import Path

import pandas as pd

from src.ntrp_elo import NTRPMarginElo


root = Path(__file__).resolve().parents[1]
input_path = root / "data" / "processed" / "SinglesResults_DaytonJan2024.xlsx"
output_path = root / "data" / "processed" / "singles_elo_replay.csv"
final_path = root / "data" / "processed" / "singles_elo_final_ratings.csv"

df = pd.read_excel(input_path)

required = [
    "Date", "Player name", "Player before rating",
    "Opponent 1 name", "Opponent 1 before rating",
    "Player games won", "Player games lost", "Player new rating",
]
missing = set(required) - set(df.columns)
if missing:
    raise ValueError(f"Workbook is missing columns: {sorted(missing)}")

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
for column in [
    "Player before rating", "Opponent 1 before rating",
    "Player games won", "Player games lost", "Player new rating",
]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(subset=[
    "Date", "Player name", "Opponent 1 name",
    "Player before rating", "Opponent 1 before rating",
    "Player games won", "Player games lost",
]).copy()

# Seed each player from their earliest observed pre-match NTRP rating.
player_ratings = df[["Date", "Player name", "Player before rating"]].rename(
    columns={"Player name": "player", "Player before rating": "rating"}
)
opponent_ratings = df[["Date", "Opponent 1 name", "Opponent 1 before rating"]].rename(
    columns={"Opponent 1 name": "player", "Opponent 1 before rating": "rating"}
)
rating_observations = pd.concat([player_ratings, opponent_ratings])
rating_observations = rating_observations.sort_values("Date", kind="mergesort")
initial_rating_series = (
    rating_observations.drop_duplicates("player", keep="first")
    .set_index("player")["rating"]
)

initial_ratings: dict[str, float] = {
    str(player).strip(): float(rating)
    for player, rating in initial_rating_series.items()
}

elo = NTRPMarginElo(initial_ratings)
seen_matches = set()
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

    elo.record_match(
        player1,
        player2,
        predicted_game_difference=0.0,  # Replace with the model's prediction later.
        games_player1=games1,
        games_player2=games2,
    )

pd.DataFrame(elo.history).to_csv(output_path, index=False)

latest_usta = (
    df.dropna(subset=["Player new rating"])
    .sort_values("Date", kind="mergesort")
    .drop_duplicates("Player name", keep="last")
    .set_index("Player name")["Player new rating"]
)
final_ratings = pd.DataFrame(
    [{"player": player, "calculated_rating": rating}
     for player, rating in elo.ratings.items()]
)
final_ratings["latest_recorded_usta_rating"] = final_ratings["player"].map(latest_usta)
final_ratings["absolute_error"] = (
    final_ratings["calculated_rating"] - final_ratings["latest_recorded_usta_rating"]
).abs()
final_ratings.to_csv(final_path, index=False)

print(f"Replayed matches: {len(elo.history)}")
print(f"Repeated rows skipped: {duplicates_skipped}")
print(f"Match history saved to: {output_path}")
print(f"Final ratings saved to: {final_path}")