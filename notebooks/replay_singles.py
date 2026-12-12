from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.ntrp_elo import NTRPMarginElo


root = Path(__file__).resolve().parents[1]
input_path = root / "data" / "raw" / "SinglesResults_DaytonJan2024.xlsx"
output_path = root / "data" / "processed" / "Singles" / "singles_elo_replay.csv"
final_path = root / "data" / "processed" / "Singles" / "singles_elo_final_ratings.csv"
model_path = root / "data" / "processed" / "Singles" / "walk_forward_final_model.joblib"

required_columns = [
    "Date",
    "Player name",
    "Player before rating",
    "Opponent 1 name",
    "Opponent 1 before rating",
    "Player games won",
    "Player games lost",
    "Player new rating",
]


def make_model() -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression",
        n_estimators=150,
        learning_rate=0.03,
        num_leaves=7,
        max_depth=3,
        min_child_samples=30,
        reg_lambda=1.0,
        random_state=42,
        verbosity=-1,
    )


df = pd.read_excel(input_path)
missing_columns = set(required_columns) - set(df.columns)
if missing_columns:
    raise ValueError(f"Workbook is missing columns: {sorted(missing_columns)}")

source_row_count = len(df)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
for column in [
    "Player before rating",
    "Opponent 1 before rating",
    "Player games won",
    "Player games lost",
    "Player new rating",
]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

for column in ["Player name", "Opponent 1 name"]:
    df[column] = df[column].astype("string").str.strip()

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
df = df[
    df["Player name"].ne("")
    & df["Opponent 1 name"].ne("")
].copy()
dropped_rows = source_row_count - len(df)
df = df.sort_values("Date", kind="mergesort")

# Keep one row per match. This key may also collapse same-day rematches
# between the same players if they ended with the same score.
unique_rows = []
seen_match_keys = set()
duplicates_skipped = 0
for _, row in df.iterrows():
    player1 = str(row["Player name"])
    player2 = str(row["Opponent 1 name"])
    games1 = int(row["Player games won"])
    games2 = int(row["Player games lost"])
    match_key = (
        row["Date"],
        tuple(sorted((player1, player2))),
        tuple(sorted((games1, games2))),
    )
    if match_key in seen_match_keys:
        duplicates_skipped += 1
        continue
    seen_match_keys.add(match_key)
    unique_rows.append(row.to_dict())

matches = pd.DataFrame(unique_rows).sort_values("Date", kind="mergesort")
if matches.empty:
    raise ValueError("No valid unique singles matches remain after cleaning.")

dates = matches["Date"].drop_duplicates().sort_values().tolist()
if len(dates) < 2:
    raise ValueError("Walk-forward replay requires matches on at least two dates.")

warmup_date_count = max(1, min(int(np.ceil(len(dates) * 0.2)), len(dates) - 1))
warmup_dates = set(dates[:warmup_date_count])

# Seed each player from their earliest observed pre-match NTRP rating.
player_observations = matches[
    ["Date", "Player name", "Player before rating"]
].rename(
    columns={"Player name": "player", "Player before rating": "rating"}
)
opponent_observations = matches[
    ["Date", "Opponent 1 name", "Opponent 1 before rating"]
].rename(
    columns={"Opponent 1 name": "player", "Opponent 1 before rating": "rating"}
)
rating_observations = pd.concat(
    [player_observations, opponent_observations],
    ignore_index=True,
).sort_values("Date", kind="mergesort")
rating_observations["player"] = (
    rating_observations["player"].astype("string").str.strip()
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
    str(player): float(rating)
    for player, rating in initial_rating_series.items()
}
elo = NTRPMarginElo(initial_ratings)

training_rows: list[dict[str, float]] = []
player_order: dict[str, int] = {}

for date_index, match_date in enumerate(dates):
    day_matches = matches[matches["Date"].eq(match_date)]

    model = None
    baseline_prediction = 0.0
    if date_index >= warmup_date_count and len(training_rows) >= 100:
        training_df = pd.DataFrame(training_rows)
        model = make_model()
        model.fit(
            training_df[["rating_gap"]],
            training_df["actual_game_difference"],
        )
        baseline_prediction = float(training_df["actual_game_difference"].median())

    # Make the entire day's predictions before using any outcomes from that day.
    today_predictions = []
    for _, row in day_matches.iterrows():
        player1 = str(row["Player name"])
        player2 = str(row["Opponent 1 name"])
        rating_gap = elo.ratings[player1] - elo.ratings[player2]

        if model is None:
            predicted_difference = 0.0
            prediction_method = "warmup_zero_baseline"
            day_baseline = 0.0
        else:
            features = pd.DataFrame({"rating_gap": [rating_gap]})
            predicted_difference = float(model.predict(features)[0])
            prediction_method = "lightgbm_walk_forward"
            day_baseline = baseline_prediction

        today_predictions.append(
            (row, player1, player2, predicted_difference, prediction_method, day_baseline, rating_gap)
        )

    # Now apply the actual outcomes and update the Elo ratings.
    for row, player1, player2, predicted_difference, prediction_method, day_baseline, rating_gap in today_predictions:
        games1 = int(row["Player games won"])
        games2 = int(row["Player games lost"])

        for player in (player1, player2):
            if player not in player_order:
                player_order[player] = len(player_order)

        match_record = elo.record_match(
            player1,
            player2,
            predicted_game_difference=predicted_difference,
            games_player1=games1,
            games_player2=games2,
        )
        match_record.update({
        "date": row["Date"].isoformat(),
        "pre_match_elo_gap": float(rating_gap),
        "actual_game_share": games1 / (games1 + games2),
        "games_player1": games1,
        "games_player2": games2,
        })
        match_record["date"] = row["Date"].isoformat()
        match_record["prediction_method"] = prediction_method
        match_record["baseline_prediction"] = day_baseline

        # Save exactly the feature value available before this match and its
        # observed target; they become training data only on later dates.
        training_rows.append(
            {
                "rating_gap": float(rating_gap),
                "actual_game_difference": float(games1 - games2),
            }
        )

# Evaluate only genuinely walk-forward model predictions, not warm-up rows.
model_records = [
    row for row in elo.history
    if row["prediction_method"] == "lightgbm_walk_forward"
]
if model_records:
    actual = [float(row["actual_game_difference"]) for row in model_records]
    predicted = [float(row["predicted_game_difference"]) for row in model_records]
    baseline = [float(row["baseline_prediction"]) for row in model_records]
    print(f"Walk-forward model rows: {len(model_records)}")
    print(f"LightGBM MAE: {mean_absolute_error(actual, predicted):.4f}")
    print(f"Prior-median baseline MAE: {mean_absolute_error(actual, baseline):.4f}")
    print(f"LightGBM RMSE: {np.sqrt(mean_squared_error(actual, predicted)):.4f}")
else:
    print("No LightGBM walk-forward rows were produced; check dataset size and warm-up settings.")

# Export each unique match once for each player's perspective.
player_history_rows = []
for match in elo.history:
    player1 = str(match["player1"])
    player2 = str(match["player2"])
    predicted_difference = float(match["predicted_game_difference"])
    actual_difference = int(match["actual_game_difference"])
    rating_change = float(match["rating_change_player1"])
    matches1_before = int(match["player1_matches_before"])
    matches2_before = int(match["player2_matches_before"])
    baseline = float(match["baseline_prediction"])
    method = str(match["prediction_method"])

    player_history_rows.append(
        {
            "date": match["date"],
            "player": player1,
            "player_rating_before": float(match["player1_rating_before"]),
            "opponent": player2,
            "opponent_rating_before": float(match["player2_rating_before"]),
            "predicted_game_difference": predicted_difference,
            "actual_game_difference": actual_difference,
            "baseline_game_difference": baseline,
            "prediction_method": method,
            "rating_change": rating_change,
            "player_rating_after": float(match["player1_rating_after"]),
            "opponent_rating_after": float(match["player2_rating_after"]),
            "player_matches_before": matches1_before,
            "opponent_matches_before": matches2_before,
            "elo_rating_gap": float(match["pre_match_elo_gap"]),
            "actual_game_share": float(match["actual_game_share"]),
            "games_won": int(match["games_player1"]),
            "games_lost": int(match["games_player2"]),
        }
    )
    player_history_rows.append(
        {
            "date": match["date"],
            "player": player2,
            "opponent": player1,
            "predicted_game_difference": -predicted_difference,
            "actual_game_difference": -actual_difference,
            "baseline_game_difference": -baseline,
            "prediction_method": method,
            "rating_change": -rating_change,
            "player_rating_before": float(match["player2_rating_before"]),
            "opponent_rating_before": float(match["player1_rating_before"]),
            "player_rating_after": float(match["player2_rating_after"]),
            "opponent_rating_after": float(match["player1_rating_after"]),
            "player_matches_before": matches2_before,
            "opponent_matches_before": matches1_before,
            "elo_rating_gap": -float(match["pre_match_elo_gap"]),
            "actual_game_share": 1.0 - float(match["actual_game_share"]),
            "games_won": int(match["games_player2"]),
            "games_lost": int(match["games_player1"]),
        }
    )

player_history = pd.DataFrame(player_history_rows)
player_history["date"] = pd.to_datetime(player_history["date"], errors="raise")
player_history["player_order"] = player_history["player"].map(player_order)
player_history = player_history.sort_values(
    ["player_order", "date"],
    kind="mergesort",
).drop(columns="player_order")
player_history.round(2).to_csv(output_path, index=False)

# Compare final calculated ratings with the latest USTA ratings available in the file.
latest_records = (
    df.dropna(subset=["Player new rating"])
    .sort_values("Date", kind="mergesort")
    .drop_duplicates("Player name", keep="last")
    .set_index("Player name")
)
latest_records.index = latest_records.index.astype("string").str.strip()
latest_usta = latest_records["Player new rating"]
last_rating_dates = latest_records["Date"]

final_ratings = pd.DataFrame(
    [
        {"player": player, "calculated_rating": rating}
        for player, rating in elo.ratings.items()
    ]
)
final_ratings["first_rating_date"] = final_ratings["player"].map(first_rating_dates)
final_ratings["latest_recorded_usta_rating"] = final_ratings["player"].map(latest_usta)
final_ratings["last_rating_date"] = final_ratings["player"].map(last_rating_dates)
final_ratings["absolute_error"] = (
    final_ratings["calculated_rating"]
    - final_ratings["latest_recorded_usta_rating"]
).abs()
final_ratings.round(2).to_csv(final_path, index=False)

# Save a final model trained on all replayed match history for future matches.
final_training_df = pd.DataFrame(training_rows)
if not final_training_df.empty:
    final_model = make_model()
    final_model.fit(
        final_training_df[["rating_gap"]],
        final_training_df["actual_game_difference"],
    )
    joblib.dump(
        {
            "model": final_model,
            "feature_columns": ["rating_gap"],
            "trained_through": dates[-1],
        },
        model_path,
    )

print(f"Source rows excluded for missing required fields: {dropped_rows}")
print(f"Unique matches replayed: {len(elo.history)}")
print(f"Mirrored/duplicate rows skipped: {duplicates_skipped}")
print(f"Player-perspective history saved to: {output_path}")
print(f"Final ratings saved to: {final_path}")
print(f"Final all-history model saved to: {model_path}")