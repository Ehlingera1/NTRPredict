from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


root = Path(__file__).resolve().parents[1]
raw_path = root / "data" / "raw" / "SinglesResults_DaytonJan2024.xlsx"
elo_path = root / "data" / "processed" / "Singles" / "singles_elo_replay.csv"
output_path = root / "data" / "processed" / "Singles" / "rolling_game_share_validation.csv"

required = [
    "Date",
    "Player name",
    "Opponent 1 name",
    "Player before rating",
    "Opponent 1 before rating",
    "Player games won",
    "Player games lost",
]

raw = pd.read_excel(raw_path)
missing = set(required) - set(raw.columns)
if missing:
    raise ValueError(f"Source workbook is missing columns: {sorted(missing)}")

raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
for column in [
    "Player before rating",
    "Opponent 1 before rating",
    "Player games won",
    "Player games lost",
]:
    raw[column] = pd.to_numeric(raw[column], errors="coerce")

for column in ["Player name", "Opponent 1 name"]:
    raw[column] = raw[column].astype("string").str.strip()

raw = raw.dropna(subset=required).copy()
raw = raw[
    raw["Player name"].ne("")
    & raw["Opponent 1 name"].ne("")
].copy()
raw["match_date"] = raw["Date"].dt.normalize()
raw["games_won"] = raw["Player games won"].astype(int)
raw["games_lost"] = raw["Player games lost"].astype(int)
raw["total_games"] = raw["games_won"] + raw["games_lost"]
raw = raw[raw["total_games"] > 0].copy()

# Give every match one consistent orientation: alphabetically first player is A.
is_player_a = raw["Player name"] < raw["Opponent 1 name"]
raw["player_a"] = np.where(
    is_player_a, raw["Player name"], raw["Opponent 1 name"]
)
raw["player_b"] = np.where(
    is_player_a, raw["Opponent 1 name"], raw["Player name"]
)
raw["games_won_a"] = np.where(
    is_player_a, raw["games_won"], raw["games_lost"]
).astype(int)
raw["games_lost_a"] = np.where(
    is_player_a, raw["games_lost"], raw["games_won"]
).astype(int)
raw["tennisrecord_rating_gap"] = np.where(
    is_player_a,
    raw["Player before rating"] - raw["Opponent 1 before rating"],
    raw["Opponent 1 before rating"] - raw["Player before rating"],
)
raw["actual_game_share"] = raw["games_won_a"] / (
    raw["games_won_a"] + raw["games_lost_a"]
)

match_keys = [
    "match_date",
    "player_a",
    "player_b",
    "games_won_a",
    "games_lost_a",
]
# Same-day rematches with identical scores cannot be distinguished by this key.
raw_matches = raw.drop_duplicates(match_keys, keep="first").copy()

# Load the replay's pre-match Elo gaps, keeping the same canonical orientation.
elo = pd.read_csv(elo_path, parse_dates=["date"])
required_elo = {
    "date", "player", "opponent", "elo_rating_gap", "games_won", "games_lost"
}
missing = required_elo - set(elo.columns)
if missing:
    raise ValueError(
        f"Replay CSV is missing {sorted(missing)}. Rerun replay_singles.py "
        "after adding these output fields."
    )

elo["player"] = elo["player"].astype("string").str.strip()
elo["opponent"] = elo["opponent"].astype("string").str.strip()
elo = elo.loc[elo["player"] < elo["opponent"]].copy()
elo["match_date"] = elo["date"].dt.normalize()
elo = elo.rename(
    columns={
        "player": "player_a",
        "opponent": "player_b",
        "games_won": "games_won_a",
        "games_lost": "games_lost_a",
    }
)
elo["games_won_a"] = pd.to_numeric(elo["games_won_a"], errors="raise").astype(int)
elo["games_lost_a"] = pd.to_numeric(elo["games_lost_a"], errors="raise").astype(int)

if elo.duplicated(match_keys).any() or raw_matches.duplicated(match_keys).any():
    raise ValueError("Duplicate canonical match keys remain after deduplication.")

matches = raw_matches[
    match_keys + ["tennisrecord_rating_gap", "actual_game_share"]
].merge(
    elo[match_keys + ["elo_rating_gap"]],
    on=match_keys,
    how="inner",
    validate="one_to_one",
)
if len(matches) != len(raw_matches) or len(matches) != len(elo):
    raise ValueError(
        f"Match rows do not align: source={len(raw_matches)}, "
        f"Elo={len(elo)}, matched={len(matches)}. Regenerate the replay "
        "from this workbook and check duplicate handling."
    )

unique_dates = matches["match_date"].drop_duplicates().sort_values().tolist()
if len(unique_dates) < 6:
    raise ValueError("Need at least six distinct match dates for rolling validation.")

# Reserve the first half for initial training; evaluate the remaining dates in
# up to five consecutive, non-overlapping blocks with expanding training data.
initial_train_count = max(1, int(len(unique_dates) * 0.5))
remaining_dates = unique_dates[initial_train_count:]
fold_count = min(5, len(remaining_dates))
fold_indices = np.array_split(np.arange(len(remaining_dates)), fold_count)

fold_results = []
all_predictions = []
for fold_number, indices in enumerate(fold_indices, start=1):
    fold_dates = [remaining_dates[int(index)] for index in indices]
    first_test_date = min(fold_dates)

    train = matches[matches["match_date"] < first_test_date].copy()
    test = matches[matches["match_date"].isin(fold_dates)].copy()
    if train.empty or test.empty:
        continue

    tr_model = LinearRegression()
    tr_model.fit(
        train[["tennisrecord_rating_gap"]],
        train["actual_game_share"],
    )
    elo_model = LinearRegression()
    elo_model.fit(
        train[["elo_rating_gap"]],
        train["actual_game_share"],
    )

    test["prediction_050"] = 0.5
    test["prediction_tennisrecord"] = np.clip(
        tr_model.predict(test[["tennisrecord_rating_gap"]]), 0.0, 1.0
    )
    test["prediction_elo"] = np.clip(
        elo_model.predict(test[["elo_rating_gap"]]), 0.0, 1.0
    )
    test["fold"] = fold_number

    actual = test["actual_game_share"]
    fold_scores = {
        "fold": fold_number,
        "train_matches": len(train),
        "test_matches": len(test),
        "test_start": test["match_date"].min().date().isoformat(),
        "test_end": test["match_date"].max().date().isoformat(),
        "mae_050": mean_absolute_error(actual, test["prediction_050"]),
        "mae_tennisrecord": mean_absolute_error(
            actual, test["prediction_tennisrecord"]
        ),
        "mae_elo": mean_absolute_error(actual, test["prediction_elo"]),
    }
    fold_results.append(fold_scores)
    all_predictions.append(test)

if not all_predictions:
    raise ValueError("No rolling validation folds were evaluated.")

predictions = pd.concat(all_predictions, ignore_index=True)
fold_summary = pd.DataFrame(fold_results)
print("Per-fold MAE (lower is better):")
print(fold_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
print("\nOverall match-weighted MAE:")
print(f"0.50 baseline: {mean_absolute_error(predictions['actual_game_share'], predictions['prediction_050']):.4f}")
print(f"TennisRecord:  {mean_absolute_error(predictions['actual_game_share'], predictions['prediction_tennisrecord']):.4f}")
print(f"Elo calibrated:{mean_absolute_error(predictions['actual_game_share'], predictions['prediction_elo']):.4f}")

predictions.round(4).to_csv(output_path, index=False)
print(f"Fold predictions saved to: {output_path}")