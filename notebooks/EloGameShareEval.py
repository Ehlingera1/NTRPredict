from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


root = Path(__file__).resolve().parents[1]
processed = root / "data" / "processed" / "Singles"
elo_path = processed / "singles_elo_replay.csv"
benchmark_path = processed / "game_share_holdout_predictions.csv"
benchmark_model_path = processed / "tennisrecord_game_share_model.joblib"
output_path = processed / "elo_game_share_holdout_comparison.csv"

for path in (elo_path, benchmark_path, benchmark_model_path):
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")

bundle = joblib.load(benchmark_model_path)
cutoff_date = pd.Timestamp(bundle["cutoff_date"]).normalize()

# Read the entire Elo replay and retain one orientation per unique match.
elo = pd.read_csv(elo_path, parse_dates=["date"])
required_elo = {
    "date",
    "player",
    "opponent",
    "elo_rating_gap",
    "games_won",
    "games_lost",
}
missing = required_elo - set(elo.columns)
if missing:
    raise ValueError(
        f"Elo replay CSV lacks {sorted(missing)}. Add these fields to "
        "replay_singles.py and rerun it."
    )

elo["player"] = elo["player"].astype(str).str.strip()
elo["opponent"] = elo["opponent"].astype(str).str.strip()
elo["games_won"] = pd.to_numeric(elo["games_won"], errors="raise")
elo["games_lost"] = pd.to_numeric(elo["games_lost"], errors="raise")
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
elo["actual_share_elo"] = elo["games_won_a"] / (
    elo["games_won_a"] + elo["games_lost_a"]
)

# The benchmark file contains only holdout matches. Normalize its player
# orientation so its match keys and game shares match the Elo file.
benchmark = pd.read_csv(benchmark_path, parse_dates=["Date"])
required_benchmark = {
    "Date",
    "Player name",
    "Opponent 1 name",
    "Player games won",
    "Player games lost",
    "actual_game_share",
    "predicted_share_linear",
}
missing = required_benchmark - set(benchmark.columns)
if missing:
    raise ValueError(f"Benchmark CSV lacks columns: {sorted(missing)}")

benchmark["Player name"] = benchmark["Player name"].astype(str).str.strip()
benchmark["Opponent 1 name"] = (
    benchmark["Opponent 1 name"].astype(str).str.strip()
)
player_is_a = benchmark["Player name"] < benchmark["Opponent 1 name"]
benchmark["player_a"] = np.where(
    player_is_a, benchmark["Player name"], benchmark["Opponent 1 name"]
)
benchmark["player_b"] = np.where(
    player_is_a, benchmark["Opponent 1 name"], benchmark["Player name"]
)
benchmark["games_won_a"] = np.where(
    player_is_a,
    benchmark["Player games won"],
    benchmark["Player games lost"],
)
benchmark["games_lost_a"] = np.where(
    player_is_a,
    benchmark["Player games lost"],
    benchmark["Player games won"],
)
benchmark["actual_share_benchmark"] = np.where(
    player_is_a,
    benchmark["actual_game_share"],
    1.0 - benchmark["actual_game_share"],
)
benchmark["tennisrecord_linear_prediction"] = np.where(
    player_is_a,
    benchmark["predicted_share_linear"],
    1.0 - benchmark["predicted_share_linear"],
)
benchmark["match_date"] = benchmark["Date"].dt.normalize()

match_keys = [
    "match_date",
    "player_a",
    "player_b",
    "games_won_a",
    "games_lost_a",
]
if elo.duplicated(match_keys).any():
    raise ValueError("Elo replay contains duplicate canonical match keys.")
if benchmark.duplicated(match_keys).any():
    raise ValueError("Benchmark predictions contain duplicate canonical match keys.")

# Split the full Elo history before merging with holdout-only benchmark rows.
train_elo = elo.loc[elo["match_date"] < cutoff_date].copy()
holdout_elo = elo.loc[elo["match_date"] >= cutoff_date].copy()
if train_elo.empty or holdout_elo.empty:
    raise ValueError("Elo history has an empty training or holdout period.")

# Fit the Elo-gap-to-share calibration only on pre-cutoff matches.
elo_calibrator = LinearRegression()
elo_calibrator.fit(
    train_elo[["elo_rating_gap"]],
    train_elo["actual_share_elo"],
)
holdout_elo["elo_calibrated_prediction"] = np.clip(
    elo_calibrator.predict(holdout_elo[["elo_rating_gap"]]),
    0.0,
    1.0,
)

# Align only holdout Elo matches with the benchmark's holdout predictions.
test = holdout_elo[
    match_keys
    + ["elo_rating_gap", "actual_share_elo", "elo_calibrated_prediction"]
].merge(
    benchmark[
        match_keys
        + ["actual_share_benchmark", "tennisrecord_linear_prediction"]
    ],
    on=match_keys,
    how="inner",
    validate="one_to_one",
)

if len(test) != len(holdout_elo):
    raise ValueError(
        f"Aligned {len(test)} of {len(holdout_elo)} Elo holdout matches with "
        "the benchmark. Check that both CSVs were regenerated from the same "
        "workbook and duplicate-handling logic."
    )

# The benchmark CSV rounds ratios to four decimals; score counts are exact.
if not np.allclose(
    test["actual_share_elo"],
    test["actual_share_benchmark"],
    rtol=0.0,
    atol=0.000051,
):
    raise ValueError(
        "Actual game shares disagree between the replay and benchmark files."
    )

test["actual_game_share"] = test["actual_share_elo"]
test["neutral_prediction"] = 0.5
actual = test["actual_game_share"]

print(f"Holdout starts: {cutoff_date.date()}")
print(f"Training matches for Elo calibration: {len(train_elo)}")
print(f"Aligned holdout matches: {len(test)}")
print(
    "0.50 baseline MAE: "
    f"{mean_absolute_error(actual, test['neutral_prediction']):.4f}"
)
print(
    "TennisRecord linear MAE: "
    f"{mean_absolute_error(actual, test['tennisrecord_linear_prediction']):.4f}"
)
print(
    "Elo-gap calibrated linear MAE: "
    f"{mean_absolute_error(actual, test['elo_calibrated_prediction']):.4f}"
)
# Paired date-block bootstrap for (Elo absolute error - TennisRecord
# absolute error). Negative values favor the Elo-calibrated model.
test["paired_abs_error_difference"] = (
    (test["elo_calibrated_prediction"] - actual).abs()
    - (test["tennisrecord_linear_prediction"] - actual).abs()
)

date_error_groups = [
    group["paired_abs_error_difference"].to_numpy(dtype=float)
    for _, group in test.groupby("match_date", sort=False)
]
if len(date_error_groups) < 2:
    raise ValueError("Need at least two holdout dates for the date-block bootstrap.")

rng = np.random.default_rng(42)
bootstrap_means = np.empty(10_000)
for i in range(len(bootstrap_means)):
    sampled_group_indices = rng.integers(
        0, len(date_error_groups), size=len(date_error_groups)
    )
    sampled_errors = np.concatenate(
        [date_error_groups[index] for index in sampled_group_indices]
    )
    bootstrap_means[i] = sampled_errors.mean()

ci_low, ci_high = np.quantile(bootstrap_means, [0.025, 0.975])
observed_difference = test["paired_abs_error_difference"].mean()
print(f"Elo minus TennisRecord MAE: {observed_difference:.4f}")
print(f"Approx. 95% date-block bootstrap CI: [{ci_low:.4f}, {ci_high:.4f}]")
print("Negative differences favor Elo; positive differences favor TennisRecord.")

test.round(4).to_csv(output_path, index=False)
print(f"Comparison results saved to: {output_path}")