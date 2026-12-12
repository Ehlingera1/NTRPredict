from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


root = Path(__file__).resolve().parents[1]
data_path = root / "data" / "raw" / "SinglesResults_DaytonJan2024.xlsx"
output_path = root / "data" / "processed" / "Singles" / "game_share_holdout_predictions.csv"
model_path = root / "data" / "processed" / "Singles" / "tennisrecord_game_share_model.joblib"

required_columns = [
    "Date",
    "Player name",
    "Opponent 1 name",
    "Player before rating",
    "Opponent 1 before rating",
    "Player games won",
    "Player games lost",
]

df = pd.read_excel(data_path)
missing = set(required_columns) - set(df.columns)
if missing:
    raise ValueError(f"Workbook is missing columns: {sorted(missing)}")

source_row_count = len(df)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
for column in [
    "Player before rating",
    "Opponent 1 before rating",
    "Player games won",
    "Player games lost",
]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

for column in ["Player name", "Opponent 1 name"]:
    df[column] = df[column].astype("string").str.strip()

df = df.dropna(subset=required_columns).copy()
df = df[
    df["Player name"].ne("")
    & df["Opponent 1 name"].ne("")
].copy()
df["match_date"] = df["Date"].dt.normalize()
df["total_games"] = df["Player games won"] + df["Player games lost"]
df = df[df["total_games"] > 0].copy()
dropped_rows = source_row_count - len(df)

df["rating_gap"] = (
    df["Player before rating"] - df["Opponent 1 before rating"]
)
df["actual_game_share"] = df["Player games won"] / df["total_games"]
df = df.sort_values("Date", kind="mergesort")

# Collapse mirrored rows. This key can also collapse a same-day rematch
# between the same players if it ended with the same score.
match_keys = []
for _, row in df.iterrows():
    match_keys.append(
        (
            row["match_date"],
            tuple(sorted((str(row["Player name"]), str(row["Opponent 1 name"]))),),
            tuple(sorted((int(row["Player games won"]), int(row["Player games lost"]))),),
        )
    )
df["_match_key"] = match_keys
before_deduplication = len(df)
df = df.drop_duplicates("_match_key", keep="first").drop(columns="_match_key")
duplicates_skipped = before_deduplication - len(df)

unique_dates = df["match_date"].drop_duplicates().sort_values().tolist()
if len(unique_dates) < 2:
    raise ValueError("At least two distinct match dates are required for a chronological split.")

split_index = max(1, min(int(len(unique_dates) * 0.8), len(unique_dates) - 1))
cutoff_date = unique_dates[split_index]
train = df[df["match_date"] < cutoff_date].copy()
test = df[df["match_date"] >= cutoff_date].copy()
if train.empty or test.empty:
    raise ValueError("The chronological split produced an empty train or test set.")

feature_columns = ["rating_gap"]
X_train = train[feature_columns]
y_train = train["actual_game_share"]
X_test = test[feature_columns]
y_test = test["actual_game_share"]

# Compare a simple linear mapping with the LightGBM benchmark.
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
linear_predictions = np.clip(linear_model.predict(X_test), 0.0, 1.0)

lightgbm_model = LGBMRegressor(
    objective="regression",
    n_estimators=250,
    learning_rate=0.03,
    num_leaves=7,
    max_depth=3,
    min_child_samples=30,
    reg_lambda=1.0,
    random_state=42,
    verbosity=-1,
)
lightgbm_model.fit(X_train, y_train)
lightgbm_predictions = np.clip(lightgbm_model.predict(X_test), 0.0, 1.0)

neutral_predictions = np.full(len(test), 0.5)
train_median_predictions = np.full(len(test), y_train.median())

print(f"Holdout starts: {cutoff_date.date()}")
print(f"Valid unique training matches: {len(train)}")
print(f"Valid unique holdout matches: {len(test)}")
print(f"Rows excluded for missing/invalid required data: {dropped_rows}")
print(f"Mirrored/duplicate rows skipped: {duplicates_skipped}")
print(f"0.50 baseline MAE: {mean_absolute_error(y_test, neutral_predictions):.4f}")
print(f"Training-median baseline MAE: {mean_absolute_error(y_test, train_median_predictions):.4f}")
print(f"Linear rating-gap MAE: {mean_absolute_error(y_test, linear_predictions):.4f}")
print(f"LightGBM rating-gap MAE: {mean_absolute_error(y_test, lightgbm_predictions):.4f}")
print(f"LightGBM rating-gap RMSE: {np.sqrt(mean_squared_error(y_test, lightgbm_predictions)):.4f}")

results = test[
    [
        "Date",
        "Player name",
        "Opponent 1 name",
        "Player before rating",
        "Opponent 1 before rating",
        "rating_gap",
        "Player games won",
        "Player games lost",
        "actual_game_share",
    ]
].copy()
results["predicted_share_neutral"] = neutral_predictions
results["predicted_share_linear"] = linear_predictions
results["predicted_share_lightgbm"] = lightgbm_predictions
results.round(4).to_csv(output_path, index=False)

# Save the LightGBM benchmark trained only on dates before the holdout.
joblib.dump(
    {
        "model": lightgbm_model,
        "cutoff_date": pd.Timestamp(cutoff_date),
        "feature_columns": feature_columns,
        "target": "actual_game_share",
    },
    model_path,
)

print(f"Holdout predictions saved to: {output_path}")
print(f"Training-only benchmark model saved to: {model_path}")