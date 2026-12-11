from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


root = Path(__file__).resolve().parents[1]
data_path = root / "data" / "raw" / "SinglesResults_DaytonJan2024.xlsx"
predictions_path = root / "data" / "processed" / "Singles" / "game_margin_predictions.csv"
model_path = root / "data" / "processed" / "Singles" / "game_margin_model.joblib"


def load_singles_data(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)

    required_columns = [
        "Date",
        "Player name",
        "Opponent 1 name",
        "Player before rating",
        "Opponent 1 before rating",
        "Player games won",
        "Player games lost",
    ]
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Workbook is missing columns: {sorted(missing_columns)}")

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

    df["rating_gap"] = (
        df["Player before rating"] - df["Opponent 1 before rating"]
    )
    df["actual_game_difference"] = (
        df["Player games won"] - df["Player games lost"]
    )
    return df.sort_values("Date", kind="mergesort")


df = load_singles_data(data_path)
dates = df["Date"].drop_duplicates().sort_values().tolist()
if len(dates) < 2:
    raise ValueError("At least two distinct match dates are required for a chronological split.")

split_index = max(1, min(int(len(dates) * 0.8), len(dates) - 1))
cutoff_date = dates[split_index]
train = df[df["Date"] < cutoff_date].copy()
test = df[df["Date"] >= cutoff_date].copy()
if train.empty or test.empty:
    raise ValueError("The chronological split produced an empty train or test set.")

feature_columns = ["rating_gap"]
target_column = "actual_game_difference"
X_train = train[feature_columns]
y_train = train[target_column]
X_test = test[feature_columns]
y_test = test[target_column]

model = LGBMRegressor(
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
model.fit(X_train, y_train)
predictions = model.predict(X_test)
baseline_predictions = np.full(len(test), y_train.median())

print(f"Test period starts: {cutoff_date}")
print(f"Training rows: {len(train)}")
print(f"Test rows: {len(test)}")
print(f"LightGBM MAE: {mean_absolute_error(y_test, predictions):.4f}")
print(f"Median baseline MAE: {mean_absolute_error(y_test, baseline_predictions):.4f}")
print(f"LightGBM RMSE: {np.sqrt(mean_squared_error(y_test, predictions)):.4f}")

results = test[
    ["Date", "Player name", "Opponent 1 name", "rating_gap"]
].copy()
results["predicted_game_difference"] = predictions
results["actual_game_difference"] = y_test.to_numpy()
results.round(4).to_csv(predictions_path, index=False)

joblib.dump(
    {
        "model": model,
        "cutoff_date": pd.Timestamp(cutoff_date),
        "feature_columns": feature_columns,
    },
    model_path,
)

print(f"Holdout predictions saved to: {predictions_path}")
print(f"Trained model bundle saved to: {model_path}")
print(results.head(10).to_string(index=False))