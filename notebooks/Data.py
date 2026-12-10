from pathlib import Path
import pandas as pd

path = Path("data") / "raw" / "TennisRecordScrape_DaytonJan2024.xlsx"
df = pd.read_excel(path, sheet_name="TennisRecordScrape")

singles = df.loc[df["Match type"].eq("Singles")].copy()
singles["Date"] = pd.to_datetime(singles["Date"], errors="coerce")

for column in ["Player games won", "Player games lost"]:
    singles[column] = pd.to_numeric(singles[column], errors="coerce")

singles["Game difference"] = (
    singles["Player games won"] - singles["Player games lost"]
)

print("Singles rows:", len(singles))
print("Date range:", singles["Date"].min(), "to", singles["Date"].max())
print("Missing values:\n", singles[
    ["Date", "Player name", "Player before rating",
     "Opponent 1 name", "Opponent 1 before rating",
     "Outcome", "Player games won", "Player games lost"]
].isna().sum())
print("Outcomes:\n", singles["Outcome"].value_counts(dropna=False))
print(singles[[
    "Date", "Player name", "Player before rating",
    "Opponent 1 name", "Opponent 1 before rating",
    "Outcome", "Game difference", "Player new rating"
]].head())