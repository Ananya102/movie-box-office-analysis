"""
preprocess.py
-------------
Step 02 of the project workflow: Preprocess.
Removes duplicate rows, cleans/imputes empty attributes, and normalizes
text scales/formatting with pandas - mirrors the "Preprocess" stage
described in the project deck.

Run:
    python src/preprocess.py
Reads:
    data/movies_raw.csv
Writes:
    data/movies_clean.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_raw(path: Path = DATA_DIR / "movies_raw.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Drop exact duplicates (keep first occurrence of a movie_id)
    df = df.drop_duplicates(subset=["movie_id"], keep="first")

    # 2. Normalize text columns: strip whitespace, consistent title case
    text_cols = ["title", "genre", "director", "lead_actor", "studio"]
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()
    df["genre"] = df["genre"].str.title()

    # 3. Handle missing numeric values via median imputation (grouped by genre
    #    where sensible, so a missing Horror budget isn't filled with the
    #    overall - much higher - average budget)
    df["budget_usd"] = df.groupby("genre")["budget_usd"].transform(
        lambda s: s.fillna(s.median())
    )
    df["budget_usd"] = df["budget_usd"].fillna(df["budget_usd"].median())
    df["imdb_rating"] = df["imdb_rating"].fillna(df["imdb_rating"].median())
    df["runtime_min"] = df["runtime_min"].fillna(df["runtime_min"].median())

    # 4. Missing categorical (studio) -> explicit "Unknown" bucket
    df["studio"] = df["studio"].replace("nan", np.nan)
    df["studio"] = df["studio"].fillna("Unknown")

    # 5. Drop rows with a missing/zero-ish revenue or budget - can't analyze ROI without them
    df = df[(df["revenue_usd"] > 0) & (df["budget_usd"] > 0)]

    # 6. Feature engineering used throughout the EDA + dashboard
    df["profit_usd"] = df["revenue_usd"] - df["budget_usd"]
    df["roi_pct"] = (df["profit_usd"] / df["budget_usd"]) * 100
    df["revenue_per_budget"] = df["revenue_usd"] / df["budget_usd"]

    month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                   7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
    df["release_month_name"] = df["release_month"].map(month_names)

    def season(m):
        if m in (11, 12):
            return "Holiday"
        if m in (5, 6, 7):
            return "Summer"
        if m in (1, 2, 9, 10):
            return "Off-Peak"
        return "Spring"
    df["release_season"] = df["release_month"].apply(season)

    def budget_tier(b):
        if b >= 100e6:
            return "Blockbuster (>$100M)"
        if b >= 30e6:
            return "Mid-Budget ($30-100M)"
        if b >= 5e6:
            return "Indie ($5-30M)"
        return "Micro-Budget (<$5M)"
    df["budget_tier"] = df["budget_usd"].apply(budget_tier)

    df = df.sort_values("movie_id").reset_index(drop=True)
    return df


if __name__ == "__main__":
    raw = load_raw()
    print(f"Loaded raw data: {raw.shape[0]} rows, {raw.shape[1]} cols")
    cleaned = clean(raw)
    out_path = DATA_DIR / "movies_clean.csv"
    cleaned.to_csv(out_path, index=False)
    print(f"Cleaned data: {cleaned.shape[0]} rows -> {out_path}")
    print(f"Removed {raw.shape[0] - cleaned.shape[0]} duplicate/invalid rows")
