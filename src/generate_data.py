"""
generate_data.py
-----------------
Generates a synthetic-but-realistic "raw" movie box office dataset.

Why synthetic data?
This project is built to run fully offline / anywhere (no API keys, no
scraping required to get started). The generator encodes realistic
relationships (budget -> revenue, genre effects, director premiums,
seasonal release effects) so every chart and model in this project
behaves the way it would on a real Kaggle / IMDb / Box Office Mojo
dataset. Swap this file out (or point src/preprocess.py at your own
CSV) to use real data instead - the rest of the pipeline doesn't care
where the rows came from.

Run:
    python src/generate_data.py
Produces:
    data/movies_raw.csv   (intentionally messy: dupes, nulls, mixed case)
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

GENRES = ["Action", "Comedy", "Drama", "Horror", "Sci-Fi", "Animation",
          "Romance", "Thriller", "Adventure", "Fantasy"]

STUDIOS = ["Universal", "Warner Bros", "Paramount", "Sony Pictures",
           "20th Century Studios", "Lionsgate", "A24", "Legendary",
           "Walt Disney Studios", "MGM"]

DIRECTORS = [f"Director {chr(65+i)}" for i in range(20)]
# give a handful of directors a real "premium" (star power)
DIRECTOR_PREMIUM = {d: RNG.normal(0, 1) for d in DIRECTORS}
for d in RNG.choice(DIRECTORS, 4, replace=False):
    DIRECTOR_PREMIUM[d] += RNG.uniform(1.5, 3.0)

ACTORS = [f"Actor {i:02d}" for i in range(1, 41)]
ACTOR_PREMIUM = {a: RNG.normal(0, 1) for a in ACTORS}
for a in RNG.choice(ACTORS, 6, replace=False):
    ACTOR_PREMIUM[a] += RNG.uniform(1.0, 2.5)

GENRE_MULTIPLIER = {
    "Action": 1.35, "Sci-Fi": 1.3, "Animation": 1.25, "Adventure": 1.4,
    "Fantasy": 1.2, "Comedy": 1.0, "Drama": 0.75, "Thriller": 0.95,
    "Horror": 0.55, "Romance": 0.7,
}
# horror is cheap to make and has strong ROI even though multiplier < 1
GENRE_BUDGET_FACTOR = {
    "Action": 1.5, "Sci-Fi": 1.6, "Animation": 1.3, "Adventure": 1.55,
    "Fantasy": 1.4, "Comedy": 0.7, "Drama": 0.6, "Thriller": 0.75,
    "Horror": 0.15, "Romance": 0.5,
}

MONTHS = list(range(1, 13))
SEASONAL_BOOST = {5: 1.25, 6: 1.35, 7: 1.3, 11: 1.2, 12: 1.4,
                   1: 0.85, 2: 0.9, 3: 1.0, 4: 1.0, 8: 0.95,
                   9: 0.85, 10: 0.95}

ADJECTIVES = ["Silent", "Last", "Broken", "Golden", "Hidden", "Rising",
              "Final", "Lost", "Crimson", "Eternal", "Shattered", "Wild"]
NOUNS = ["Horizon", "Legacy", "Kingdom", "Shadow", "Empire", "Echo",
         "Frontier", "Reckoning", "Odyssey", "Requiem", "Protocol", "Storm"]


def make_title(i):
    return f"{RNG.choice(ADJECTIVES)} {RNG.choice(NOUNS)} {'' if RNG.random() > 0.15 else str(RNG.integers(2,4))}".strip()


def generate(n_movies=650):
    rows = []
    for i in range(n_movies):
        genre = RNG.choice(GENRES)
        director = RNG.choice(DIRECTORS)
        lead_actor = RNG.choice(ACTORS)
        studio = RNG.choice(STUDIOS)
        year = int(RNG.integers(2005, 2025))
        month = int(RNG.choice(MONTHS))

        base_budget = RNG.lognormal(mean=17.2, sigma=0.55)  # ~ tens of millions
        budget = base_budget * GENRE_BUDGET_FACTOR[genre]
        budget = float(np.clip(budget, 0.5e6, 300e6))

        quality_noise = RNG.normal(0, 1)
        premium = DIRECTOR_PREMIUM[director] * 0.5 + ACTOR_PREMIUM[lead_actor] * 0.4
        season = SEASONAL_BOOST[month]

        # revenue driven by budget (diminishing returns via sqrt), genre, premium, season
        revenue = (
            budget * GENRE_MULTIPLIER[genre] * season
            * (1 + 0.15 * premium)
            * RNG.lognormal(mean=0.0, sigma=0.35)
            + np.sqrt(budget) * 800 * (1 + 0.2 * quality_noise)
        )
        revenue = float(np.clip(revenue, 0.1e6, 2.8e9))

        rating = np.clip(6.3 + 0.35 * premium + 0.25 * quality_noise
                          - 0.4 if genre == "Horror" else 6.3 + 0.35 * premium + 0.25 * quality_noise,
                          1.0, 9.8)
        runtime = int(np.clip(RNG.normal(112, 18), 75, 195))
        votes = int(np.clip(RNG.lognormal(9.5, 1.1), 200, 1_200_000))

        rows.append({
            "movie_id": i + 1,
            "title": make_title(i),
            "genre": genre,
            "director": director,
            "lead_actor": lead_actor,
            "studio": studio,
            "release_year": year,
            "release_month": month,
            "budget_usd": round(budget, 2),
            "revenue_usd": round(revenue, 2),
            "imdb_rating": round(float(rating), 1),
            "runtime_min": runtime,
            "vote_count": votes,
        })

    df = pd.DataFrame(rows)

    # ---- intentionally mess the data up a bit, like a real scrape would be ----
    dupe_rows = df.sample(frac=0.03, random_state=1)
    df = pd.concat([df, dupe_rows], ignore_index=True)

    for col in ["budget_usd", "imdb_rating", "runtime_min", "studio"]:
        null_idx = df.sample(frac=0.02, random_state=RNG.integers(0, 10_000)).index
        df.loc[null_idx, col] = np.nan

    # inconsistent casing / whitespace to simulate messy scraped text
    mask = df.sample(frac=0.1, random_state=7).index
    df.loc[mask, "genre"] = df.loc[mask, "genre"].str.upper()
    mask2 = df.sample(frac=0.05, random_state=8).index
    df.loc[mask2, "studio"] = " " + df.loc[mask2, "studio"].astype(str) + "  "

    df = df.sample(frac=1.0, random_state=3).reset_index(drop=True)  # shuffle
    return df


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    df = generate()
    out_path = out_dir / "movies_raw.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
