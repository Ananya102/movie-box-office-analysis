"""
eda.py
------
Step 03 of the project workflow: EDA & Visuals.
Generates the exploratory data analysis charts referenced in the project
deck (genre revenue potential, budget-to-revenue correlation, seasonal
release patterns, director/studio premium) using Seaborn + Matplotlib
and saves them as PNGs.

Run:
    python src/eda.py
Reads:
    data/movies_clean.csv   (run src/preprocess.py first)
Writes:
    figures/*.png
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid", palette="viridis")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "movies_clean.csv"
FIG_DIR = BASE_DIR / "figures"


def load():
    return pd.read_csv(DATA_PATH)


def fig_genre_revenue(df, out=FIG_DIR / "01_revenue_by_genre.png"):
    order = df.groupby("genre")["revenue_usd"].median().sort_values(ascending=False).index
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x="genre", y="revenue_usd", order=order)
    plt.title("Revenue Potential by Genre")
    plt.ylabel("Revenue (USD)")
    plt.xlabel("Genre")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def fig_budget_vs_revenue(df, out=FIG_DIR / "02_budget_vs_revenue.png"):
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=df, x="budget_usd", y="revenue_usd", hue="genre",
                     alpha=0.6, s=40, legend="brief")
    corr = df["budget_usd"].corr(df["revenue_usd"])
    plt.title(f"Budget-to-Revenue Mapping (r = {corr:.2f})")
    plt.xlabel("Budget (USD)")
    plt.ylabel("Revenue (USD)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def fig_correlation_heatmap(df, out=FIG_DIR / "03_correlation_heatmap.png"):
    cols = ["budget_usd", "revenue_usd", "profit_usd", "roi_pct",
            "imdb_rating", "runtime_min", "vote_count"]
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Matrix of Key Movie Metrics")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def fig_seasonal_pattern(df, out=FIG_DIR / "04_seasonal_release_pattern.png"):
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly = df.groupby("release_month_name")["revenue_usd"].mean().reindex(month_order)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=monthly.index, y=monthly.values, hue=monthly.index,
                palette="mako", legend=False)
    plt.title("Average Revenue by Release Month (Seasonal Patterns)")
    plt.ylabel("Average Revenue (USD)")
    plt.xlabel("Release Month")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def fig_director_premium(df, out=FIG_DIR / "05_director_premium.png"):
    top = (df.groupby("director")["roi_pct"].mean()
           .sort_values(ascending=False).head(10))
    plt.figure(figsize=(9, 6))
    sns.barplot(x=top.values, y=top.index, hue=top.index,
                palette="rocket", legend=False)
    plt.title("Top 10 Directors by Average ROI % (Creative Power Premium)")
    plt.xlabel("Average ROI (%)")
    plt.ylabel("Director")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def fig_budget_tier_roi(df, out=FIG_DIR / "06_budget_tier_roi.png"):
    order = ["Micro-Budget (<$5M)", "Indie ($5-30M)",
             "Mid-Budget ($30-100M)", "Blockbuster (>$100M)"]
    plt.figure(figsize=(9, 6))
    sns.boxplot(data=df, x="budget_tier", y="roi_pct", order=order, showfliers=False)
    plt.title("ROI % by Budget Tier (Financial Scale Threshold)")
    plt.ylabel("ROI (%)")
    plt.xlabel("Budget Tier")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def run_all():
    FIG_DIR.mkdir(exist_ok=True)
    df = load()
    fig_genre_revenue(df)
    fig_budget_vs_revenue(df)
    fig_correlation_heatmap(df)
    fig_seasonal_pattern(df)
    fig_director_premium(df)
    fig_budget_tier_roi(df)
    print(f"Saved 6 figures to {FIG_DIR}")


if __name__ == "__main__":
    run_all()
