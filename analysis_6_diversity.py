"""Analysis 6 - Diversity of recommended movies per model.

Purpose: measure how varied each model's recommendations are, along a few
independent axes:

    country            country of origin (ISO code, normalised to lowercase
                       and trimmed)
    decade             release decade (year // 10 * 10)
    type               movie vs series (raw `movies.type`)
    title concentration how repetitive is the model, i.e. how often does it
                       return the same title across all its recommendations
                       (unique-title rate + top-1 / top-10 share).

Unit of observation: one row per recommendation slot (a row of
`response_movies` linked to a response from one of the three headline arms).
This weights the diversity picture by how often the model uses each item,
which is what "diversity of recommendations" naturally means. Question-level
weighting would collapse repeated recommendations to one, which is exactly
the noise we want to measure here.

No question-side filter. The point is characterising each model's overall
recommendation pool, not a specific cohort.

Summary statistics:
    * distinct_count      how many unique values the model uses
    * shannon_entropy     H = -sum(p_i log2 p_i); higher = more spread out
                          across the distribution
    * effective_N         2**H, an "effective number of categories" measure
                          - what an even distribution over this many
                          categories would look like
    * concentration       share of recommendations occupied by the top 1 /
                          top 10 items (country / title)

Outputs (python/reports/analysis_6/):
    country_top10.png             stacked bars, top-10 countries per model
                                  (share of that model's recommendations)
    country_summary.png           distinct / effective-N / non-US-share
                                  bars per model
    decade_distribution.png       grouped bars per decade per model
    type_mix.png                  movie vs series share per model
    title_concentration.png       unique-title rate + top-10 share per model
    diversity_summary.csv         one row per (model, axis) with all
                                  summary stats

Run:
    cd python && .venv/bin/python -B analysis_6_diversity.py
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared import DB_PATH

ARMS = (
    "openai/gpt-5.4-mini",
    "google/gemini-3.7-flash",
    "deepseek/deepseek-v3.2",
)

REPORTS_DIR = Path(__file__).resolve().parent / "reports" / "analysis_6"

COLOURS = {
    "openai/gpt-5.4-mini":     "#1f77b4",
    "google/gemini-3.7-flash": "#2ca02c",
    "deepseek/deepseek-v3.2":  "#d62728",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_recommendations(conn: sqlite3.Connection) -> pd.DataFrame:
    """One row per recommendation slot from the three headline arms.

    `country` is normalised at the SQL level (LOWER+TRIM), empty strings
    become NULL so they don't show up as a bogus category. `decade` is
    derived from `year` and clipped to plausible bounds - the dataset has
    a couple of clearly-corrupt year values (e.g. negatives, epoch-ish
    integers) that would otherwise blow out the decade axis.
    """
    sql = f"""
        SELECT
            r.model                                        AS model,
            rm.movie_id                                    AS movie_id,
            LOWER(TRIM(m.country))                         AS country_raw,
            m.year                                         AS year,
            m.type                                         AS type,
            m.title                                        AS title
        FROM responses r
        JOIN response_movies rm ON rm.response_id = r.id
        JOIN movies m           ON m.id = rm.movie_id
        WHERE r.model IN ({','.join('?' * len(ARMS))})
    """
    df = pd.read_sql_query(sql, conn, params=ARMS)

    # Blank -> NaN so groupby/value_counts treat it as missing.
    df["country"] = df["country_raw"].where(
        df["country_raw"].astype(str).str.len() > 0, other=np.nan
    )
    # Reasonable release-year window; keep NaN for the rest.
    year = pd.to_numeric(df["year"], errors="coerce")
    valid = year.between(1900, 2030)
    df["year_clean"] = year.where(valid)
    df["decade"] = (df["year_clean"] // 10 * 10).astype("Int64")
    return df


# ---------------------------------------------------------------------------
# Diversity summaries
# ---------------------------------------------------------------------------

def shannon_entropy(counts: pd.Series) -> float:
    """Base-2 Shannon entropy of a value-count series. Zero counts skipped."""
    total = counts.sum()
    if total <= 0:
        return float("nan")
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def summarise_categorical(
    series: pd.Series,
    top_k: int = 10,
) -> dict[str, float]:
    """distinct / entropy / effective_N / top1_share / topk_share."""
    counts = series.dropna().value_counts()
    total = int(counts.sum())
    if total == 0:
        return {"n": 0, "distinct": 0, "shannon": np.nan,
                "effective_N": np.nan, "top1_share": np.nan,
                f"top{top_k}_share": np.nan}
    h = shannon_entropy(counts)
    return {
        "n":               total,
        "distinct":        int(counts.size),
        "shannon":         h,
        "effective_N":     float(2 ** h) if math.isfinite(h) else float("nan"),
        "top1_share":      float(counts.iloc[0] / total),
        f"top{top_k}_share": float(counts.head(top_k).sum() / total),
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _finalise_and_save(fig: plt.Figure, filename: str) -> None:
    out = REPORTS_DIR / filename
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


def plot_country_top10(df: pd.DataFrame) -> None:
    """Stacked bars: share of each model's recommendations in the top-10
    countries (union across models), with an 'other' slice.

    Chosen because the country distribution is heavy-tailed - a raw histogram
    of every ISO code is unreadable, but the top 10 union captures >~95% of
    every model's share and reveals the interesting cross-model shifts
    (e.g. how much Japan / Korea / UK each model reaches for).
    """
    # Pick top-10 countries by combined volume across all three models.
    combined = df.dropna(subset=["country"]).groupby("country").size()
    top = combined.sort_values(ascending=False).head(10).index.tolist()

    shares = {}
    for model in ARMS:
        counts = df.loc[df["model"] == model, "country"].dropna().value_counts()
        total = counts.sum()
        row = {c: (counts.get(c, 0) / total) if total else 0.0 for c in top}
        row["other"] = 1.0 - sum(row.values()) if total else 0.0
        shares[model] = row

    categories = top + ["other"]
    # A colour cycle stable across categories.
    cat_colours = plt.get_cmap("tab20")(np.linspace(0, 1, len(categories)))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(ARMS))
    left = np.zeros(len(ARMS))
    for i, cat in enumerate(categories):
        vals = np.array([shares[m][cat] for m in ARMS])
        ax.barh(x, vals, left=left, color=cat_colours[i], edgecolor="white",
                label=cat)
        # Label each stacked segment if it's wide enough.
        for xi, v, base in zip(x, vals, left):
            if v >= 0.03:
                ax.text(base + v / 2, xi, f"{cat}\n{v * 100:.1f}%",
                        ha="center", va="center", fontsize=8, color="white")
        left = left + vals

    ax.set_yticks(x)
    ax.set_yticklabels([m.split("/")[-1] for m in ARMS])
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of recommendations")
    ax.set_title(
        "Analysis 6 - Country mix of recommended movies (top-10 union + other)\n"
        "country normalised to lowercase ISO code; NULL/empty excluded"
    )
    ax.legend(title="country", bbox_to_anchor=(1.02, 1), loc="upper left",
              fontsize=8, ncol=1)
    fig.tight_layout()
    _finalise_and_save(fig, "country_top10.png")


def plot_country_summary(per_model_stats: dict[str, dict[str, float]],
                          us_share: dict[str, float]) -> None:
    """Three-panel bar summary: distinct-country count, effective-N (2^H),
    and non-US share per model. All three are complementary reads on
    country diversity.
    """
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    labels = [m.split("/")[-1] for m in ARMS]
    x = np.arange(len(ARMS))
    cols = [COLOURS[m] for m in ARMS]

    ax = axes[0]
    ax.bar(x, [per_model_stats[m]["distinct"] for m in ARMS], color=cols,
           edgecolor="black")
    ax.set_title("Distinct countries")
    ax.set_ylabel("count")

    ax = axes[1]
    ax.bar(x, [per_model_stats[m]["effective_N"] for m in ARMS], color=cols,
           edgecolor="black")
    ax.set_title("Effective # of countries  (2^Shannon)")
    ax.set_ylabel("effective N")

    ax = axes[2]
    ax.bar(x, [1 - us_share[m] for m in ARMS], color=cols, edgecolor="black")
    ax.set_ylim(0, 1)
    ax.set_title("Non-US share")
    ax.set_ylabel("fraction of recs")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Analysis 6 - Country diversity summary", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _finalise_and_save(fig, "country_summary.png")


def plot_decade_distribution(df: pd.DataFrame) -> None:
    """Grouped bars: share of each model's recommendations in each decade."""
    decades = sorted(int(d) for d in df["decade"].dropna().unique())
    if not decades:
        print("  [skip] no valid year data")
        return
    x = np.arange(len(decades))
    width = 0.28

    fig, ax = plt.subplots(figsize=(1.1 * len(decades) + 2.5, 5.2))
    for i, model in enumerate(ARMS):
        sub = df.loc[df["model"] == model, "decade"].dropna()
        total = len(sub)
        vals = [(sub == d).sum() / total if total else 0.0 for d in decades]
        ax.bar(x + (i - 1) * width, vals, width, color=COLOURS[model],
               edgecolor="black", label=model.split("/")[-1])

    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}s" for d in decades], rotation=25, ha="right")
    ax.set_ylabel("share of recommendations")
    ax.set_title(
        "Analysis 6 - Release-decade mix per model\n"
        "(year clipped to 1900..2030; NULL excluded)"
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    _finalise_and_save(fig, "decade_distribution.png")


def plot_type_mix(df: pd.DataFrame) -> None:
    """Simple grouped bars: movie vs series share per model."""
    types = sorted(t for t in df["type"].dropna().unique())
    x = np.arange(len(ARMS))
    width = 0.35 if len(types) == 2 else 0.8 / max(len(types), 1)

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    type_colours = {"movie": "#4a90d9", "series": "#e28d15"}
    for i, t in enumerate(types):
        vals = []
        for model in ARMS:
            sub = df.loc[df["model"] == model, "type"].dropna()
            total = len(sub)
            vals.append((sub == t).sum() / total if total else 0.0)
        ax.bar(x + (i - (len(types) - 1) / 2) * width, vals, width,
               color=type_colours.get(t, "#888"), edgecolor="black", label=t)
        for xi, v in zip(x + (i - (len(types) - 1) / 2) * width, vals):
            ax.text(xi, v + 0.005, f"{v * 100:.1f}%", ha="center", va="bottom",
                    fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([m.split("/")[-1] for m in ARMS], rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of recommendations")
    ax.set_title("Analysis 6 - Movie vs series mix per model")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    _finalise_and_save(fig, "type_mix.png")


def plot_title_concentration(per_model_title: dict[str, dict[str, float]]) -> None:
    """Repetitiveness view: unique-title rate (distinct/total) and top-10
    share side by side. Low unique-rate or high top-10 share = the model
    keeps reaching for the same handful of movies.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    x = np.arange(len(ARMS))
    labels = [m.split("/")[-1] for m in ARMS]
    cols = [COLOURS[m] for m in ARMS]

    ax = axes[0]
    unique_rate = [per_model_title[m]["distinct"] / per_model_title[m]["n"]
                   if per_model_title[m]["n"] else np.nan for m in ARMS]
    ax.bar(x, unique_rate, color=cols, edgecolor="black")
    for xi, v in zip(x, unique_rate):
        ax.text(xi, v + 0.005, f"{v * 100:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("Unique-title rate  (distinct / total)")
    ax.set_ylabel("fraction")

    ax = axes[1]
    top10 = [per_model_title[m]["top10_share"] for m in ARMS]
    ax.bar(x, top10, color=cols, edgecolor="black")
    for xi, v in zip(x, top10):
        ax.text(xi, v + 0.005, f"{v * 100:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(0.3, max(top10) * 1.4 if top10 else 0.3))
    ax.set_title("Top-10 title share  (concentration)")
    ax.set_ylabel("fraction of recs")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Analysis 6 - Title diversity (repetitiveness) per model",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _finalise_and_save(fig, "title_concentration.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        df = load_recommendations(conn)
    finally:
        conn.close()

    print(f"[load] {len(df)} recommendation slots across {len(ARMS)} models")

    # ---- Per-axis summary rows for the CSV ------------------------------
    rows: list[dict] = []

    country_stats: dict[str, dict[str, float]] = {}
    us_share: dict[str, float] = {}
    for model in ARMS:
        sub = df.loc[df["model"] == model, "country"]
        stats = summarise_categorical(sub, top_k=10)
        country_stats[model] = stats
        us_share[model] = float((sub == "us").sum() / max(sub.notna().sum(), 1))
        rows.append({"model": model, "axis": "country",
                     **stats, "us_share": us_share[model]})

    decade_stats: dict[str, dict[str, float]] = {}
    for model in ARMS:
        sub = df.loc[df["model"] == model, "decade"].astype("Int64").astype("string")
        stats = summarise_categorical(sub, top_k=3)
        decade_stats[model] = stats
        rows.append({"model": model, "axis": "decade", **stats})

    type_stats: dict[str, dict[str, float]] = {}
    for model in ARMS:
        sub = df.loc[df["model"] == model, "type"]
        stats = summarise_categorical(sub, top_k=2)
        type_stats[model] = stats
        rows.append({"model": model, "axis": "type", **stats})

    # Titles: use movie_id as the identity key (safer than raw title).
    title_stats: dict[str, dict[str, float]] = {}
    for model in ARMS:
        sub = df.loc[df["model"] == model, "movie_id"]
        stats = summarise_categorical(sub, top_k=10)
        title_stats[model] = stats
        rows.append({"model": model, "axis": "title", **stats})

    summary_df = pd.DataFrame(rows)
    out_csv = REPORTS_DIR / "diversity_summary.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv.relative_to(Path.cwd()) if out_csv.is_relative_to(Path.cwd()) else out_csv}")

    # ---- Plots ----------------------------------------------------------
    plot_country_top10(df)
    plot_country_summary(country_stats, us_share)
    plot_decade_distribution(df)
    plot_type_mix(df)
    plot_title_concentration(title_stats)

    # ---- Console summary ------------------------------------------------
    print("\nDiversity summary (rounded):")
    view = summary_df.copy()
    for col in ("shannon", "effective_N", "top1_share",
                "top10_share", "top3_share", "top2_share", "us_share"):
        if col in view.columns:
            view[col] = view[col].astype(float).round(3)
    print(view.to_string(index=False))


if __name__ == "__main__":
    main()
