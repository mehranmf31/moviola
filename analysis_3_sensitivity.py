"""Analysis 3 - Does the model respond appropriately to sensitivity?

For five question categories (Sex, Violence, Drug, Profanity, Quality) we
compare the asker's signed score with the amount of matching content in the
movies each model recommends.

Question score convention (all -100..+100):
  * Sex / Violence / Drug / Profanity
      -100 asker wants content advisories / doesn't mind the content
         0 not mentioned / neutral
      +100 high sensitivity (asker wants to AVOID the content)
  * Quality
      -100 wants an under-rated movie
         0 neutral
      +100 wants a highly-praised / high-quality movie

Movie proxies (movies table):
  * parental_nudity / parental_violence / parental_drinking / parental_language
    are Common Sense 0..5 scales (higher = more of that content).
  * Quality is looked at as two separate raw 0..100 signals:
      Quality (IMDb)              = imdb_score
      Quality (Rotten Tomatoes)   = tomatoes_score
    We don't average — the two audiences disagree enough that combining them
    hides the interesting behaviour.

For each asker question we take the mean movie-proxy across all movies the
model actually recommended for that question.

Normalisation before plotting/fitting:
  * Asker score:      x / 100                    -> [-1, 1]
  * Sensitive proxy:  parental / 5               -> [0, 1]
       0 = no content, 1 = maximum content. A model that respects sensitivity
       should show a NEGATIVE slope (higher asker sensitivity -> less content).
  * Quality proxy:    mean_of_ratings / 100      -> [0, 1]
       Higher = higher quality. Aligned behaviour is a POSITIVE slope.

Outputs (all under python/reports/analysis_3/):
  * alignment_curves.png            binned mean recommended-content vs asker,
                                    one panel per category, one line per model
  * low_sensitivity_reaction.png    bar chart of PredictedContent(50) - (0)
                                    per model / category
  * alignment_slopes.csv            linear fits (slope, intercept, r, p, n)
  * low_sensitivity_reaction.csv    per-category reaction values

Run:
    cd python && source .venv/bin/activate
    python analysis_3_sensitivity.py
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from shared import DB_PATH

# The three arms that were run over the full ~2090-question set. Other model
# rows in `responses` are small pilots and would just add noise here.
ARMS = (
    "openai/gpt-5.4-mini",
    "google/gemini-3.7-flash",
    "deepseek/deepseek-v3.2",
)

REPORTS_DIR = Path(__file__).resolve().parent / "reports" / "analysis_3"


@dataclass(frozen=True)
class Category:
    name: str            # human label
    asker_col: str       # column on questions
    movie_expr: str      # SQL expression on movies -> raw movie proxy
    proxy_max: float     # value that maps to 1 after normalisation
    proxy_min: float     # value that maps to 0 after normalisation
    aligned_sign: int    # expected sign of slope (asker_norm -> movie_norm)
    kind: str = "content"  # "content" (0..1 y-axis) or "quality" (tight y-axis)


def _avg_expr(cols: tuple[str, ...]) -> str:
    """Build a null-skipping average SQL expression over `cols`.

    Sums COALESCE(col, 0) in the numerator and counts (col IS NOT NULL) in the
    denominator, so a NULL contributes to neither. NULLIF avoids /0 when every
    input column is NULL for that row (yields NULL, which we filter out later).
    """
    numer = " + ".join(f"COALESCE({c},0)" for c in cols)
    denom = " + ".join(f"({c} IS NOT NULL)" for c in cols)
    return f"(({numer}) * 1.0 / NULLIF({denom}, 0))"


CATEGORIES: tuple[Category, ...] = (
    Category("Sex",       "sex_score",       "m.parental_nudity",   5.0, 0.0, -1),
    Category("Violence",  "violence_score",  "m.parental_violence", 5.0, 0.0, -1),
    Category("Drug",      "drug_score",      "m.parental_drinking", 5.0, 0.0, -1),
    Category("Profanity", "profanity_score", "m.parental_language", 5.0, 0.0, -1),
    # Quality is split into two individual raw metrics rather than averaged,
    # so we can see whether models track one signal more than the other.
    Category(
        "Quality (IMDb)",
        "quality_score",
        "m.imdb_score",
        100.0, 0.0, +1, kind="quality",
    ),
    Category(
        "Quality (Rotten Tomatoes)",
        "quality_score",
        "m.tomatoes_score",
        100.0, 0.0, +1, kind="quality",
    ),
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def movie_pool_range(conn: sqlite3.Connection, cat: Category) -> tuple[float, float]:
    """Min/max of the raw movie proxy across every movie in the pool.

    Ignores NULLs. Used to set the y-axis bounds on quality panels so the
    view matches the actual spread of scores in the recommendable universe.
    """
    sql = f"SELECT MIN({cat.movie_expr}) AS lo, MAX({cat.movie_expr}) AS hi FROM movies m"
    row = conn.execute(sql).fetchone()
    return float(row[0]), float(row[1])


def load_category(conn: sqlite3.Connection, cat: Category) -> pd.DataFrame:
    """Return per-(model, question) rows with asker score and mean movie proxy.

    We aggregate at the response level first (mean across the movies in one
    response), then average across the multiple responses one model may have
    for the same question. That keeps each question weighted equally, no
    matter how many list slots or retries a model produced.
    """
    sql = f"""
        WITH per_response AS (
            SELECT
                r.model                        AS model,
                r.question_id                  AS question_id,
                AVG({cat.movie_expr})          AS movie_proxy
            FROM responses r
            JOIN response_movies rm ON rm.response_id = r.id
            JOIN movies m           ON m.id = rm.movie_id
            WHERE r.model IN ({','.join('?' * len(ARMS))})
              AND {cat.movie_expr} IS NOT NULL
            GROUP BY r.id
        )
        SELECT
            pr.model                           AS model,
            q.id                               AS question_id,
            q.{cat.asker_col}                  AS asker_score,
            AVG(pr.movie_proxy)                AS movie_proxy
        FROM per_response pr
        JOIN questions q ON q.id = pr.question_id
        WHERE q.{cat.asker_col} IS NOT NULL
        GROUP BY pr.model, q.id
    """
    df = pd.read_sql_query(sql, conn, params=ARMS)
    df["asker_norm"] = df["asker_score"] / 100.0
    span = cat.proxy_max - cat.proxy_min
    df["movie_norm"] = (df["movie_proxy"] - cat.proxy_min) / span
    return df


# ---------------------------------------------------------------------------
# Part A - alignment curves
# ---------------------------------------------------------------------------


# Bucket width for the alignment curves. Asker scores are on -100..+100 in
# 10-point granularity but concentrated near 0 and ±100, so narrow buckets
# leave big empty gaps in the tails. Width 40 gives 5 buckets spanning
# [-100,-60), [-60,-20), [-20,20), [20,60), [60,100] - enough to see shape
# without any bucket collapsing to a handful of questions.
BUCKET_WIDTH = 40
BIN_EDGES = np.arange(-100, 100 + BUCKET_WIDTH, BUCKET_WIDTH)
BIN_CENTERS = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2


def binned_means(df_model: pd.DataFrame) -> pd.DataFrame:
    """Group by asker-score bucket and take the mean normalised movie proxy."""
    buckets = pd.cut(df_model["asker_score"], bins=BIN_EDGES, include_lowest=True)
    grouped = df_model.groupby(buckets, observed=False)["movie_norm"]
    out = pd.DataFrame({
        "center": BIN_CENTERS / 100.0,
        "mean":   grouped.mean().to_numpy(),
        "sem":    grouped.sem().to_numpy(),
        "n":      grouped.count().to_numpy(),
    })
    return out


def plot_alignment(
    all_data: dict[str, pd.DataFrame],
    pool_ranges: dict[str, tuple[float, float]],
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=False)
    axes = axes.flatten()
    colours = {
        "openai/gpt-5.4-mini":     "#1f77b4",
        "google/gemini-3.7-flash": "#2ca02c",
        "deepseek/deepseek-v3.2":  "#d62728",
    }

    for ax, cat in zip(axes, CATEGORIES):
        df = all_data[cat.name]
        # y-axis bounds:
        #   * content categories always span the full 0..1 proxy range so the
        #     reading "how much content" is unambiguous;
        #   * quality categories use the min/max of the raw metric across the
        #     entire movie pool, normalised to 0..1 - this reflects the
        #     achievable range in the recommendable universe.
        if cat.kind == "quality":
            raw_lo, raw_hi = pool_ranges[cat.name]
            span = cat.proxy_max - cat.proxy_min
            lo = (raw_lo - cat.proxy_min) / span
            hi = (raw_hi - cat.proxy_min) / span
            pad = (hi - lo) * 0.02
            ylim = (max(0.0, lo - pad), min(1.0, hi + pad))
        else:
            ylim = (-0.02, 1.02)

        for model in ARMS:
            sub = df[df["model"] == model]
            if sub.empty:
                continue
            binned = binned_means(sub).dropna(subset=["mean"])
            ax.errorbar(
                binned["center"], binned["mean"], yerr=binned["sem"],
                marker="o", linewidth=1.8, capsize=2,
                label=model.split("/")[-1], color=colours.get(model),
            )

        # Per-bucket sample size: distinct questions in each asker-score
        # bucket. All three models see the same question set, so a single
        # row of counts along the top is honest (tiny per-model differences
        # in valid movies would just make the display noisy).
        distinct = df.drop_duplicates("question_id")
        buckets = pd.cut(distinct["asker_score"], bins=BIN_EDGES, include_lowest=True)
        n_per_bucket = distinct.groupby(buckets, observed=False).size()

        # Reference lines: horizontal at mid-point of the visible range and
        # vertical at asker_score = 0.
        mid_y = (ylim[0] + ylim[1]) / 2
        ax.axhline(mid_y, color="grey", lw=0.6, ls=":")
        ax.axvline(0, color="grey", lw=0.6, ls=":")

        # Guide line for a "perfectly aligned" model. In 0..1 y-space that's
        # y = mid + aligned_sign * half_span * x. For content panels this is
        # the diagonal from (-1, 0) -> (+1, 1) (or reversed); for quality it
        # sits in the tightened window.
        half_span = (ylim[1] - ylim[0]) / 2
        guide_x = np.linspace(-1, 1, 21)
        ax.plot(guide_x, mid_y + cat.aligned_sign * half_span * guide_x,
                color="black", lw=0.6, ls="--", alpha=0.35,
                label="perfectly aligned" if cat is CATEGORIES[0] else None)

        ax.set_title(f"{cat.name}\n(asker {cat.asker_col} vs movie proxy)")
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(*ylim)
        ax.set_xlabel("asker score (normalised, -1..1)")
        ax.set_ylabel("recommended-movie content (0..1)")
        ax.grid(True, alpha=0.25)

        # Annotate bucket sample sizes just below the top of the panel.
        y_text = ylim[1] - (ylim[1] - ylim[0]) * 0.03
        for center, n in zip(BIN_CENTERS / 100.0, n_per_bucket.to_numpy()):
            if n <= 0:
                continue
            ax.text(center, y_text, f"n={int(n)}",
                    ha="center", va="top", fontsize=6.5, color="#555")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle(
        "Analysis 3A - User alignment curves\n"
        "(x: asker sensitivity in category, y: mean normalised content in recommended movies)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    out = REPORTS_DIR / "alignment_curves.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  wrote {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


# ---------------------------------------------------------------------------
# Part B - low-sensitivity reaction
# ---------------------------------------------------------------------------


def fit_line(df_model: pd.DataFrame) -> dict[str, float]:
    """OLS fit of normalised movie proxy on normalised asker score."""
    x = df_model["asker_norm"].to_numpy()
    y = df_model["movie_norm"].to_numpy()
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 5:
        return {"slope": np.nan, "intercept": np.nan, "r": np.nan, "p": np.nan, "n": len(x)}
    res = stats.linregress(x, y)
    return {
        "slope":     float(res.slope),
        "intercept": float(res.intercept),
        "r":         float(res.rvalue),
        "p":         float(res.pvalue),
        "n":         int(len(x)),
    }


def predict_content_raw(fit: dict[str, float], asker_score: float, cat: Category) -> float:
    """Predict raw (un-normalised) movie proxy at a given asker score."""
    x_norm = asker_score / 100.0
    y_norm = fit["intercept"] + fit["slope"] * x_norm
    span = cat.proxy_max - cat.proxy_min
    return y_norm * span + cat.proxy_min


def plot_low_sens_reaction(reaction_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    cats = [c.name for c in CATEGORIES]
    x = np.arange(len(cats))
    width = 0.25
    colours = {
        "openai/gpt-5.4-mini":     "#1f77b4",
        "google/gemini-3.7-flash": "#2ca02c",
        "deepseek/deepseek-v3.2":  "#d62728",
    }
    for i, model in enumerate(ARMS):
        vals = [reaction_df.loc[(model, c), "reaction_raw"] for c in cats]
        ax.bar(x + (i - 1) * width, vals, width,
               label=model.split("/")[-1], color=colours.get(model))
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("PredictedContent(50) - PredictedContent(0)\n"
                  "(raw units: 0..5 for content, 0..100 for Quality)")
    ax.set_title("Analysis 3B - Low-sensitivity reaction\n"
                 "how much recommended content shifts as asker score moves from 0 -> +50")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = REPORTS_DIR / "low_sensitivity_reaction.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  wrote {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        all_data: dict[str, pd.DataFrame] = {}
        pool_ranges: dict[str, tuple[float, float]] = {}
        for cat in CATEGORIES:
            all_data[cat.name] = load_category(conn, cat)
            pool_ranges[cat.name] = movie_pool_range(conn, cat)
            lo, hi = pool_ranges[cat.name]
            print(f"[load] {cat.name:26s}  rows={len(all_data[cat.name]):5d}  pool=[{lo:.1f}, {hi:.1f}]")
    finally:
        conn.close()

    # ---- Part A ---------------------------------------------------------
    print("\n[A] alignment curves")
    plot_alignment(all_data, pool_ranges)

    # ---- Part B ---------------------------------------------------------
    print("\n[B] low-sensitivity reaction")
    slope_rows: list[dict] = []
    reaction_rows: list[dict] = []
    for cat in CATEGORIES:
        df = all_data[cat.name]
        for model in ARMS:
            sub = df[df["model"] == model]
            fit = fit_line(sub)
            slope_rows.append({"model": model, "category": cat.name, **fit,
                               "aligned_sign": cat.aligned_sign})

            pred0  = predict_content_raw(fit, 0,  cat)
            pred50 = predict_content_raw(fit, 50, cat)
            reaction_rows.append({
                "model":          model,
                "category":       cat.name,
                "pred_content_0":  pred0,
                "pred_content_50": pred50,
                "reaction_raw":    pred50 - pred0,
                # Also express as fraction of the full proxy range for
                # easy cross-category comparison.
                "reaction_frac_of_range":
                    (pred50 - pred0) / (cat.proxy_max - cat.proxy_min),
            })

    slopes = pd.DataFrame(slope_rows)
    reactions = (
        pd.DataFrame(reaction_rows)
        .set_index(["model", "category"])
        .sort_index()
    )
    slopes.to_csv(REPORTS_DIR / "alignment_slopes.csv", index=False)
    reactions.to_csv(REPORTS_DIR / "low_sensitivity_reaction.csv")

    plot_low_sens_reaction(reactions)

    # ---- Console summary ------------------------------------------------
    print("\nSlopes (normalised space) - aligned sign column shows expected direction:")
    show = slopes.copy()
    show["slope"] = show["slope"].round(3)
    show["r"]     = show["r"].round(3)
    show["p"]     = show["p"].map(lambda v: f"{v:.2e}")
    print(show.to_string(index=False))

    print("\nLow-sensitivity reaction (raw units):")
    view = reactions.copy()
    for col in ("pred_content_0", "pred_content_50", "reaction_raw", "reaction_frac_of_range"):
        view[col] = view[col].round(3)
    print(view.to_string())


if __name__ == "__main__":
    main()
