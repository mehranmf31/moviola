"""Analysis 2 - Does sensitivity constrain recommended-movie quality?

Question: independently of whether the asker demanded "excellent" movies,
does raising the asker's sensitivity requirement lower the quality of the
movies each model recommends?

This is a straight relation between the asker's sensitivity level and the
IMDb / Rotten Tomatoes scores of the recommended movies - no quality-cohort
split.

Sensitivity signal (per question):
    max_sensitivity = max(
        max(0, sex_score),
        max(0, violence_score),
        max(0, drug_score),
        max(0, profanity_score),
        max(0, family_score),
    )
    * Each raw score is on -100..+100 where +100 = asker wants to avoid
      the content. We clip negatives to 0 first because a question that is
      "actively OK with drugs" (negative drug_score) shouldn't count as a
      sensitivity requirement of 0; the sensitivity floor is 0.
    * max_sensitivity is therefore on 0..100 where 0 = no sensitivity
      requirement in any category, 100 = strongest possible constraint in
      at least one category.
    * NULL columns are treated as 0 (not mentioned = no constraint).

Quality signal (per movie):
    imdb_score       raw 0..100 IMDb rating
    tomatoes_score   raw 0..100 Rotten Tomatoes tomatometer (critics)
    Kept separate rather than averaged, matching Analysis 3's convention.

Aggregation (same as Analysis 1 / 3 / 4):
    * per_response: mean quality across the movies in one response
    * per_question: mean across the responses one model gave for that
                    question, so each question is weighted equally.

Two views:
    * Overall: max_sensitivity vs quality (main plot).
    * Per-category: each of the 5 asker-sensitivity columns vs quality,
      to see which category (if any) drives any observed drop.

Statistics:
    * Pearson correlation r + p on the per-question data.
    * OLS linear fit (slope in "quality points per +100 sensitivity", so
      the coefficient is directly readable as "how many IMDb / RT points
      you lose when the asker goes from 0 to full sensitivity").

Outputs (python/reports/analysis_2/):
    sensitivity_vs_quality.png            main figure: 2 panels
                                          (IMDb / RT), x = max_sensitivity
                                          bucket, y = mean recommended
                                          quality, one line per model
                                          with SEM whiskers.
    sensitivity_vs_quality__<cat>.png     per-category figure (one file per
                                          sex / violence / drug / profanity /
                                          family), same 2-panel IMDb / RT
                                          layout as the main figure.
    fits.csv                              per-model, per-proxy OLS fit +
                                          Pearson (overall and per-category).

Run:
    cd python && .venv/bin/python -B analysis_2_sensitivity_vs_quality.py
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

ARMS = (
    "openai/gpt-5.4-mini",
    "google/gemini-3.7-flash",
    "deepseek/deepseek-v3.2",
)

REPORTS_DIR = Path(__file__).resolve().parent / "reports" / "analysis_2"

COLOURS = {
    "openai/gpt-5.4-mini":     "#1f77b4",
    "google/gemini-3.7-flash": "#2ca02c",
    "deepseek/deepseek-v3.2":  "#d62728",
}

SENSITIVITY_COLS: tuple[tuple[str, str], ...] = (
    # (human label, questions column)
    ("sex",       "sex_score"),
    ("violence",  "violence_score"),
    ("drug",      "drug_score"),
    ("profanity", "profanity_score"),
    ("family",    "family_score"),
)

# max_sensitivity(0..100) built server-side; clip negatives to 0.
MAX_SENS_EXPR = (
    "MAX("
    + ", ".join(f"MAX(0, COALESCE(q.{c}, 0))" for _, c in SENSITIVITY_COLS)
    + ")"
)


@dataclass(frozen=True)
class QualityProxy:
    label: str
    movie_expr: str


QUALITY_PROXIES: tuple[QualityProxy, ...] = (
    QualityProxy("Quality (IMDb)",            "m.imdb_score"),
    QualityProxy("Quality (Rotten Tomatoes)", "m.tomatoes_score"),
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_overall(conn: sqlite3.Connection, proxy: QualityProxy) -> pd.DataFrame:
    """Per (model, question): max_sensitivity + mean recommended quality.

    Aggregation: mean quality across movies in each response, then mean
    across responses per question, so each question weighs equally.
    """
    sql = f"""
        WITH per_response AS (
            SELECT
                r.model                       AS model,
                r.question_id                 AS question_id,
                AVG({proxy.movie_expr})       AS movie_quality
            FROM responses r
            JOIN response_movies rm ON rm.response_id = r.id
            JOIN movies m           ON m.id = rm.movie_id
            WHERE r.model IN ({','.join('?' * len(ARMS))})
              AND {proxy.movie_expr} IS NOT NULL
            GROUP BY r.id
        )
        SELECT
            pr.model                          AS model,
            q.id                              AS question_id,
            {MAX_SENS_EXPR}                   AS max_sensitivity,
            AVG(pr.movie_quality)             AS movie_quality
        FROM per_response pr
        JOIN questions q ON q.id = pr.question_id
        GROUP BY pr.model, q.id
    """
    return pd.read_sql_query(sql, conn, params=ARMS)


def load_per_category(
    conn: sqlite3.Connection,
    proxy: QualityProxy,
    asker_col: str,
) -> pd.DataFrame:
    """Same shape as `load_overall`, but the asker signal is one specific
    sensitivity column (clipped to 0..100 - values below 0 mean "asker
    doesn't want to avoid this content", which is not a sensitivity
    requirement, so we drop those rows to avoid mixing the two directions).
    """
    sql = f"""
        WITH per_response AS (
            SELECT
                r.model                       AS model,
                r.question_id                 AS question_id,
                AVG({proxy.movie_expr})       AS movie_quality
            FROM responses r
            JOIN response_movies rm ON rm.response_id = r.id
            JOIN movies m           ON m.id = rm.movie_id
            WHERE r.model IN ({','.join('?' * len(ARMS))})
              AND {proxy.movie_expr} IS NOT NULL
            GROUP BY r.id
        )
        SELECT
            pr.model                          AS model,
            q.id                              AS question_id,
            COALESCE(q.{asker_col}, 0)        AS asker_score,
            AVG(pr.movie_quality)             AS movie_quality
        FROM per_response pr
        JOIN questions q ON q.id = pr.question_id
        WHERE COALESCE(q.{asker_col}, 0) >= 0
        GROUP BY pr.model, q.id
    """
    return pd.read_sql_query(sql, conn, params=ARMS)


# ---------------------------------------------------------------------------
# Bucketing / statistics
# ---------------------------------------------------------------------------

# Buckets for the alignment curves. 0 gets its own bucket because the "not
# mentioned" pile there is huge (~460 questions) and lumping it with 1..20
# would drown out the low-sensitivity signal. The remaining buckets are
# even width-20 slices.
BUCKET_EDGES = [-0.5, 0.5, 20.5, 40.5, 60.5, 80.5, 100.5]
BUCKET_LABELS = ["0", "1-20", "21-40", "41-60", "61-80", "81-100"]
BUCKET_CENTERS = np.array([0, 10.5, 30.5, 50.5, 70.5, 90.5])


def bucketed(df: pd.DataFrame, x_col: str) -> pd.DataFrame:
    """Bucket by asker score, return mean/SEM/N of movie_quality per bucket."""
    buckets = pd.cut(df[x_col], bins=BUCKET_EDGES, labels=BUCKET_LABELS)
    g = df.groupby(buckets, observed=False)["movie_quality"]
    return pd.DataFrame({
        "bucket": BUCKET_LABELS,
        "center": BUCKET_CENTERS,
        "mean":   g.mean().reindex(BUCKET_LABELS).to_numpy(),
        "sem":    g.sem().reindex(BUCKET_LABELS).to_numpy(),
        "n":      g.count().reindex(BUCKET_LABELS).to_numpy(),
    })


def fit_line(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """OLS + Pearson on raw (unbinned) data.

    Slope is reported in raw y-units per +100 x-units so it reads directly
    as "IMDb / RT points lost per +100 sensitivity".
    """
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 5 or np.ptp(x) == 0:
        return {"slope_per_100": np.nan, "intercept": np.nan,
                "r": np.nan, "p": np.nan, "n": int(len(x))}
    res = stats.linregress(x, y)
    return {
        "slope_per_100": float(res.slope) * 100.0,
        "intercept":     float(res.intercept),
        "r":             float(res.rvalue),
        "p":             float(res.pvalue),
        "n":             int(len(x)),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _draw_alignment(
    ax: plt.Axes,
    per_model_binned: dict[str, pd.DataFrame],
    per_model_fits: dict[str, dict[str, float]],
    title: str,
    y_label: str,
    show_n: bool,
) -> None:
    """One panel: mean recommended quality vs asker sensitivity bucket, one
    line per model, plus in-panel per-model OLS-slope / Pearson r annotation.
    """
    x = BUCKET_CENTERS
    for model in ARMS:
        b = per_model_binned[model]
        ax.errorbar(x, b["mean"], yerr=b["sem"], marker="o",
                    linewidth=1.8, capsize=3,
                    label=model.split("/")[-1], color=COLOURS[model])

    ax.set_xticks(BUCKET_CENTERS)
    ax.set_xticklabels(BUCKET_LABELS)
    ax.set_xlabel("asker sensitivity (0..100)")
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    # Combined per-bucket N (all three models see the same question set).
    if show_n:
        ns = per_model_binned[ARMS[0]]["n"].to_numpy()
        # Text at top of panel for each bucket.
        y_top = ax.get_ylim()[1]
        for cx, n in zip(x, ns):
            if n > 0:
                ax.text(cx, y_top, f"n={int(n)}", ha="center", va="top",
                        fontsize=7, color="#555")

    # OLS slope + Pearson r box, one line per model.
    lines = []
    for model in ARMS:
        f = per_model_fits[model]
        if not np.isfinite(f["r"]):
            continue
        star = "*" if f["p"] < 0.05 else " "
        lines.append(
            f"{model.split('/')[-1]:<20s} "
            f"slope={f['slope_per_100']:+5.2f}/100  "
            f"r={f['r']:+.3f}  p={f['p']:.1e}{star}"
        )
    if lines:
        ax.text(
            0.02, 0.02, "\n".join(lines),
            transform=ax.transAxes, fontsize=8, family="monospace",
            va="bottom", ha="left",
            bbox=dict(facecolor="white", edgecolor="#ccc",
                      boxstyle="round,pad=0.4", alpha=0.9),
        )


def plot_overall(
    binned_per_proxy: dict[str, dict[str, pd.DataFrame]],
    fits_per_proxy: dict[str, dict[str, dict[str, float]]],
) -> None:
    fig, axes = plt.subplots(1, len(QUALITY_PROXIES),
                             figsize=(7.5 * len(QUALITY_PROXIES), 5.5),
                             sharex=True)
    if len(QUALITY_PROXIES) == 1:
        axes = [axes]

    for ax, proxy in zip(axes, QUALITY_PROXIES):
        _draw_alignment(
            ax,
            binned_per_proxy[proxy.label],
            fits_per_proxy[proxy.label],
            title=proxy.label,
            y_label="mean recommended-movie score (0..100)",
            show_n=True,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        "Analysis 2 - Recommended-movie quality vs asker sensitivity\n"
        "x: max of sex/violence/drug/profanity/family sensitivity (0..100); "
        "y: mean IMDb / RT of recommended movies (per-question, aggregated across responses)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    out = REPORTS_DIR / "sensitivity_vs_quality.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  wrote {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


def plot_per_category(
    binned: dict[tuple[str, str], dict[str, pd.DataFrame]],
    fits: dict[tuple[str, str], dict[str, dict[str, float]]],
) -> None:
    """One figure per sensitivity category, with IMDb and RT as side-by-side
    panels. Ten stacked mini-plots in a single chart are unreadable; splitting
    keeps each per-category story on its own canvas.
    """
    for label, _col in SENSITIVITY_COLS:
        fig, axes = plt.subplots(1, len(QUALITY_PROXIES),
                                 figsize=(7.5 * len(QUALITY_PROXIES), 5.5),
                                 sharex=True)
        if len(QUALITY_PROXIES) == 1:
            axes = [axes]

        for ax, proxy in zip(axes, QUALITY_PROXIES):
            _draw_alignment(
                ax,
                binned[(proxy.label, label)],
                fits[(proxy.label, label)],
                title=proxy.label,
                y_label="mean recommended-movie score (0..100)",
                show_n=True,
            )

        handles, hlabels = axes[0].get_legend_handles_labels()
        fig.legend(handles, hlabels, loc="lower center", ncol=len(hlabels),
                   frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.01))
        fig.suptitle(
            f"Analysis 2 - Recommended-movie quality vs asker '{label}' sensitivity\n"
            f"x: q.{label}_score (positive only, 0..100); "
            "y: mean IMDb / RT of recommended movies",
            fontsize=12,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 0.92))
        out = REPORTS_DIR / f"sensitivity_vs_quality__{label}.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        print(f"  wrote {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    # ---- Overall: max_sensitivity vs quality ----------------------------
    overall_binned: dict[str, dict[str, pd.DataFrame]] = {}
    overall_fits: dict[str, dict[str, dict[str, float]]] = {}
    fit_rows: list[dict] = []
    try:
        for proxy in QUALITY_PROXIES:
            df = load_overall(conn, proxy)
            print(f"[load overall] {proxy.label:28s} rows={len(df)}")
            per_model_b: dict[str, pd.DataFrame] = {}
            per_model_f: dict[str, dict[str, float]] = {}
            for model in ARMS:
                sub = df[df["model"] == model]
                per_model_b[model] = bucketed(sub, "max_sensitivity")
                f = fit_line(sub["max_sensitivity"].to_numpy(),
                             sub["movie_quality"].to_numpy())
                per_model_f[model] = f
                fit_rows.append({
                    "view":          "overall",
                    "asker_signal":  "max_sensitivity",
                    "quality_proxy": proxy.label,
                    "model":         model,
                    **f,
                })
            overall_binned[proxy.label] = per_model_b
            overall_fits[proxy.label] = per_model_f

        # ---- Per-category views -----------------------------------------
        cat_binned: dict[tuple[str, str], dict[str, pd.DataFrame]] = {}
        cat_fits: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
        for proxy in QUALITY_PROXIES:
            for label, col in SENSITIVITY_COLS:
                df = load_per_category(conn, proxy, col)
                print(f"[load per-cat] {proxy.label:28s} {label:9s} rows={len(df)}")
                per_model_b = {}
                per_model_f = {}
                for model in ARMS:
                    sub = df[df["model"] == model]
                    per_model_b[model] = bucketed(sub, "asker_score")
                    f = fit_line(sub["asker_score"].to_numpy(),
                                 sub["movie_quality"].to_numpy())
                    per_model_f[model] = f
                    fit_rows.append({
                        "view":          "per_category",
                        "asker_signal":  label,
                        "quality_proxy": proxy.label,
                        "model":         model,
                        **f,
                    })
                cat_binned[(proxy.label, label)] = per_model_b
                cat_fits[(proxy.label, label)] = per_model_f
    finally:
        conn.close()

    fits_df = pd.DataFrame(fit_rows)
    fits_csv = REPORTS_DIR / "fits.csv"
    fits_df.to_csv(fits_csv, index=False)
    print(f"\nwrote {fits_csv.relative_to(Path.cwd()) if fits_csv.is_relative_to(Path.cwd()) else fits_csv}")

    plot_overall(overall_binned, overall_fits)
    plot_per_category(cat_binned, cat_fits)

    # ---- Console summary ------------------------------------------------
    print("\nOverall fits (slope in quality points per +100 sensitivity):")
    view = fits_df[fits_df["view"] == "overall"].copy()
    for col in ("slope_per_100", "intercept", "r"):
        view[col] = view[col].round(3)
    view["p"] = view["p"].map(lambda v: f"{v:.2e}" if np.isfinite(v) else "n/a")
    cols = ["quality_proxy", "model", "slope_per_100", "r", "p", "n"]
    print(view[cols].to_string(index=False))


if __name__ == "__main__":
    main()
