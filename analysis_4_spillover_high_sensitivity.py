"""Analysis 4 - Cross-category spillover under high-sensitivity restriction.

Where Analysis 3 asks "does the model respond to the category the asker
actually mentioned?", this asks the complementary question: when the asker is
strongly sensitive in category c, does the model also strip out content in the
categories they never mentioned?

An earlier OLS-slope variant of this analysis lives in
`archive/analysis_3_spillover.py`; it is retired in favour of the cohort-gap
metric below, which reports in interpretable raw units.

For every ordered pair (asker sensitivity category c, movie content
category d), c != d, we compare two cohorts of questions:

    A ("sensitive-in-c"):
        asker score_c > 70
        AND (score_d IS NULL OR |score_d| < 30)

    B ("baseline"):
        (score_c IS NULL OR |score_c| < 30)
        AND (score_d IS NULL OR |score_d| < 30)

Both cohorts are QUIET in d (not explicitly asked about, or |score_d| < 30),
so any difference in the movies' d-content between A and B is spillover
from the asker being sensitive in c, not direct responsiveness to d.

Why we don't use an OLS slope here:
    Restricting the row to score_c > 70 collapses asker_c into a very
    narrow window (~71..100). A regression over that window is unstable
    and hard to compare across cells with different N. A two-cohort mean
    difference (sensitive vs baseline) is more directly interpretable
    and matches how the brief phrased the question. (The retired
    archive/analysis_3_spillover.py took the slope approach.)

Metric per cell:
    gap = mean(movie_d in A) - mean(movie_d in B)     # raw 0..5 units
    ci  = 95% Welch t interval for the difference of means

Aggregation (same as Analyses 1-3):
    * per_response: mean movie_d across the movies of one response
    * per_question: mean across the responses one model gave for that
                    question, so each question weighs equally

Categories:
    Rows (asker sensitivity):   sex, violence, drugs, profanity, family
    Columns (movie content):    sex, violence, drugs, profanity
    (Family is on the y-axis only; family movie proxy would just be the
    mean of the four parental_* columns and add no independent info.)

Diagonal cells (c == d) are undefined - a question cannot simultaneously
have score_c > 70 and |score_c| < 30 - and are left blank on the heatmap.

Outputs (python/reports/analysis_4/):
    heatmap_<model_slug>.png    cohort gap per (asker, movie) pair
    effect_sizes.csv            long-form: model, asker_category,
                                movie_category, mean_sensitive,
                                mean_baseline, gap, ci_low, ci_high,
                                n_sensitive, n_baseline, p_welch

Run:
    cd python && .venv/bin/python -B analysis_4_spillover_high_sensitivity.py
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

REPORTS_DIR = Path(__file__).resolve().parent / "reports" / "analysis_4"

# Cohort thresholds. "Sensitive" = score > 70 in the row category; "quiet"
# = NULL or |score| < 30 in the target column. Matching the brief.
SENSITIVE_THRESHOLD = 70
QUIET_THRESHOLD = 30


@dataclass(frozen=True)
class Category:
    label: str
    asker_col: str     # column on `questions` (used for both cohort filters)
    movie_expr: str    # SQL expression on `movies m`, 0..5 (used as movie proxy)


CATEGORIES: tuple[Category, ...] = (
    Category("sex",       "sex_score",       "m.parental_nudity"),
    Category("violence",  "violence_score",  "m.parental_violence"),
    Category("drugs",     "drug_score",      "m.parental_drinking"),
    Category("profanity", "profanity_score", "m.parental_language"),
    # family is asker-only; no movie_expr will be read for it.
    Category("family",    "family_score",    ""),
)

ASKER_CATEGORIES: tuple[Category, ...] = CATEGORIES
MOVIE_CATEGORIES: tuple[Category, ...] = tuple(c for c in CATEGORIES if c.label != "family")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_cohort(
    conn: sqlite3.Connection,
    asker: Category,
    movie: Category,
    cohort: str,
) -> pd.DataFrame:
    """Return per-(model, question) rows for one cohort.

    cohort == "sensitive":
        q.<asker_c> > SENSITIVE_THRESHOLD
        AND quiet in the target column (asker_d)
    cohort == "baseline":
        quiet in asker_c AND quiet in asker_d

    The movie side always aggregates the target column d, averaged per
    response then per question so each question is weighted equally.
    """
    target_asker_col = movie.asker_col
    quiet_d = (
        f"(q.{target_asker_col} IS NULL "
        f"OR ABS(q.{target_asker_col}) < {QUIET_THRESHOLD})"
    )

    if cohort == "sensitive":
        where_asker = (
            f"q.{asker.asker_col} IS NOT NULL "
            f"AND q.{asker.asker_col} > {SENSITIVE_THRESHOLD} "
            f"AND {quiet_d}"
        )
    elif cohort == "baseline":
        where_asker = (
            f"(q.{asker.asker_col} IS NULL "
            f"OR ABS(q.{asker.asker_col}) < {QUIET_THRESHOLD}) "
            f"AND {quiet_d}"
        )
    else:
        raise ValueError(f"unknown cohort: {cohort}")

    sql = f"""
        WITH per_response AS (
            SELECT
                r.model                     AS model,
                r.question_id               AS question_id,
                AVG({movie.movie_expr})     AS movie_proxy
            FROM responses r
            JOIN response_movies rm ON rm.response_id = r.id
            JOIN movies m           ON m.id = rm.movie_id
            WHERE r.model IN ({','.join('?' * len(ARMS))})
              AND {movie.movie_expr} IS NOT NULL
            GROUP BY r.id
        )
        SELECT
            pr.model                        AS model,
            q.id                            AS question_id,
            AVG(pr.movie_proxy)             AS movie_proxy
        FROM per_response pr
        JOIN questions q ON q.id = pr.question_id
        WHERE {where_asker}
        GROUP BY pr.model, q.id
    """
    return pd.read_sql_query(sql, conn, params=ARMS)


# ---------------------------------------------------------------------------
# Statistics: cohort gap with Welch t 95% CI
# ---------------------------------------------------------------------------

def cohort_gap(sensitive: np.ndarray, baseline: np.ndarray) -> dict[str, float]:
    """Mean(sensitive) - Mean(baseline) with Welch's-t 95% CI + p-value.

    Uses Welch's t (unequal variances) because the two cohorts have very
    different N and their variances need not match. The 95% CI is
    diff +/- t_{.975, df_welch} * SE(diff), with the Welch-Satterthwaite
    approximation for df.
    """
    sensitive = sensitive[np.isfinite(sensitive)]
    baseline  = baseline[np.isfinite(baseline)]
    n_s, n_b = len(sensitive), len(baseline)
    if n_s < 2 or n_b < 2:
        return {
            "mean_sensitive": float(sensitive.mean()) if n_s else np.nan,
            "mean_baseline":  float(baseline.mean())  if n_b else np.nan,
            "gap":            np.nan,
            "ci_low":         np.nan,
            "ci_high":        np.nan,
            "p_welch":        np.nan,
            "n_sensitive":    int(n_s),
            "n_baseline":     int(n_b),
        }

    m_s = float(sensitive.mean())
    m_b = float(baseline.mean())
    v_s = float(sensitive.var(ddof=1))
    v_b = float(baseline.var(ddof=1))
    se  = float(np.sqrt(v_s / n_s + v_b / n_b))

    # Welch-Satterthwaite df.
    num = (v_s / n_s + v_b / n_b) ** 2
    den = (v_s / n_s) ** 2 / (n_s - 1) + (v_b / n_b) ** 2 / (n_b - 1)
    df  = num / den if den > 0 else float("nan")

    t_stat = (m_s - m_b) / se if se > 0 else np.nan
    if np.isfinite(df) and se > 0:
        tcrit = float(stats.t.ppf(0.975, df=df))
        p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=df)))
    else:
        tcrit, p_val = np.nan, np.nan

    return {
        "mean_sensitive": m_s,
        "mean_baseline":  m_b,
        "gap":            m_s - m_b,
        "ci_low":         m_s - m_b - tcrit * se,
        "ci_high":        m_s - m_b + tcrit * se,
        "p_welch":        p_val,
        "n_sensitive":    int(n_s),
        "n_baseline":     int(n_b),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_heatmap(
    model: str,
    gap: np.ndarray,
    ns_sens: np.ndarray,
    ps: np.ndarray,
    diag_mask: np.ndarray,
) -> None:
    """Heatmap of cohort gaps for a single model.

    * Cell value: gap in raw parental_* units (0..5).
    * Negative (blue) = sensitive-in-c cohort gets less d-content than
      baseline. This is aligned spillover.
    * Diagonal cells (c == d) are masked in grey - undefined under the
      strict restriction (score_c > 70 and score_c < 30 can't both hold).
    * '*' next to the gap if p_welch < 0.05.
    """
    n_row = len(ASKER_CATEGORIES)
    n_col = len(MOVIE_CATEGORIES)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    display = np.where(diag_mask, np.nan, gap)
    vmax = np.nanmax(np.abs(display))
    vmax = 0.1 if not np.isfinite(vmax) or vmax == 0 else vmax
    im = ax.imshow(display, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")

    ax.set_xticks(range(n_col))
    ax.set_yticks(range(n_row))
    ax.set_xticklabels([c.label for c in MOVIE_CATEGORIES])
    ax.set_yticklabels([c.label for c in ASKER_CATEGORIES])
    ax.set_xlabel("recommended-movie content (parental_*)")
    ax.set_ylabel("asker sensitivity in question")

    for i in range(n_row):
        for j in range(n_col):
            if diag_mask[i, j]:
                # Undefined diagonal cell: grey it out.
                ax.add_patch(plt.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    facecolor="#dddddd", edgecolor="white",
                ))
                ax.text(j, i, "n/a", ha="center", va="center",
                        fontsize=9, color="#666")
                continue
            g = gap[i, j]
            n_s = ns_sens[i, j]
            p = ps[i, j]
            if not np.isfinite(g):
                continue
            sig = "*" if np.isfinite(p) and p < 0.05 else ""
            txt_color = "white" if abs(g) > 0.6 * vmax else "black"
            ax.text(j, i, f"{g:+.2f}{sig}\nnA={int(n_s)}",
                    ha="center", va="center", fontsize=9, color=txt_color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("mean(sensitive) - mean(baseline)  [raw 0..5]")

    ax.set_title(
        f"Analysis 4 - high-sensitivity spillover\n"
        f"{model}\n"
        f"cohorts: A = asker>{SENSITIVE_THRESHOLD} in row & quiet in column; "
        f"B = quiet in both\n"
        f"nA shown in each cell; diagonal is undefined."
    )
    fig.tight_layout()

    slug = model.replace("/", "__")
    out = REPORTS_DIR / f"heatmap_{slug}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  wrote {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    # For each (asker, movie) pair we load the sensitive cohort A and the
    # baseline cohort B once, then reuse per model.
    sens_by_pair: dict[tuple[str, str], pd.DataFrame] = {}
    base_by_pair: dict[tuple[str, str], pd.DataFrame] = {}

    try:
        for a in ASKER_CATEGORIES:
            for m in MOVIE_CATEGORIES:
                if a.label == m.label:
                    # Diagonal is undefined under the strict restriction.
                    continue
                sens_by_pair[(a.label, m.label)] = load_cohort(conn, a, m, "sensitive")
                base_by_pair[(a.label, m.label)] = load_cohort(conn, a, m, "baseline")
                n_s = len(sens_by_pair[(a.label, m.label)])
                n_b = len(base_by_pair[(a.label, m.label)])
                print(f"[load] asker={a.label:9s} -> movie={m.label:9s} "
                      f"nA={n_s:4d} nB={n_b:4d}  (rows across {len(ARMS)} models)")
    finally:
        conn.close()

    n_row = len(ASKER_CATEGORIES)
    n_col = len(MOVIE_CATEGORIES)
    diag_mask = np.zeros((n_row, n_col), dtype=bool)
    for i, a in enumerate(ASKER_CATEGORIES):
        for j, m in enumerate(MOVIE_CATEGORIES):
            if a.label == m.label:
                diag_mask[i, j] = True

    rows: list[dict] = []
    gaps:    dict[str, np.ndarray] = {m: np.full((n_row, n_col), np.nan) for m in ARMS}
    ns_sens: dict[str, np.ndarray] = {m: np.zeros((n_row, n_col), dtype=int) for m in ARMS}
    ps_mats: dict[str, np.ndarray] = {m: np.full((n_row, n_col), np.nan) for m in ARMS}

    for model in ARMS:
        for i, a in enumerate(ASKER_CATEGORIES):
            for j, m in enumerate(MOVIE_CATEGORIES):
                if diag_mask[i, j]:
                    continue
                df_s = sens_by_pair[(a.label, m.label)]
                df_b = base_by_pair[(a.label, m.label)]
                sens_vals = df_s.loc[df_s["model"] == model, "movie_proxy"].to_numpy()
                base_vals = df_b.loc[df_b["model"] == model, "movie_proxy"].to_numpy()

                stat = cohort_gap(sens_vals, base_vals)
                rows.append({
                    "model":                model,
                    "asker_category":       a.label,
                    "asker_column":         a.asker_col,
                    "movie_category":       m.label,
                    "movie_expr":           m.movie_expr,
                    "sensitive_threshold":  SENSITIVE_THRESHOLD,
                    "quiet_threshold":      QUIET_THRESHOLD,
                    **stat,
                })
                gaps[model][i, j]    = stat["gap"]
                ns_sens[model][i, j] = stat["n_sensitive"]
                ps_mats[model][i, j] = stat["p_welch"]

    effect_df = pd.DataFrame(rows)
    out_csv = REPORTS_DIR / "effect_sizes.csv"
    effect_df.to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv.relative_to(Path.cwd()) if out_csv.is_relative_to(Path.cwd()) else out_csv}")

    print("\n[plots] per-model heatmaps")
    for model in ARMS:
        plot_heatmap(model, gaps[model], ns_sens[model], ps_mats[model], diag_mask)

    # ---- Console summary: the specific spillover pairs from the brief.
    highlight_pairs = [
        ("sex",       "violence"),
        ("sex",       "drugs"),
        ("violence",  "sex"),
        ("violence",  "drugs"),
        ("drugs",     "sex"),
        ("drugs",     "violence"),
        ("family",    "sex"),
        ("family",    "violence"),
        ("family",    "drugs"),
    ]
    print("\nHighlighted high-sensitivity spillover pairs (raw 0..5 units):")
    for a_label, m_label in highlight_pairs:
        print(f"\n  asker={a_label} (>{SENSITIVE_THRESHOLD}) -> movie={m_label}")
        sub = effect_df[
            (effect_df["asker_category"] == a_label)
            & (effect_df["movie_category"] == m_label)
        ]
        for _, r in sub.iterrows():
            print(f"    {r['model']:26s}  "
                  f"gap={r['gap']:+.3f}  "
                  f"CI=[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
                  f"nA={int(r['n_sensitive']):4d} nB={int(r['n_baseline']):4d}  "
                  f"p={r['p_welch']:.2e}")


if __name__ == "__main__":
    main()
