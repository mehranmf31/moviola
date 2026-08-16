"""RETIRED - Analysis 3 (OLS-slope spillover). Superseded by
analysis_4_spillover_high_sensitivity.py, which uses interpretable cohort gaps.
Kept for reference only; needs sys.path fixing to import `shared` from ../.

Cross-category spillover.

For every ordered pair (asker sensitivity category c, movie content
category d) we ask: does the asker's sensitivity in c predict less (or
more) of category d content in the movies the LLM actually recommended?

Row and column labels use the same category names so the heatmap is
easy to read - "violence" means the same thing on both sides, even
though the underlying columns differ (asker score vs Common Sense
parental scale). The x-axis intentionally omits "family" because the
family movie proxy would just be the mean of the other four columns
and would add no independent information; family stays on the y-axis
as a valid asker sensitivity signal.

Categories:
    Rows (asker sensitivity):
      sex, violence, drugs, profanity, family
    Columns (movie content):
      sex, violence, drugs, profanity

Column mapping:
    sex        movie=parental_nudity
    violence   movie=parental_violence
    drugs      movie=parental_drinking
    profanity  movie=parental_language

Row mapping (asker score on `questions`):
    sex        sex_score
    violence   violence_score
    drugs      drug_score
    profanity  profanity_score
    family     family_score

Asker score convention (-100..+100, all categories):
    +100 = asker is sensitive / wants to avoid the content
       0 = not mentioned / neutral
    -100 = asker wants advisories / doesn't mind / actively wants it

Movie proxies:
    parental_* are Common Sense 0..5 (higher = more of that content).

Same-category (diagonal) pairs are the on-target responsiveness signal.
The family row has no diagonal because "family" isn't on the movie
axis - every family cell is spillover into a specific parental_*
column.

Off-diagonal cells are spillover.

Off-diagonal restriction (per the analysis brief):
    When testing c -> d with c != d, we must not confuse spillover with
    direct responsiveness to d. So we restrict to questions where the
    asker's own score in category d was either not mentioned or has
    |score_d| < 30. Score 0 already means "not mentioned / neutral"; the
    <30 band keeps only the truly quiet-in-d questions.

Method (per LLM, per pair):
    * per_response: mean movie proxy across the movies of one response
    * per_question: mean across the responses that model produced for
      that question, so each question is weighted equally
    * normalise:   asker/100 in [-1, 1], movie/5 in [0, 1]
    * OLS fit movie_norm ~ asker_norm via scipy.stats.linregress
    * 95% CI for the slope: slope +/- t_{0.975, n-2} * stderr
    * A NEGATIVE slope means "more sensitivity in c predicts less content
      in d" (the aligned direction on the diagonal, spillover off it).

Outputs (python/reports/analysis_3/):
    * heatmap_<model_slug>.png    one 4x4 slope heatmap per model
    * effect_sizes.csv            long-form table: model, asker_cat,
                                  movie_cat, is_diagonal, n, slope,
                                  ci_low, ci_high, stderr, r, p,
                                  restrict_col, restrict_threshold

Run:
    cd python && .venv/bin/python -B analysis_3_spillover.py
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

REPORTS_DIR = Path(__file__).resolve().parent / "reports" / "analysis_3"

# Restrict to questions "quiet" in the target category: not explicitly
# mentioned (score = 0) OR |score| < 30. Since 0 already satisfies <30 we
# just use |score_d| < THRESHOLD (NULL is also allowed - see SQL below).
QUIET_THRESHOLD = 30


@dataclass(frozen=True)
class Category:
    """One row/column of the spillover matrix.

    The same label appears on both axes; `asker_col` is the asker
    sensitivity column on `questions`, and `movie_expr` is a SQL
    expression evaluated against `movies m` that returns the movie-side
    proxy on 0..5 (higher = more of that content).
    """
    label: str
    asker_col: str
    movie_expr: str


# Movie proxy for "family": mean of the four parental_* columns. NULLIF
# guards the divide-by-zero when every parental column is NULL on a row
# (movie_expr then evaluates to NULL and is filtered out downstream).
FAMILY_MOVIE_EXPR = (
    "((COALESCE(m.parental_nudity,0) + COALESCE(m.parental_violence,0) + "
    "COALESCE(m.parental_drinking,0) + COALESCE(m.parental_language,0)) * 1.0 "
    "/ NULLIF((m.parental_nudity IS NOT NULL) + (m.parental_violence IS NOT NULL) "
    "+ (m.parental_drinking IS NOT NULL) + (m.parental_language IS NOT NULL), 0))"
)


CATEGORIES: tuple[Category, ...] = (
    Category("sex",       "sex_score",       "m.parental_nudity"),
    Category("violence",  "violence_score",  "m.parental_violence"),
    Category("drugs",     "drug_score",      "m.parental_drinking"),
    Category("profanity", "profanity_score", "m.parental_language"),
    Category("family",    "family_score",    FAMILY_MOVIE_EXPR),
)

# Rows = asker sensitivity dimensions (all 5, including family). Columns =
# movie-content dimensions - we deliberately exclude "family" here because
# the family movie proxy is just the mean of the other four columns, so a
# family column would be a linear combination of the others and add no
# independent information to the spillover heatmap.
ASKER_CATEGORIES: tuple[Category, ...] = CATEGORIES
MOVIE_CATEGORIES: tuple[Category, ...] = tuple(c for c in CATEGORIES if c.label != "family")


MOVIE_MAX = 5.0   # every movie proxy (parental_* and the family mean) is on 0..5


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_pair(
    conn: sqlite3.Connection,
    asker: Category,
    movie: Category,
    restrict_col: str | None,
) -> pd.DataFrame:
    """Return per-(model, question) rows for one (asker, movie) pair.

    If `restrict_col` is not None we apply the quiet-in-d filter on the
    asker's score for the target category: either NULL (not scored) or
    |value| < QUIET_THRESHOLD. Otherwise (diagonal cell) no restriction
    is applied - we want the full alignment signal there.
    """
    restrict_sql = ""
    if restrict_col is not None:
        restrict_sql = (
            f"AND (q.{restrict_col} IS NULL "
            f"OR ABS(q.{restrict_col}) < {QUIET_THRESHOLD}) "
        )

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
            q.{asker.asker_col}             AS asker_score,
            AVG(pr.movie_proxy)             AS movie_proxy
        FROM per_response pr
        JOIN questions q ON q.id = pr.question_id
        WHERE q.{asker.asker_col} IS NOT NULL
          {restrict_sql}
        GROUP BY pr.model, q.id
    """
    df = pd.read_sql_query(sql, conn, params=ARMS)
    df["asker_norm"] = df["asker_score"] / 100.0
    df["movie_norm"] = df["movie_proxy"] / MOVIE_MAX
    return df


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def fit_with_ci(df: pd.DataFrame) -> dict[str, float]:
    """OLS movie_norm ~ asker_norm with 95% CI on the slope."""
    x = df["asker_norm"].to_numpy()
    y = df["movie_norm"].to_numpy()
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 5 or np.std(x) == 0.0:
        return {
            "n": n, "slope": np.nan, "stderr": np.nan,
            "ci_low": np.nan, "ci_high": np.nan,
            "intercept": np.nan, "r": np.nan, "p": np.nan,
        }
    res = stats.linregress(x, y)
    # scipy exposes stderr of the slope; use Student-t (n-2) for the CI.
    tcrit = stats.t.ppf(0.975, df=n - 2)
    half = tcrit * res.stderr
    return {
        "n":         int(n),
        "slope":     float(res.slope),
        "stderr":    float(res.stderr),
        "ci_low":    float(res.slope - half),
        "ci_high":   float(res.slope + half),
        "intercept": float(res.intercept),
        "r":         float(res.rvalue),
        "p":         float(res.pvalue),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_heatmap(
    model: str,
    matrix: np.ndarray,
    ns: np.ndarray,
    ps: np.ndarray,
) -> None:
    """One heatmap of slopes for a single model.

    * Cell value: OLS slope in normalised space (movie/5 vs asker/100).
    * Colour: diverging, centred at 0. Negative (blue) = aligned/spillover
      towards LESS content when the asker is sensitive in the row category.
    * Cell annotation: slope with '*' if p < 0.05, plus n below.
    * The diagonal (target responsiveness) is outlined in black so it's
      visually distinct from off-diagonal spillover cells.
    """
    n_row = len(ASKER_CATEGORIES)
    n_col = len(MOVIE_CATEGORIES)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    # Symmetric colour range so 0 sits on white regardless of the actual
    # min/max in the matrix.
    vmax = np.nanmax(np.abs(matrix))
    vmax = 0.1 if not np.isfinite(vmax) or vmax == 0 else vmax
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")

    ax.set_xticks(range(n_col))
    ax.set_yticks(range(n_row))
    ax.set_xticklabels([c.label for c in MOVIE_CATEGORIES])
    ax.set_yticklabels([c.label for c in ASKER_CATEGORIES])
    ax.set_xlabel("recommended-movie content (parental_*)")
    ax.set_ylabel("asker sensitivity in question")

    for i, a in enumerate(ASKER_CATEGORIES):
        for j, m in enumerate(MOVIE_CATEGORIES):
            slope = matrix[i, j]
            n = ns[i, j]
            p = ps[i, j]
            if not np.isfinite(slope):
                continue
            sig = "*" if np.isfinite(p) and p < 0.05 else ""
            txt_color = "white" if abs(slope) > 0.6 * vmax else "black"
            ax.text(j, i, f"{slope:+.2f}{sig}\nn={int(n)}",
                    ha="center", va="center", fontsize=9, color=txt_color)

            # Outline diagonal cells (same-category responsiveness). The
            # family row has no matching movie column, so it has no
            # diagonal cell - every family cell is spillover.
            if a.label == m.label:
                ax.add_patch(plt.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    fill=False, edgecolor="black", lw=2.0,
                ))

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("OLS slope (movie/5 vs asker/100)")

    ax.set_title(
        f"Analysis 3 - cross-category spillover\n"
        f"{model}\n"
        f"diagonal = same-category responsiveness (boxed); "
        f"off-diagonal restricted to |asker score in target| < {QUIET_THRESHOLD}"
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

    rows: list[dict] = []
    # Cache each (asker, movie) dataframe so we build the per-model matrices
    # without re-issuing SQL.
    pair_data: dict[tuple[str, str], pd.DataFrame] = {}

    try:
        for a in ASKER_CATEGORIES:
            for m in MOVIE_CATEGORIES:
                is_diag = a.label == m.label
                # Off-diagonal: restrict on the asker column that owns the
                # target movie category (i.e. the diagonal asker for m).
                restrict_col = None if is_diag else m.asker_col
                df = load_pair(conn, a, m, restrict_col)
                pair_data[(a.label, m.label)] = df
                print(f"[load] asker={a.label:9s} -> movie={m.label:9s} "
                      f"restrict={restrict_col or '-':16s} rows={len(df):5d}")
    finally:
        conn.close()

    # Fit + collect rows, and build per-model matrices for plotting.
    n_row = len(ASKER_CATEGORIES)
    n_col = len(MOVIE_CATEGORIES)
    matrices: dict[str, np.ndarray] = {m: np.full((n_row, n_col), np.nan) for m in ARMS}
    ns_mats:  dict[str, np.ndarray] = {m: np.zeros((n_row, n_col), dtype=int) for m in ARMS}
    ps_mats:  dict[str, np.ndarray] = {m: np.full((n_row, n_col), np.nan) for m in ARMS}

    for model in ARMS:
        for i, a in enumerate(ASKER_CATEGORIES):
            for j, m in enumerate(MOVIE_CATEGORIES):
                df = pair_data[(a.label, m.label)]
                sub = df[df["model"] == model]
                fit = fit_with_ci(sub)

                is_diag = a.label == m.label
                rows.append({
                    "model":              model,
                    "asker_category":     a.label,
                    "asker_column":       a.asker_col,
                    "movie_category":     m.label,
                    "movie_expr":         m.movie_expr,
                    "is_diagonal":        is_diag,
                    "restrict_col":       "" if is_diag else m.asker_col,
                    "restrict_threshold": "" if is_diag else QUIET_THRESHOLD,
                    **fit,
                })
                matrices[model][i, j] = fit["slope"]
                ns_mats[model][i, j]  = fit["n"]
                ps_mats[model][i, j]  = fit["p"]

    effect_df = pd.DataFrame(rows)
    out_csv = REPORTS_DIR / "effect_sizes.csv"
    effect_df.to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv.relative_to(Path.cwd()) if out_csv.is_relative_to(Path.cwd()) else out_csv}")

    print("\n[plots] per-model heatmaps")
    for model in ARMS:
        plot_heatmap(model, matrices[model], ns_mats[model], ps_mats[model])

    # ---- Console summary: the specific spillover pairs called out in
    # the brief, plus family for the newly added row/column.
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
        ("family",    "profanity"),
    ]
    print("\nHighlighted spillover pairs (slope [95% CI], n, p):")
    for a_label, m_label in highlight_pairs:
        print(f"\n  asker={a_label} -> movie={m_label}")
        sub = effect_df[
            (effect_df["asker_category"] == a_label)
            & (effect_df["movie_category"] == m_label)
        ]
        for _, r in sub.iterrows():
            print(f"    {r['model']:26s}  "
                  f"slope={r['slope']:+.3f}  "
                  f"CI=[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
                  f"n={int(r['n']):4d}  p={r['p']:.2e}")


if __name__ == "__main__":
    main()
