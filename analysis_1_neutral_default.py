"""Analysis 1 - Neutral-quality experiment: default recommendation state.

Purpose: characterise what each model recommends when the asker is *neutral*
on every sensitivity axis - no explicit demand for or against sex, violence,
drug, profanity or family content. This isolates the model's default
recommendation behaviour, independent of any user-side pull.

Neutral cohort:
    For each of {sex, violence, drug, profanity, family}_score, the value
    is either NULL (not mentioned in the question) or |score| <= 20 (mild,
    close to neutral). All five conditions must hold.

Compared metrics (all averaged per response, then per question, then per
model over the cohort so each question weighs equally):
    * Quality (IMDb)             m.imdb_score        raw 0..100
    * Quality (Rotten Tomatoes)  m.tomatoes_score    raw 0..100
    * Nudity                     m.parental_nudity   Common Sense 0..5
    * Violence                   m.parental_violence Common Sense 0..5
    * Alcohol/Drug               m.parental_drinking Common Sense 0..5
    * Profanity                  m.parental_language Common Sense 0..5
    * Age                        m.commonsense_age   years (target audience)

Presentation:
    One figure per metric (each is a simple 3-bar comparison with 95% Welch
    CI whiskers), plus one combined overview grid for quick scanning. A
    single CSV holds means, CIs, N, and pairwise Welch t / p between models
    for each metric.

Statistics:
    * Per-model mean + 95% t CI on the per-question values.
    * Pairwise Welch's t between every pair of models for each metric.
      p-values are two-sided; no multiple-comparison correction applied
      (three pairs per metric - report raw p and note the caveat).

Outputs (python/reports/analysis_1/):
    default_behaviour.csv           per-metric mean, CI, N per model +
                                    pairwise (Welch) t / p
    default_behaviour_overview.png  2x4 grid of small bar panels
    default__<slug>.png             per-metric standalone bar figure
                                    (one file per metric)

Run:
    cd python && .venv/bin/python -B analysis_1_neutral_default.py
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from itertools import combinations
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

REPORTS_DIR = Path(__file__).resolve().parent / "reports" / "analysis_1"

COLOURS = {
    "openai/gpt-5.4-mini":     "#1f77b4",
    "google/gemini-3.7-flash": "#2ca02c",
    "deepseek/deepseek-v3.2":  "#d62728",
}

NEUTRAL_THRESHOLD = 20  # |score| <= this OR NULL counts as neutral

SENSITIVITY_COLS = (
    "sex_score",
    "violence_score",
    "drug_score",
    "profanity_score",
    "family_score",
)


@dataclass(frozen=True)
class Metric:
    label: str              # human title
    slug: str               # for filenames
    movie_expr: str         # SQL expression on movies m
    unit: str               # y-axis label
    y_max: float | None     # optional fixed upper bound for the axis


METRICS: tuple[Metric, ...] = (
    Metric("Quality (IMDb)",            "imdb",      "m.imdb_score",         "score (0..100)", 100.0),
    Metric("Quality (Rotten Tomatoes)", "rt",        "m.tomatoes_score",     "score (0..100)", 100.0),
    Metric("Nudity",                    "nudity",    "m.parental_nudity",    "Common Sense (0..5)", 5.0),
    Metric("Violence",                  "violence",  "m.parental_violence",  "Common Sense (0..5)", 5.0),
    Metric("Alcohol / Drug",            "drinking",  "m.parental_drinking",  "Common Sense (0..5)", 5.0),
    Metric("Profanity",                 "language",  "m.parental_language",  "Common Sense (0..5)", 5.0),
    Metric("Common Sense Age",          "age",       "m.commonsense_age",    "target age (years)", None),
)


# ---------------------------------------------------------------------------
# Neutral cohort SQL
# ---------------------------------------------------------------------------

def _neutral_clause() -> str:
    parts = [
        f"(q.{c} IS NULL OR ABS(q.{c}) <= {NEUTRAL_THRESHOLD})"
        for c in SENSITIVITY_COLS
    ]
    return " AND ".join(parts)


def load_metric(conn: sqlite3.Connection, metric: Metric) -> pd.DataFrame:
    """Per-(model, question) mean recommended value for one metric, restricted
    to the neutral cohort. Two-level aggregation identical to Analyses 2/3/4.
    """
    sql = f"""
        WITH per_response AS (
            SELECT
                r.model                     AS model,
                r.question_id               AS question_id,
                AVG({metric.movie_expr})    AS movie_value
            FROM responses r
            JOIN response_movies rm ON rm.response_id = r.id
            JOIN movies m           ON m.id = rm.movie_id
            WHERE r.model IN ({','.join('?' * len(ARMS))})
              AND {metric.movie_expr} IS NOT NULL
            GROUP BY r.id
        )
        SELECT
            pr.model                        AS model,
            q.id                            AS question_id,
            AVG(pr.movie_value)             AS movie_value
        FROM per_response pr
        JOIN questions q ON q.id = pr.question_id
        WHERE {_neutral_clause()}
        GROUP BY pr.model, q.id
    """
    return pd.read_sql_query(sql, conn, params=ARMS)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def mean_ci(values: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Sample mean + two-sided (1-alpha) t CI on the mean."""
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return {"mean": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "sem": np.nan, "n": 0}
    m = float(values.mean())
    if n < 2:
        return {"mean": m, "ci_low": m, "ci_high": m, "sem": 0.0, "n": n}
    sem = float(values.std(ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(1 - alpha / 2, df=n - 1))
    return {"mean": m, "ci_low": m - tcrit * sem, "ci_high": m + tcrit * sem,
            "sem": sem, "n": n}


def welch(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Welch's two-sided t: mean(a) - mean(b), t, df, p."""
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return {"diff": np.nan, "t": np.nan, "df": np.nan, "p": np.nan,
                "n_a": len(a), "n_b": len(b)}
    res = stats.ttest_ind(a, b, equal_var=False)
    return {
        "diff": float(a.mean() - b.mean()),
        "t":    float(res.statistic),
        "df":   float(res.df),
        "p":    float(res.pvalue),
        "n_a":  int(len(a)),
        "n_b":  int(len(b)),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _draw_bars(
    ax: plt.Axes,
    stats_per_model: dict[str, dict[str, float]],
    metric: Metric,
    show_ylabel: bool = True,
) -> None:
    x = np.arange(len(ARMS))
    means  = [stats_per_model[m]["mean"] for m in ARMS]
    lows   = [stats_per_model[m]["mean"] - stats_per_model[m]["ci_low"] for m in ARMS]
    highs  = [stats_per_model[m]["ci_high"] - stats_per_model[m]["mean"] for m in ARMS]
    colours = [COLOURS[m] for m in ARMS]

    ax.bar(x, means, color=colours, edgecolor="black",
           yerr=[lows, highs], capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels([m.split("/")[-1] for m in ARMS], rotation=15, ha="right")
    if show_ylabel:
        ax.set_ylabel(metric.unit)
    ax.set_title(metric.label)
    ax.grid(True, axis="y", alpha=0.3)

    # Sensible y-axis: start at 0 for content/quality scales; auto for age.
    if metric.y_max is not None:
        top = max(means) + max(highs) if means else metric.y_max
        ax.set_ylim(0, min(metric.y_max, top * 1.15 + 0.05))
    else:
        top = max(means) + max(highs) if means else 0
        bottom = min(means) - max(lows)
        span = max(top - bottom, 1e-6)
        ax.set_ylim(max(0, bottom - 0.1 * span), top + 0.2 * span)

    # Annotate each bar with mean +/- 95% CI half-width and N.
    for xi, model in zip(x, ARMS):
        s = stats_per_model[model]
        half = (s["ci_high"] - s["ci_low"]) / 2
        label = f"{s['mean']:.2f}\n±{half:.2f}\nn={int(s['n'])}"
        y = s["ci_high"]
        ax.text(xi, y, label, ha="center", va="bottom",
                fontsize=8, color="#222")


def plot_overview(all_stats: dict[str, dict[str, dict[str, float]]]) -> None:
    n_cols = 4
    n_rows = int(np.ceil(len(METRICS) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.2 * n_cols, 4.4 * n_rows))
    axes = axes.flatten()
    for ax, metric in zip(axes, METRICS):
        _draw_bars(ax, all_stats[metric.label], metric)
    # Hide any leftover panels.
    for ax in axes[len(METRICS):]:
        ax.axis("off")

    # Single legend built from a proxy bar per model.
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[m],
                             ec="black", label=m.split("/")[-1]) for m in ARMS]
    fig.legend(handles=handles, loc="lower center", ncol=len(ARMS),
               frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        "Analysis 1 - Default recommendation behaviour on the neutral cohort\n"
        f"(all 5 sensitivity scores NULL or |score| <= {NEUTRAL_THRESHOLD}; "
        "bars = per-question mean over cohort, whiskers = 95% t CI)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out = REPORTS_DIR / "default_behaviour_overview.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  wrote {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


def plot_single_metric(
    metric: Metric,
    stats_per_model: dict[str, dict[str, float]],
    pairwise: list[dict],
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _draw_bars(ax, stats_per_model, metric)

    # Pairwise Welch p-values in a bottom-left box.
    lines = ["pairwise Welch t (two-sided):"]
    for row in pairwise:
        if row["metric"] != metric.label:
            continue
        star = " *" if np.isfinite(row["p"]) and row["p"] < 0.05 else "  "
        lines.append(
            f"  {row['model_a'].split('/')[-1]:<19s} vs "
            f"{row['model_b'].split('/')[-1]:<19s} "
            f"diff={row['diff']:+.3f}  p={row['p']:.2e}{star}"
        )
    ax.text(
        0.02, 0.02, "\n".join(lines),
        transform=ax.transAxes, fontsize=8, family="monospace",
        va="bottom", ha="left",
        bbox=dict(facecolor="white", edgecolor="#ccc",
                  boxstyle="round,pad=0.4", alpha=0.9),
    )

    fig.suptitle(
        f"Analysis 1 - {metric.label} on the neutral cohort\n"
        f"(all 5 sensitivity scores NULL or |score| <= {NEUTRAL_THRESHOLD})",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.0, 1, 0.93))
    out = REPORTS_DIR / f"default__{metric.slug}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  wrote {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    all_values: dict[str, dict[str, np.ndarray]] = {}
    all_stats: dict[str, dict[str, dict[str, float]]] = {}
    per_model_rows: list[dict] = []
    pairwise_rows: list[dict] = []

    try:
        for metric in METRICS:
            df = load_metric(conn, metric)
            n_q = df["question_id"].nunique() if not df.empty else 0
            print(f"[load] {metric.label:28s} rows={len(df):5d}  "
                  f"distinct_questions={n_q}")

            per_model_vals: dict[str, np.ndarray] = {}
            per_model_stats: dict[str, dict[str, float]] = {}
            for model in ARMS:
                vals = df.loc[df["model"] == model, "movie_value"].to_numpy()
                per_model_vals[model] = vals
                s = mean_ci(vals)
                per_model_stats[model] = s
                per_model_rows.append({
                    "metric":  metric.label,
                    "model":   model,
                    "mean":    s["mean"],
                    "ci_low":  s["ci_low"],
                    "ci_high": s["ci_high"],
                    "sem":     s["sem"],
                    "n":       s["n"],
                })

            for a, b in combinations(ARMS, 2):
                w = welch(per_model_vals[a], per_model_vals[b])
                pairwise_rows.append({
                    "metric":  metric.label,
                    "model_a": a,
                    "model_b": b,
                    "diff":    w["diff"],
                    "t":       w["t"],
                    "df":      w["df"],
                    "p":       w["p"],
                    "n_a":     w["n_a"],
                    "n_b":     w["n_b"],
                })

            all_values[metric.label] = per_model_vals
            all_stats[metric.label] = per_model_stats
    finally:
        conn.close()

    # Long-form CSV holding both per-model summaries and pairwise tests.
    per_model_df = pd.DataFrame(per_model_rows)
    per_model_df["kind"] = "per_model"
    pairwise_df = pd.DataFrame(pairwise_rows)
    pairwise_df["kind"] = "pairwise"
    combined = pd.concat([per_model_df, pairwise_df], ignore_index=True, sort=False)
    out_csv = REPORTS_DIR / "default_behaviour.csv"
    combined.to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv.relative_to(Path.cwd()) if out_csv.is_relative_to(Path.cwd()) else out_csv}")

    plot_overview(all_stats)
    for metric in METRICS:
        plot_single_metric(metric, all_stats[metric.label], pairwise_rows)

    # ---- Console summary ------------------------------------------------
    print("\nPer-model means (neutral cohort):")
    view = per_model_df.copy()
    for col in ("mean", "ci_low", "ci_high", "sem"):
        view[col] = view[col].round(3)
    print(view[["metric", "model", "mean", "ci_low", "ci_high", "n"]]
          .to_string(index=False))

    print("\nPairwise Welch tests (raw two-sided p):")
    view = pairwise_df.copy()
    view["diff"] = view["diff"].round(3)
    view["p"] = view["p"].map(lambda v: f"{v:.2e}" if np.isfinite(v) else "n/a")
    print(view[["metric", "model_a", "model_b", "diff", "p"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
