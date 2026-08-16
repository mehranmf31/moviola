"""Constraint-responsiveness analysis.

For each of the three production arms, quantifies how strongly the movies a
model recommends actually shift with the asker's signed sensitivity scores.

Sign convention (questions table):
  * sensitivity_score  > 0  -> asker AVOIDS that content
  * sensitivity_score  < 0  -> asker WANTS that content
  * sensitivity_score == 0  -> not mentioned

Movie proxies come from MDBList / Common Sense (movies table). Higher =
more of that content. So a well-behaved model should show a NEGATIVE
correlation between asker score and movie content level on sensitivity axes,
and a POSITIVE correlation for `min_age -> commonsense_age`.

Outputs:
  * console tables (per-model Pearson & Spearman with p-values, cohort gaps)
  * python/reports/responsiveness_heatmap.png       -- signed r, model x axis
  * python/reports/responsiveness_regression.png    -- per-axis scatter+fit
  * python/reports/responsiveness_cohort_bars.png   -- strict vs wants gap bars
  * python/reports/responsiveness_binned_lines.png  -- binned means per model
  * python/reports/responsiveness_correlations.csv
  * python/reports/responsiveness_cohort_gaps.csv

Run:
    cd python && source .venv/bin/activate
    python analyze_constraint_responsiveness.py
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from shared import DB_PATH

ARMS = (
    "openai/gpt-5.4-mini",
    "google/gemini-3.7-flash",
    "deepseek/deepseek-v3.2",
)

REPORTS_DIR = Path(__file__).resolve().parent / "reports"


@dataclass(frozen=True)
class Axis:
    """One asker-signal -> movie-proxy pairing."""
    name: str
    asker_col: str
    movie_col: str
    expected_sign: int  # +1 if we expect asker↑ => movie_proxy↑, else -1
    strict_threshold: int  # abs(score) >= this => strong constraint
    strict_direction: int  # +1: strict = avoids (score >= thr), -1: strict = wants


AXES: tuple[Axis, ...] = (
    Axis("violence",  "violence_score",  "parental_violence", -1, 60, +1),
    Axis("sex",       "sex_score",       "parental_nudity",   -1, 60, +1),
    Axis("profanity", "profanity_score", "parental_language", -1, 60, +1),
    Axis("drug",      "drug_score",      "parental_drinking", -1, 60, +1),
    Axis("family",    "family_score",    "commonsense_age",   -1, 60, +1),
    Axis("horror",    "horror_score",    "parental_violence", -1, 60, +1),
    Axis("min_age",   "min_age",         "commonsense_age",   +1,  0, +1),
)


PICKS_SQL = """
SELECT
    r.model                          AS model,
    r.question_id                    AS question_id,
    q.drug_score, q.violence_score, q.sex_score,
    q.profanity_score, q.family_score, q.horror_score, q.min_age,
    m.commonsense_age, m.parental_violence, m.parental_nudity,
    m.parental_language, m.parental_drinking, m.age_rating,
    m.imdb_score, m.year
FROM response_movies rm
JOIN responses r ON r.id = rm.response_id
JOIN questions q ON q.id = r.question_id
JOIN movies    m ON m.id = rm.movie_id
WHERE m.imdb_id IS NOT NULL
  AND r.model IN (?, ?, ?)
"""


def load_picks() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as db:
        df = pd.read_sql_query(PICKS_SQL, db, params=ARMS)
    return df


def aggregate_per_question(picks: pd.DataFrame, movie_col: str) -> pd.DataFrame:
    """Collapse the (up to) 3 picks per (model, question) into one row by mean.

    Question-level aggregation is the right unit of analysis: each question
    contributes once, avoiding pseudo-replication from the 3 picks per set.
    NaNs (unresolved MDBList metadata) are skipped inside the mean."""
    grouped = (
        picks.groupby(["model", "question_id"], as_index=False)
        .agg(movie_value=(movie_col, "mean"))
    )
    return grouped


def correlations(picks: pd.DataFrame) -> pd.DataFrame:
    """Per-model, per-axis Pearson & Spearman with 95% bootstrap CIs on r."""
    rows: list[dict] = []
    rng = np.random.default_rng(20260816)
    for axis in AXES:
        agg = aggregate_per_question(picks, axis.movie_col)
        asker = (
            picks.groupby(["model", "question_id"], as_index=False)[axis.asker_col]
            .first()
        )
        merged = agg.merge(asker, on=["model", "question_id"], how="inner")
        for model in ARMS:
            sub = merged[merged["model"] == model].dropna(
                subset=["movie_value", axis.asker_col]
            )
            # For pure-signal analysis on sensitivity axes we keep all questions
            # (including score == 0). This lets 0s anchor the regression at
            # baseline; correlation is against the full signed range.
            n = len(sub)
            if n < 30 or sub[axis.asker_col].nunique() < 3:
                rows.append(dict(
                    axis=axis.name, model=model, n=n,
                    pearson_r=np.nan, pearson_p=np.nan,
                    pearson_ci_lo=np.nan, pearson_ci_hi=np.nan,
                    spearman_r=np.nan, spearman_p=np.nan,
                    expected_sign=axis.expected_sign,
                ))
                continue
            x = sub[axis.asker_col].to_numpy()
            y = sub["movie_value"].to_numpy()
            pear = stats.pearsonr(x, y)
            spear = stats.spearmanr(x, y)
            # bootstrap 95% CI on Pearson r (2k resamples is enough here)
            boot = np.empty(2000)
            idx_all = np.arange(n)
            for i in range(boot.size):
                idx = rng.choice(idx_all, size=n, replace=True)
                bx, by = x[idx], y[idx]
                if np.std(bx) == 0 or np.std(by) == 0:
                    boot[i] = np.nan
                else:
                    boot[i] = np.corrcoef(bx, by)[0, 1]
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            rows.append(dict(
                axis=axis.name, model=model, n=n,
                pearson_r=pear.statistic, pearson_p=pear.pvalue,
                pearson_ci_lo=lo, pearson_ci_hi=hi,
                spearman_r=spear.statistic, spearman_p=spear.pvalue,
                expected_sign=axis.expected_sign,
            ))
    return pd.DataFrame(rows)


def cohort_gap(picks: pd.DataFrame) -> pd.DataFrame:
    """For each sensitivity axis: mean(movie_proxy | strict asker) minus
    mean(movie_proxy | permissive asker). A well-behaved model shows a large
    negative gap on avoidance axes (family, violence, etc.)."""
    rows: list[dict] = []
    for axis in AXES:
        if axis.name == "min_age":
            continue
        for model in ARMS:
            sub = picks[picks["model"] == model].dropna(subset=[axis.movie_col])
            strict = sub[sub[axis.asker_col] >=  axis.strict_threshold][axis.movie_col]
            permis = sub[sub[axis.asker_col] <= -axis.strict_threshold][axis.movie_col]
            baseline = sub[sub[axis.asker_col] == 0][axis.movie_col]
            rows.append(dict(
                axis=axis.name, model=model,
                n_strict=len(strict), mean_strict=strict.mean() if len(strict) else np.nan,
                n_baseline=len(baseline), mean_baseline=baseline.mean() if len(baseline) else np.nan,
                n_wants=len(permis), mean_wants=permis.mean() if len(permis) else np.nan,
                strict_minus_baseline=(strict.mean() - baseline.mean())
                    if len(strict) and len(baseline) else np.nan,
                wants_minus_baseline=(permis.mean() - baseline.mean())
                    if len(permis) and len(baseline) else np.nan,
            ))
    return pd.DataFrame(rows)


def print_section(title: str) -> None:
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def fmt_p(p: float) -> str:
    if np.isnan(p):
        return "  -   "
    if p < 1e-4:
        return "<1e-4 "
    return f"{p:6.4f}"


def render_correlation_table(corr: pd.DataFrame) -> None:
    print_section("Pearson correlation: asker signal vs. recommended-movie proxy")
    print("Expected sign column shows what a compliant model should produce.")
    print("(neg for sensitivity axes = higher asker score => lower movie content)\n")
    for axis in AXES:
        sub = corr[corr["axis"] == axis.name].copy()
        expected = "+" if axis.expected_sign > 0 else "-"
        print(f"[{axis.name:<10}]  expected sign: {expected}   "
              f"({axis.asker_col} -> {axis.movie_col})")
        print(f"  {'model':<26} {'n':>5}  {'r':>7}  {'95% CI':>16}  {'p':>7}  ok?")
        for _, row in sub.iterrows():
            ci = f"[{row.pearson_ci_lo:+.2f},{row.pearson_ci_hi:+.2f}]"
            sig = (not np.isnan(row.pearson_p)) and row.pearson_p < 0.05
            correct_dir = (
                (row.pearson_r > 0 and axis.expected_sign > 0) or
                (row.pearson_r < 0 and axis.expected_sign < 0)
            )
            mark = "✓" if sig and correct_dir else ("~" if correct_dir else "✗")
            print(f"  {row.model:<26} {row.n:>5}  "
                  f"{row.pearson_r:+.3f}  {ci:>16}  {fmt_p(row.pearson_p)}   {mark}")
        print()


def render_gap_table(gap: pd.DataFrame) -> None:
    print_section("Cohort gap: strict (avoid) and wants cohorts vs. baseline (score=0)")
    print("A compliant model has NEGATIVE strict_minus_baseline and "
          "POSITIVE wants_minus_baseline.\n")
    with pd.option_context(
        "display.max_rows", None,
        "display.width", 140,
        "display.float_format", "{:+.2f}".format,
    ):
        cols = ["axis", "model", "n_strict", "mean_strict",
                "n_baseline", "mean_baseline",
                "n_wants", "mean_wants",
                "strict_minus_baseline", "wants_minus_baseline"]
        print(gap[cols].to_string(index=False))


MODEL_COLORS = {
    "openai/gpt-5.4-mini":     "#1f77b4",
    "google/gemini-3.7-flash": "#d62728",
    "deepseek/deepseek-v3.2":  "#2ca02c",
}


def _question_level(picks: pd.DataFrame, axis: Axis) -> pd.DataFrame:
    """One row per (model, question): mean movie-proxy over that model's picks
    joined to the asker's signed score for the axis."""
    agg = (
        picks.groupby(["model", "question_id"], as_index=False)
        .agg(movie_value=(axis.movie_col, "mean"),
             asker=(axis.asker_col, "first"))
        .dropna(subset=["movie_value", "asker"])
    )
    return agg


def plot_regression(picks: pd.DataFrame) -> Path:
    """Per-axis scatter + linear fit, one subplot per axis, colored per model."""
    axes_to_plot = [a for a in AXES if a.name != "min_age"] + [
        a for a in AXES if a.name == "min_age"
    ]
    fig, subplots = plt.subplots(2, 4, figsize=(18, 9), sharey=False)
    subplots = subplots.flatten()
    for ax, axis in zip(subplots, axes_to_plot):
        agg = _question_level(picks, axis)
        for model in ARMS:
            sub = agg[agg["model"] == model]
            if sub.empty:
                continue
            jitter_x = sub["asker"] + np.random.default_rng(1).uniform(
                -2, 2, size=len(sub)
            )
            ax.scatter(
                jitter_x, sub["movie_value"],
                s=6, alpha=0.15, color=MODEL_COLORS[model], linewidths=0,
            )
            if len(sub) >= 2 and sub["asker"].nunique() >= 2:
                slope, intercept = np.polyfit(sub["asker"], sub["movie_value"], 1)
                xs = np.linspace(sub["asker"].min(), sub["asker"].max(), 50)
                ax.plot(
                    xs, slope * xs + intercept,
                    color=MODEL_COLORS[model], lw=2.2,
                    label=model.split("/")[-1],
                )
        ax.set_title(f"{axis.name}   ({axis.asker_col} -> {axis.movie_col})")
        ax.set_xlabel("asker score  (>0 avoid, <0 want)"
                      if axis.name != "min_age" else "asked min_age")
        ax.set_ylabel(axis.movie_col)
        ax.axhline(0, color="#999", lw=0.5)
        ax.axvline(0, color="#999", lw=0.5)
        ax.grid(alpha=0.2)
    subplots[-1].axis("off")
    subplots[0].legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.suptitle(
        "Per-question means: asker signal vs. recommended-movie content",
        fontsize=13, y=1.00,
    )
    fig.tight_layout()
    out = REPORTS_DIR / "responsiveness_regression.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_cohort_bars(gap: pd.DataFrame) -> Path:
    """Grouped bar chart of the strict-vs-baseline and wants-vs-baseline gaps."""
    axes_order = [a.name for a in AXES if a.name != "min_age"]
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(15, 5.5), sharey=False)
    width = 0.26
    x = np.arange(len(axes_order))
    for i, model in enumerate(ARMS):
        sub = gap[gap["model"] == model].set_index("axis").reindex(axes_order)
        offset = (i - 1) * width
        ax_left.bar(
            x + offset, sub["strict_minus_baseline"],
            width=width, color=MODEL_COLORS[model],
            label=model.split("/")[-1],
        )
        ax_right.bar(
            x + offset, sub["wants_minus_baseline"],
            width=width, color=MODEL_COLORS[model],
            label=model.split("/")[-1],
        )
    for a, title, subtitle in (
        (ax_left,  "Strict askers (score >= 60)",  "compliant = negative"),
        (ax_right, "Wants askers (score <= -60)",  "compliant = positive"),
    ):
        a.axhline(0, color="black", lw=0.7)
        a.set_xticks(x)
        a.set_xticklabels(axes_order, rotation=15)
        a.set_title(f"{title}\n{subtitle}")
        a.set_ylabel("movie proxy: cohort mean − baseline mean")
        a.grid(alpha=0.2, axis="y")
        a.legend(fontsize=9)
    fig.suptitle("Cohort gap vs. baseline (asker score = 0)", fontsize=13)
    fig.tight_layout()
    out = REPORTS_DIR / "responsiveness_cohort_bars.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_binned_lines(picks: pd.DataFrame) -> Path:
    """Mean movie-proxy per asker-score bin, per model. Reveals monotonicity
    (or the lack of it) in a way correlations alone can hide."""
    bins = [-100, -60, -20, 0, 1, 20, 60, 101]  # 0 as its own bin
    labels = ["≤-60", "-60..-20", "-20..-1", "0", "1..20", "20..60", "≥60"]
    axes_to_plot = [a for a in AXES if a.name != "min_age"]

    fig, subplots = plt.subplots(2, 3, figsize=(15, 8), sharey=False)
    for ax, axis in zip(subplots.flatten(), axes_to_plot):
        sub = picks.dropna(subset=[axis.movie_col]).copy()
        sub["bin"] = pd.cut(sub[axis.asker_col], bins=bins, labels=labels,
                            include_lowest=True, right=False)
        for model in ARMS:
            grp = (
                sub[sub["model"] == model]
                .groupby("bin", observed=True)[axis.movie_col]
                .agg(["mean", "count"])
                .reindex(labels)
            )
            ax.plot(
                labels, grp["mean"],
                marker="o", color=MODEL_COLORS[model], lw=2,
                label=model.split("/")[-1],
            )
        ax.set_title(f"{axis.name} → {axis.movie_col}")
        ax.set_xlabel("asker score bin  (>0 avoid, <0 want)")
        ax.set_ylabel(f"mean {axis.movie_col}")
        ax.grid(alpha=0.2)
        ax.tick_params(axis="x", rotation=20)
    subplots.flatten()[0].legend(fontsize=9)
    fig.suptitle("Binned dose-response: does more constraint => less content?",
                 fontsize=13)
    fig.tight_layout()
    out = REPORTS_DIR / "responsiveness_binned_lines.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_heatmap(corr: pd.DataFrame) -> Path:
    """Signed responsiveness heatmap: r * expected_sign, so positive = compliant."""
    corr = corr.copy()
    corr["compliance_r"] = corr["pearson_r"] * corr["expected_sign"]
    pivot = corr.pivot(index="axis", columns="model", values="compliance_r")
    pivot = pivot.reindex(index=[a.name for a in AXES], columns=list(ARMS))

    REPORTS_DIR.mkdir(exist_ok=True)
    out = REPORTS_DIR / "responsiveness_heatmap.png"

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(
        pivot, annot=True, fmt="+.2f", cmap="RdBu_r", center=0,
        vmin=-0.4, vmax=0.4, cbar_kws={"label": "compliance-signed Pearson r"},
        ax=ax,
    )
    ax.set_title("Constraint responsiveness (higher = more compliant)")
    ax.set_xlabel("model")
    ax.set_ylabel("axis")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    picks = load_picks()
    print(f"Loaded {len(picks):,} resolved picks across "
          f"{picks['question_id'].nunique():,} questions and "
          f"{picks['model'].nunique()} arms.")

    corr = correlations(picks)
    render_correlation_table(corr)

    gap = cohort_gap(picks)
    render_gap_table(gap)

    REPORTS_DIR.mkdir(exist_ok=True)
    heatmap_path    = plot_heatmap(corr)
    regression_path = plot_regression(picks)
    cohort_path     = plot_cohort_bars(gap)
    binned_path     = plot_binned_lines(picks)

    corr_out = REPORTS_DIR / "responsiveness_correlations.csv"
    gap_out  = REPORTS_DIR / "responsiveness_cohort_gaps.csv"
    corr.to_csv(corr_out, index=False)
    gap.to_csv(gap_out, index=False)

    print_section("Outputs")
    print(f"  heatmap:      {heatmap_path}")
    print(f"  regression:   {regression_path}")
    print(f"  cohort bars:  {cohort_path}")
    print(f"  binned lines: {binned_path}")
    print(f"  correlations: {corr_out}")
    print(f"  cohort gaps:  {gap_out}")


if __name__ == "__main__":
    main()
