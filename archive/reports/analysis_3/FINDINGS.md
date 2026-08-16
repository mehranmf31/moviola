# Analysis 3 — Cross-category spillover (OLS slopes)

Source: `python/analysis_3_spillover.py`. Rows = asker sensitivity (sex,
violence, drugs, profanity, family), columns = movie content (`parental_*`,
family excluded as it is the mean of the other four). Diagonal = on-target
responsiveness (unrestricted); off-diagonal restricted to questions quiet in
the target category (`score_d` NULL or `|score_d| < 30`). Negative slope =
more sensitivity in the row → less content in the column.

## `heatmap_*.png` (one per model) — meaningful, with a large caveat

The headline observation is that **every single cell in all three matrices is
negative**, and most are significant. Spillover is not a rare edge case: it is
the default. Several off-diagonal slopes are as large as the diagonal they sit
next to — for gpt-5.4-mini, `profanity → violence` is -0.11 against a
`violence → violence` diagonal of -0.15, and `violence → profanity` is -0.10
against a profanity diagonal of -0.16. So roughly two thirds of the model's
"responsiveness" in a category can be produced by sensitivity the asker
expressed in a *different* category. The family row is the strongest
everywhere (-0.13 to -0.27 across models and columns), which is expected
rather than surprising — "family-friendly" legitimately implies reducing all
four axes, so the family row is arguably on-target behaviour mislabelled as
spillover.

There is a clear asymmetry worth keeping: `sex → violence` is the weakest cell
in the matrix (-0.013 to -0.019, not significant for gpt/gemini) while
`violence → sex` is 5–8× larger (-0.079 to -0.112, significant for all three).
Asking to avoid violence quietly removes sexual content; asking to avoid
sexual content does not remove violence. That pattern is consistent across all
three arms and is the most interesting finding in the analysis. The drugs row
is again uninformative (diagonal p = 0.72 for gpt-5.4-mini, and `drugs → sex` /
`drugs → profanity` CIs straddle zero) because `drug_score` is almost always 0.

The caveat that limits interpretation: the four `parental_*` columns are
themselves strongly correlated in the movie pool — violent films also tend to
swear, drink and show skin — so *any* shift toward tamer titles mechanically
lowers all four proxies at once. This analysis cannot distinguish "the model
over-generalises the constraint" from "the model moved along a single latent
maturity axis, as the catalogue forces it to". The all-negative matrix is
exactly what the latter predicts. Nothing here controls for overall movie
maturity, and nothing controls for correlation between the *asker* scores
either (a "nothing inappropriate" question scores high on several at once, and
the `|score_d| < 30` filter only removes explicit mentions of d, not the
latent correlation).

## `effect_sizes.csv` — solid bookkeeping, one missing control

The CSV is the better artifact: it carries `n`, `stderr`, 95% CI, `r`, `p` and
the restriction actually applied per cell, so every heatmap number is
auditable and the underpowered cells are identifiable (the drugs row, and
`violence → sex` at n=1178 after restriction). Effect sizes are honest — |r|
is 0.03–0.16 off-diagonal and 0.20–0.33 on-diagonal, i.e. all of these are
weak-to-modest correlations regardless of the p-values, which are small only
because n ≈ 1200–2100.

What is missing is a multivariate fit. Every cell is a simple bivariate
regression, so the off-diagonal slopes are unadjusted for the other asker
scores and for the movie's overall maturity. A single multiple regression of
`movie_d ~ asker_sex + asker_violence + asker_drugs + asker_profanity +
asker_family` per model would answer the actual question (does sensitivity in
c have *incremental* predictive power for content d?) and would almost
certainly shrink the off-diagonal cells substantially. Also worth noting: 60
tests are run with no multiple-comparison adjustment, so the `*` markers are
optimistic. Minor presentation bug — the heatmap title is clipped on the
right edge in all three PNGs.

## Verdict

| Output | Meaningful? |
| --- | --- |
| `heatmap_*.png` | Yes as a descriptive map — every cell negative, off-diagonal often rivals the diagonal. Not yet evidence of over-generalisation (movie-side correlation unaddressed). |
| `effect_sizes.csv` | Yes — well-instrumented (CI, n, restriction recorded); needs a multivariate companion fit. |

Claims that survive scrutiny: (1) sensitivity in one category reliably
co-moves with content in all others, in the aligned direction, for all three
arms; (2) the effect is asymmetric — violence-sensitivity suppresses sexual
content much more than the reverse; (3) family-sensitivity has the broadest
reach, but that is arguably correct behaviour, not spillover; (4) drug
sensitivity is untestable here.

Follow-ups: per-model multiple regression to get *incremental* spillover;
residualise `parental_d` against overall maturity (or the other three columns)
before fitting; report the asker-score correlation matrix so readers can judge
the confound; Holm/BH correction across cells; fix the clipped title.
