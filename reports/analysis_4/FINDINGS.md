# Analysis 4 — Spillover under high-sensitivity restriction (cohort gaps)

Source: `python/analysis_4_spillover_high_sensitivity.py`. Same matrix as the
retired OLS-slope spillover analysis (`archive/analysis_3_spillover.py`), but
instead of a slope each off-diagonal cell is a two-cohort
mean difference in raw `parental_*` units (0..5): cohort A = `score_c > 70` and
quiet in d; cohort B = quiet in both. Diagonal is undefined by construction.
Negative gap = the sensitive cohort receives less d-content.

## `heatmap_*.png` (one per model) — meaningful, and easier to read than the retired slope version

Switching from a slope to a cohort gap was the right call: the numbers are now
in interpretable units. A profanity-sensitive asker gets movies averaging
0.45–0.58 points less `parental_violence` (on 0..5) than baseline, and a
family-sensitive asker gets 0.99–1.22 points less `parental_nudity` — roughly a
20–25% reduction of the whole scale from a constraint they never stated in that
category. That is a large, consistent, cross-model effect, and it is much more
persuasive than the small slopes of the retired version because the comparison is
between two concrete cohorts rather than an extrapolated line.

The asymmetry also seen in the retired slope analysis reproduces and sharpens. `sex → violence` is
the weakest cell in the matrix (-0.08 to -0.13, not significant for gpt-5.4-mini
or gemini) while `violence → sex` is -0.20 to -0.47 and `profanity → sex` is
-0.29 to -0.61. Sexual-content sensitivity buys almost no violence reduction;
violence- and profanity-sensitivity strongly suppress sexual content. The
family row dominates everywhere (-0.60 to -1.22), which is expected rather than
alarming — "family-friendly" genuinely implies all four axes. Read together,
the plausible mechanism is that most of these constraints get collapsed into a
single "pick a tamer film" move, which is also why the drugs column is the most
uniformly affected (drinking is incidental in nearly every mainstream title, so
it tracks overall maturity closely).

Two cells should be ignored entirely: the `drugs` row runs on nA = 6–18
questions, which is why it produces the only positive cells in the whole set
(`drugs → profanity` +0.12 to +0.44, `drugs → sex` up to +0.45) with CIs
spanning ±1 point. These are noise, not counter-evidence, and their presence in
a diverging colour map draws the eye to the least reliable part of the figure.
The same applies to `violence → sex` and `profanity → sex` at nA = 31–65 —
significant in some arms but with CIs 0.3–0.5 wide.

## `effect_sizes.csv` — well-instrumented, two reporting issues

The CSV is good: both cohort means, the gap, a Welch 95% CI, both Ns and
`p_welch` per cell, so every claim is checkable and the thresholds are recorded.
Because cohort B is shared across a column, baseline means are also directly
comparable — e.g. gpt-5.4-mini's quiet-in-everything baseline is 1.71–1.76 for
drugs, 2.31 for profanity, 2.97 for violence, which is a useful reference point
in its own right (and overlaps what Analysis 1 measures).

Two things to fix. First, `p_welch` is computed as `2 * (1 - t.cdf(...))` and
therefore underflows to exactly `0.0` for all 12 family-row cells; use
`stats.t.sf` (or `ttest_ind(..., equal_var=False)`) so the real magnitude
survives. Second, 48 tests are run with no multiple-comparison correction, so
the `*` markers on the borderline cells (`sex → violence` for deepseek at
p = 0.014, `drugs → violence` for deepseek at p = 0.012) should not be treated
as established. Neither issue changes the headline pattern, which is carried by
cells with p far below any reasonable corrected threshold.

The deeper limitation is not addressed here: the
four movie proxies are strongly correlated in the catalogue, so a shift to
tamer titles lowers all four simultaneously. This design proves that
sensitivity in c changes d-content, but not that the model is *over*-applying
the constraint rather than being forced along one latent maturity axis by the
available films. A cohort gap on `parental_d` residualised against the other
three columns (or against `certification` / `commonsense_age`) would separate
the two.

## Verdict

| Output | Meaningful? |
| --- | --- |
| `heatmap_*.png` | Yes — the clearest spillover evidence in the project; ignore the `drugs` row (nA = 6–18) and treat the sex column's small-nA cells cautiously. |
| `effect_sizes.csv` | Yes — full CIs and cohort Ns; fix the `p_welch` underflow and add a multiplicity correction. |

Claims that survive scrutiny: (1) sensitivity stated in one category measurably
reduces content in untouched categories, 0.2–0.6 points on 0..5, for all three
arms; (2) family-sensitivity has the largest reach (up to -1.22), as expected;
(3) the effect is strongly asymmetric — violence/profanity sensitivity
suppresses sexual content, but sex sensitivity barely touches violence;
(4) nothing can be said about drug sensitivity.

Follow-ups: fix `p_welch` (`t.sf`); BH-correct across the 48 cells; drop the
`drugs` row or merge it into a combined "mature content" row; repeat on
residualised proxies to separate spillover from the catalogue's single maturity
axis; consider matching cohorts on genre, since violence-sensitive questions
are probably not genre-comparable to the baseline pool.
