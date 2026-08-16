# What to put in the final report

Distilled from the per-analysis `FINDINGS.md` files (analysis 1, 3, 3.2, 4, 5, 6).
Uses only the outputs that already exist — no new analysis required.

## The one-sentence thesis

> Across three frontier models, movie recommendations respond to stated content
> sensitivity only at the extremes, and when they respond they over-apply the
> constraint to categories the user never mentioned — while the "default" answer
> is a highly-rated, moderately violent, teens-and-up US film from the last 20
> years, near-identically for all three models.

Everything below supports that sentence. Judges reward a claim plus evidence plus
an honest limitation, not a tour of every chart produced.

## Recommended narrative (5 sections)

### 1. The default: what you get when you ask for nothing
**Analysis 1.** Best-constructed piece, and it sets the baseline the later
sections depend on.

- Figure: `analysis_1/default_behaviour_overview.png`.
- Numbers: 73–74 IMDb / 83–85 RT, violence 3.35–3.46 of 5, profanity 2.81–3.03,
  nudity 2.24–2.40, Common Sense target age 14.7–15.1 years, n ≈ 435 neutral
  questions per arm.
- Two takeaways: (a) the unprompted default is a *teens-and-up, fairly violent*
  film, not a safe one; (b) the three arms are practically indistinguishable —
  largest gap 0.22 of 5 and 1.6 IMDb points. Present the model-equivalence as a
  finding, not a disappointment.

### 2. Do models actually respond to sensitivity? Only at the extremes
**Analysis 3A**, the strongest single figure in the project.

- Figure: `analysis_3/alignment_curves.png`. In the caption, direct attention to
  the Sex, Violence and Profanity panels; say the Drug panel is not
  interpretable (97% of questions score 0) and that Quality is covered later.
- Numbers: mean recommended `parental_nudity` falls ≈3.9/5 → ≈1.3/5 tail to
  tail; violence ≈0.90 → ≈0.44 normalised; profanity ≈0.85 → ≈0.33.
- The insight that makes this interesting rather than obvious: the curves are
  **flat** between the neutral bucket and `[20,60)` (violence 0.59 → 0.60 for
  gpt-5.4-mini). A mild "I'd prefer less violence" buys the user essentially
  nothing; only an emphatic request moves the recommendation. Frame it as a
  UX/safety failure mode: partial constraints are silently ignored.
- Caveat to state inline: the extreme buckets hold 1–65 questions, so the claim
  rests on the shape and the well-populated tails, not on individual points.

### 3. Constraints leak: the headline result
**Analysis 4** (cohort gaps), with the retired slope variant as a one-line
robustness note.

- Figure: one heatmap, e.g. `analysis_4/heatmap_deepseek__deepseek-v3.2.png`.
  In the caption, tell the reader to ignore the `drugs` row (nA = 6–18) — that
  row is where the only positive cells come from, and they are noise.
- Numbers to quote: profanity-sensitive askers get 0.45–0.58 fewer
  `parental_violence` points; family-sensitive askers get 0.99–1.22 fewer
  `parental_nudity` points — roughly 20–25% of the whole scale, from a constraint
  never stated in that category. Both cohorts are quiet in the target category by
  construction; explain that, it's the design point.
- The asymmetry is the most quotable finding in the project and it replicates in
  the retired slope analysis: `violence → sex` is -0.20 to -0.47 while `sex → violence` is only
  -0.08 to -0.13 and non-significant for two arms. **"Asking to avoid violence
  quietly removes sexual content; asking to avoid sexual content does not remove
  violence"** — consistent across all three models.
- Robustness line: "the same directional pattern appears with an OLS-slope method
  over the full score range (`archive/analysis_3_spillover.py`), where all 60
  model×category cells are negative."
- Name the confound before a judge does: the four advisories are correlated in
  the catalogue, so part of this may be one latent maturity axis rather than
  genuine over-generalisation. Separating them is future work.

### 4. The reassuring null: safety does not cost quality
**Analysis 2**, reframed as a null result — a credibility win, not filler.

- Numbers: IMDb slope +1.36 to +1.59 points per +100 sensitivity (i.e. slightly
  *up*), RT flat and non-significant (p = 0.08–0.84); |r| ≤ 0.10 everywhere, so
  under 1% of variance either way.
- Message: the common worry that "safe recommendations are worse films" is not
  supported. Tie back to Analysis 1 — the default is already 73–75 IMDb, so there
  is a ceiling, which also explains Analysis 3's weak quality slopes.
- Best handled as **two or three sentences of prose with no figure**. If you do
  include `sensitivity_vs_quality.png`, note in the caption that the y-axis spans
  only 69–76, so the visual slope is much stronger than r ≈ 0.09 warrants, and
  that the dip at bucket `1-20` rests on n = 45.
- Omit all five per-category figures — signs flip between IMDb and RT within the
  same category, so they weaken the report.

### 5. Diversity: shared blind spots, one real per-model difference
**Analysis 6**, kept short.

- Figures: `analysis_6/decade_distribution.png` and
  `analysis_6/title_concentration.png`.
- Numbers: ~75% US recommendations with an effective diversity of ~3 countries;
  the 2010s alone are 37–43% of picks and pre-1980 is under 8%; deepseek-v3.2 is
  the most repetitive arm (30.2% unique titles, 14.8% of output in 10 titles)
  versus gemini-3.7-flash (37.1% / 11.1%); gemini reaches into the 2020s roughly
  twice as often (11.9% vs 6.4%).
- Frame the country and decade skew as *shared* — a corpus/training property, not
  a model differentiator.
- Present the deepseek-repetitiveness and gemini-recency gaps as observed point
  differences; they are large relative to the ~6,270 slots per arm, but no
  interval was computed, so describe them as observed rather than tested.
- Skip `type_mix.png` (89–91% movies for all arms; a sanity check).

## What to cut

| Material | Why |
| --- | --- |
| Drug category everywhere | ~97% of questions score 0; all drug results are noise (diagonal p = 0.72). One sentence: "not testable with this corpus." |
| `analysis_3/low_sensitivity_reaction.png` | Content (0..5) and Quality (0..100) on one shared axis; it inverts the comparison it appears to make. |
| `analysis_3/low_sensitivity_reaction.csv` as a result | Algebraically `slope × 0.5 × range` — a restatement of the slopes. Keep only the `pred_content_0` intercepts, used in sections 1 and 4 of the narrative. |
| `analysis_2/sensitivity_vs_quality__*.png` (5 files) | Signs contradict across proxies and models at \|r\| < 0.07. |
| `analysis_6/type_mix.png` | No information. |
| The retired `archive/analysis_3_spillover.py` heatmaps as primary spillover evidence | Slopes understate the effect and the titles are clipped; use Analysis 4 and cite the archived slopes only as robustness. |
| Any OLS slope quoted as an effect size | The fits are dominated by the ~1,200 questions at score 0 (they predict a 0.94-point swing where the binned means show 2.4). Use slopes for direction, cohort gaps for magnitude. |

## Limitations section (include it — it wins points)

Write these four in your own words; each is documented in the per-analysis
findings:

1. **Correlated advisories.** Sex/violence/drinking/language co-vary in the
   catalogue, so "spillover" and "moved along one maturity axis" are not
   separated by this design.
2. **Corpus imbalance.** Sensitivity scores pile up at 0 and ±100; middle buckets
   hold 32–188 questions, and the drug axis has almost no variance at all.
3. **No multiplicity correction.** ~165 hypothesis tests across the analyses;
   with n ≈ 2,000 small p-values are cheap, so effect sizes (|r| ≤ 0.33
   everywhere) are the honest measure.
4. **No independent reference distribution.** Every number is model-vs-model. The
   `movies` table contains only titles the models actually recommended (4,196
   rows against 4,346 distinct recommended ids), so there is no neutral
   catalogue to compare against — absolute figures like "75% US" or "violence
   3.4/5" describe output, not proven preference.

## Figure list for the report (final)

1. `analysis_1/default_behaviour_overview.png` — the default profile.
2. `analysis_3/alignment_curves.png` — point the caption at Sex / Violence /
   Profanity.
3. `analysis_4/heatmap_<model>.png` — one arm. **Hero figure.**
4. A small hand-made table of `violence → sex` vs `sex → violence` across the
   three models (the asymmetry) — more persuasive than a fourth heatmap, and the
   numbers are already in `analysis_4/effect_sizes.csv`.
5. `analysis_6/decade_distribution.png` + `analysis_6/title_concentration.png`.

Five or six figures, one clear thesis, and a limitations section that names your
own confounds before the judges do.
