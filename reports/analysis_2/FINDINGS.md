# Analysis 2 — Does sensitivity constrain recommended-movie quality?

Source: `python/analysis_2_sensitivity_vs_quality.py`. x = asker sensitivity
(overall view: `max` of the five positive-clipped scores, 0..100; per-category
view: one score, negatives dropped). y = mean IMDb / RT tomatometer of the
recommended movies, aggregated per response then per question. Buckets: `0`,
`1-20`, `21-40`, `41-60`, `61-80`, `81-100`.

## `sensitivity_vs_quality.png` — a real null result, presented as if it were a trend

The useful conclusion is the opposite of the hypothesis: sensitivity does **not**
cost quality. On IMDb the slope is *positive* for all three arms (+1.36 to
+1.59 points per +100 sensitivity, p ≤ 1.4e-04), and on Rotten Tomatoes there
is nothing at all (+0.13 to +1.22, p = 0.08–0.84, all non-significant). So the
"safe recommendations are worse films" worry is not supported — if anything the
models reach for slightly better-rated titles when constrained. A plausible
mechanism, which this analysis does not test, is catalogue composition:
high-sensitivity questions are dominated by family requests, and the
family/animation canon (Pixar, Studio Ghibli, classic Disney) is unusually
highly rated on IMDb while critics' RT scores are less inflated — exactly the
IMDb/RT split observed.

The presentation oversells it. The IMDb panel spans only 69–76, so a ~1.5-point
movement fills the whole frame and looks like a strong trend, when r ≈ 0.08–0.10
means under 1% of variance explained. The visible "dip" at bucket `1-20` (down
to 70.0 for gemini) rests on n = 45 and is the single feature the eye is drawn
to. Bucket occupancy is also extremely bimodal — 459 questions at exactly 0 and
918 at `81-100`, versus 45–188 in the three middle buckets — so the curve is
really two well-measured endpoints with noise in between. Either the y-axis
should start near 0 (or be annotated with the pool-wide spread) or the panel
should be a two-cohort comparison, as in Analysis 4.

## `sensitivity_vs_quality__<cat>.png` (5 files) — mostly noise, and internally contradictory

The per-category panels do not localise the effect; they undercut it. Signs
disagree across the two quality proxies within the same category: `family`
gives +0.45 to +0.77 IMDb points but **-1.23 to -1.97** RT points, and
`profanity` is +1.49 to +1.68 on IMDb but -0.31 to +1.59 on RT. Within
`violence`/RT, gpt-5.4-mini reads +2.22 while deepseek reads -0.07. When the
sign flips between proxies and between models at |r| < 0.07, the honest reading
is that there is no per-category quality effect to find, and the significance
stars come from n ≈ 2000 rather than from any real structure.

The curves are also non-monotonic in a way that gives the game away. The
`family` figure is a V: high at bucket 0 and `1-20`, dipping to a minimum at
`41-60` (n = 32; gpt-5.4-mini falls to 76.4 RT with a ±1.5 error bar), then
rising again to `81-100`. That shape is what small middle buckets look like,
not a behavioural mechanism. Two further design issues limit these panels:
negatives are dropped rather than modelled, so each per-category view silently
uses a different subset; and the categories are heavily correlated with each
other, so five separate bivariate fits cannot attribute the (already tiny)
overall effect to any one of them.

## `fits.csv` — correct and complete; read the `r` column, not the `p` column

The CSV is the right level of detail: `view`, `asker_signal`, `quality_proxy`,
`model`, `slope_per_100`, `intercept`, `r`, `p`, `n` for all 36 fits, and
reporting the slope per +100 sensitivity makes it directly interpretable ("you
lose/gain X IMDb points at full sensitivity"). The intercepts are the quietly
valuable part: 72.3–74.8 IMDb and 81.9–84.8 RT at zero sensitivity, confirming
the ceiling effect flagged in Analysis 3 — the baseline recommendation is
already high-rated, so there is little room to fall.

What it lacks is any correction for the 36 tests and any multivariate fit. With
|r| ≤ 0.10 everywhere, this table is best read as "no meaningful relationship
in any cell", and the ~14 rows with p < 0.05 are what that looks like at
n ≈ 2000. A confidence interval on `slope_per_100` would make that far clearer
than the p-values do.

## Verdict

| Output | Meaningful? |
| --- | --- |
| `sensitivity_vs_quality.png` | Yes as a **null result** (no quality penalty; IMDb slightly positive, RT flat) — but the compressed y-axis and the n=45 dip make it look like a trend it isn't. |
| `sensitivity_vs_quality__<cat>.png` | No — signs contradict across proxies and models, shapes driven by n = 32–45 buckets. |
| `fits.csv` | Yes — complete and honest; `r` ≤ 0.10 everywhere is the real headline. |

Claims that survive scrutiny: (1) high sensitivity does not reduce recommended
quality for any of the three arms; (2) the IMDb effect is positive but
negligible (R² < 1%) and absent on RT; (3) baseline quality is already
72–75 IMDb / 82–85 RT, leaving little headroom in either direction; (4) nothing
can be attributed to a specific sensitivity category.

Follow-ups: rescale/annotate the y-axes so a 1.5-point shift isn't visually
inflated; replace the six-bucket curve with a `0` vs `>70` cohort gap plus CI;
control for genre (or restrict to non-family questions) to test the
family-canon explanation of the IMDb rise; add CIs and a multiplicity
correction to `fits.csv`; drop the per-category figures or replace them with a
single multiple regression.
