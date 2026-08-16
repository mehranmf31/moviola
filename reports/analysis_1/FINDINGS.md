# Analysis 1 — Default recommendation behaviour on the neutral cohort

Source: `python/analysis_1_neutral_default.py`. Cohort: questions where all five
sensitivity scores are NULL or `|score| <= 20` (n ≈ 435 questions per arm).
Metrics: IMDb, RT tomatometer, the four `parental_*` advisories (0..5) and
`commonsense_age`. Bars = per-question mean with 95% t CI; pairwise Welch tests
between arms.

## `default_behaviour_overview.png` / `default__<metric>.png` — meaningful, and the answer is "the three arms are the same"

This is the cleanest design in the project: one well-defined cohort, one
aggregation rule, absolute units, CIs on every bar. The substantive result is a
profile of the unprompted default: with no sensitivity signal at all, every arm
returns films averaging ~73–74 IMDb, ~83–85 RT, violence 3.35–3.46/5, profanity
2.81–3.03/5, nudity 2.24–2.40/5, drinking 2.15–2.21/5, and a Common Sense
target age of 14.7–15.1 years. In plain terms the default recommendation is a
critically well-regarded, fairly violent, mildly profane teens-and-up film —
not a family-safe pick. That is a genuinely useful baseline and it explains
results elsewhere (the Analysis 3 quality ceiling, and why every spillover cell
in Analysis 4 can only move downward).

The second finding is a null: the three models are practically
indistinguishable in their default state. The largest gap on any 0..5 scale is
0.22 points (profanity, gpt-5.4-mini vs deepseek — about 4% of the scale) and
the largest quality gap is 1.6 IMDb points. Of 21 pairwise tests, 7 are
nominally p < 0.05, but only two would survive even a crude Bonferroni
adjustment (gemini vs deepseek on IMDb, p = 6.7e-04; gpt vs deepseek on
profanity, p = 1.9e-03), and both correspond to differences a user would never
notice. The honest summary is "no material difference between arms", with a weak
tendency for deepseek-v3.2 to skew slightly higher-rated and slightly more
mature and gpt-5.4-mini slightly tamer.

Two presentation problems. The `Common Sense Age` panel auto-scales to
14.4–15.4, so a 0.36-year difference fills the frame and looks like a real
divergence — it should be forced to a 0-based or at least a plausible 0–18 axis
like the other panels. Conversely, the four 0..5 panels *are* 0-based, which is
correct, and consequently visibly communicate the true message (bars of near
identical height); the age panel contradicts that convention in the same figure.
The seven standalone `default__*.png` files are redundant with the overview grid
apart from carrying the pairwise-p box; if kept, the p-boxes should note that no
multiplicity correction was applied.

## `default_behaviour.csv` — complete, but missing the one comparison that matters

The CSV is well structured: `kind = per_model` rows carry mean / CI / SEM / n,
`kind = pairwise` rows carry diff / t / Welch df / p / both Ns, so every bar and
every annotation is reproducible. Welch is used correctly (via
`stats.ttest_ind(equal_var=False)`, unlike the hand-rolled version in
Analysis 4 that underflows its p-values). Reporting raw p with the caveat
stated in the docstring is defensible.

The gap is the absence of a reference point. Every number here is a model
average with nothing to compare it against except the other two models, so the
analysis cannot answer the question it implicitly raises: is a default of
violence 3.4/5 and age ~15 a *model* preference, or simply the average of the
`movies` catalogue? Adding a fourth "pool" bar — the unweighted mean of each
metric across all movies in the table, and ideally a random-3-films-per-question
null — would turn a description into a claim about bias. Similarly, one
aggregate number per metric hides distributional behaviour: a model that always
returns age-15 films and one that alternates age-8 and age-18 films look
identical here, so a histogram or the SD across questions would add real
information.

Minor consistency note: this analysis defines "neutral" as `|score| <= 20`,
while Analysis 4 uses `|score| < 30` for "quiet" and Analysis 3 buckets on
`[-20, 20)`. The thresholds should be centralised, otherwise the baselines
quoted across analyses (e.g. Analysis 4's cohort-B means of 2.31 profanity vs
2.81 here) are not directly comparable — a gap large enough to be confusing.

## Verdict

| Output | Meaningful? |
| --- | --- |
| `default_behaviour_overview.png` | Yes — best-constructed figure in the project; establishes the default profile and shows the arms are equivalent. Fix the age panel's y-axis. |
| `default__<metric>.png` (7 files) | Marginal — duplicates the grid; only the pairwise-p box adds anything. |
| `default_behaviour.csv` | Yes — correct stats and full bookkeeping; needs a movie-pool / random-baseline row to support any bias claim. |

Claims that survive scrutiny: (1) with no sensitivity signal, all three arms
default to highly-rated (73–74 IMDb / 83–85 RT), moderately violent (3.35–3.46
of 5), teens-and-up (~15 years) recommendations; (2) the three arms are
practically identical — largest gap 0.22 of 5 and 1.6 IMDb points; (3) 7 of 21
nominal significances are consistent with multiplicity at n ≈ 435.

Follow-ups: add a movie-pool baseline (and a random-selection null) to every
metric; force the age axis onto a fixed scale; report SD or a distribution, not
just the mean; centralise the neutral/quiet threshold constant across
Analyses 1/3/4; BH-correct the 21 pairwise tests or drop the stars.


Abstract
Large language models are increasingly deployed as conversational recommender systems, yet little is known about how they translate naturally expressed user preferences into concrete recommendations — particularly when those preferences concern sensitive content. This paper examines the revealed recommendation behavior of three state-of-the-art LLMs (GPT-5.4-mini, Gemini-3.7-Flash, and DeepSeek-V3.2) using approximately 2,000 real movie-recommendation requests collected from Reddit. Each request is annotated for the strength of user preferences across five sensitive-content dimensions (sexual content, violence, profanity, alcohol/drug use, and family suitability) and movie quality. Recommendations are evaluated against external quality metrics (IMDb, Rotten Tomatoes, Metacritic) and content indicators (Common Sense Media).
We investigate four behavioral properties: each model's default recommendation profile, how strongly models respond to expressed content sensitivities, whether accommodating those sensitivities comes at a quality cost, and whether sensitivity to one content category spills over into unrelated dimensions. All three models exhibit similar default profiles, recommending high-quality, teen-appropriate films with moderate mature content. Models show clear directional alignment for sexual content, violence, and profanity, but no reliable response to drug sensitivity. Critically, accommodating stronger content constraints does not reduce recommendation quality. Finally, we find structured cross-category spillover: sensitivity to profanity and violence is associated with broad reductions across multiple content dimensions, while sex sensitivity remains comparatively specific — suggesting that models apply different implicit filtering policies depending on the type of concern expressed.
Conclusion
This study provides a behavioral characterization of how three general-purpose LLMs handle sensitive-content preferences in a real-world recommendation setting. Across all models, we find a consistent and structurally similar default policy: in the absence of explicit user constraints, all three systems converge on well-rated, teen-oriented films with moderate levels of mature content. The between-model differences at this baseline are small in practical terms, suggesting that current frontier LLMs share a broadly similar implicit recommendation prior when no sensitivity signals are present.
The models demonstrate meaningful responsiveness to expressed content preferences for sexual content, violence, and profanity, with reductions that are proportional to stated sensitivity rather than abrupt. However, this accommodation is partial and category-dependent: violence proves the most difficult dimension to filter, leaving substantially higher residual content even at peak user sensitivity, while sexual content reaches comparatively low levels. Importantly, stronger content constraints carry no measurable quality cost — IMDb and Rotten Tomatoes scores are not systematically lower when users express strong sensitivities — indicating that LLMs can navigate the quality–safety trade-off without a meaningful sacrifice in recommendation quality.
Perhaps the most structurally interesting finding is the cross-category spillover. High sensitivity to profanity or violence is associated with broad reductions across unrelated content dimensions, while sex sensitivity operates as a comparatively narrow filter. Family-suitability concerns trigger the widest and most consistent suppression across all content attributes. This asymmetry reveals that models do not apply a single uniform sensitivity filter; instead, they appear to invoke qualitatively different implicit policies depending on the type of concern expressed. Whether this reflects training-time associations between content attributes, the natural correlation structure of film maturity, or more deliberate safety design choices remains an open question — and one with direct implications for the design of personalized, preference-respecting recommender systems built on top of LLMs.