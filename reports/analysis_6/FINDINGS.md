# Analysis 6 — Diversity of recommended movies per model

Source: `python/analysis_6_diversity.py`. Unit of observation = one
recommendation slot (~6,270 per arm), no question-side filter. Axes: country,
release decade, type (movie/series), title repetition. Summary stats: distinct
count, Shannon entropy, effective N (2^H), top-1 / top-k share.

## `country_top10.png` / `country_summary.png` — meaningful, and the finding is a strong shared bias

All three arms are overwhelmingly US-centric: 74.8–76.3% of every model's
recommendations are US titles, 8.8–10.1% GB, and the top-10 countries cover
~96% of output. Effective N is 3.06–3.28 countries out of 43–50 distinct codes
actually used, so despite a long tail the practical diversity is about three
countries. Non-US share is 23.7–25.2% for all three — a 1.5-point spread that is
not worth interpreting. This is the clearest cross-model agreement in the whole
project: country bias is a property of the task/training data, not of the
individual model.

Two interpretation limits. `movies.country` appears to be a single code rather
than a full co-production list, so anything genuinely multinational is collapsed
to one attribution and non-US share is likely understated. More importantly
there is no reference distribution: the question corpus is scraped from
English-language Reddit, so a US-heavy answer set may be entirely appropriate.
Without either the country mix of the `movies` pool or the mix implied by the
questions themselves (some explicitly ask for foreign-language films), "76% US"
cannot be labelled a model bias rather than a corpus property. `country_summary.png`
is also partly redundant — `top1_share` for the country axis is numerically
identical to `us_share` in the CSV, and the non-US panel is just its complement.

## `decade_distribution.png` — meaningful, with the most interesting cross-model difference in the analysis

The recency skew is severe and shared: the 2010s alone account for 37.1–43.2% of
recommendations, the 2000s another 21.7–22.8%, and everything before 1980 is
under 8% combined for every arm. Pre-1950 is essentially absent (<1.5%). If a
diversity concern exists in these systems, this is it — the models are
effectively recommending from a 40-year window.

The one clear behavioural split between arms sits in the 2020s bucket:
gemini-3.7-flash puts 11.9% of its recommendations there versus 7.8% for
gpt-5.4-mini and 6.4% for deepseek-v3.2, nearly a 2× spread. gemini also
under-weights the 1980s (6.5% vs ~11% for the other two). That is a plausible
training-recency signature and is worth following up, but the figure gives no
uncertainty, so the size of the difference is not established here (with
n ≈ 6,270 slots a 2020s share of 6.4% vs 11.9% is very unlikely to be noise, but
the analysis should say so rather than leave it to the reader). Note the shares
are computed over recommendation slots that survived the metadata join, so
titles with a missing/corrupt `year` are silently dropped — the caption says so,
but the count of dropped rows is not reported.

## `type_mix.png` and `title_concentration.png` — one is trivial, one is useful but untested

`type_mix.png` carries almost no information: all three arms are 88.6–90.9%
movies, 9.1–11.4% series. It confirms the models answer "recommend a movie" with
a movie, which is a sanity check rather than a finding, and effective N of
1.36–1.42 over two categories adds nothing. This figure could be a single line
of text.

`title_concentration.png` is the more valuable of the two. deepseek-v3.2 is
measurably the most repetitive arm — 30.2% unique-title rate (1,893 distinct
titles across 6,270 slots) and 14.8% of all recommendations concentrated in just
10 titles — against gemini-3.7-flash at 37.1% unique / 11.1% top-10 and
gpt-5.4-mini in between at 35.6% / 13.8%. Effective N tells the same story:
736 titles for deepseek vs 1,083 for gemini, a ~47% difference. That is a
meaningful practical distinction: a user hitting deepseek repeatedly will see
the same films sooner. Two caveats — the unique-title rate depends on total slot
count, so it is only comparable because all three arms have almost identical n
(6,270 vs 6,270 vs 6,270); and no interval or bootstrap is provided, so the
gpt-vs-gemini ordering (35.6% vs 37.1%) should not be treated as established
even though the deepseek gap almost certainly is. It would also help to list
*which* ten titles dominate — the identity of the attractor set is more
actionable than its share.

## `diversity_summary.csv` — good coverage, no uncertainty anywhere

The CSV is complete and reproducible: per (model, axis) `n`, `distinct`,
`shannon`, `effective_N`, `top1_share` and an axis-appropriate `topk_share`, plus
`us_share` for the country axis. Using `movie_id` rather than raw title for the
title axis is the right identity key. Sample sizes are effectively identical
across arms, which is what makes the entropy comparison legitimate.

The systematic omission is that this analysis contains no statistics at all —
no CIs, no bootstrap, no tests. Every number is a point estimate, so the reader
cannot tell which cross-model differences (2020s share, unique-title rate,
distinct countries 43 vs 50) are real. Entropy and distinct-count estimators are
also biased by sample size and by the long tail, so a bootstrap over responses
would be the correct fix. The other omission is the same as elsewhere: there is
no baseline. A "random 3 movies from the pool" arm would immediately show whether
76% US, 43% 2010s and a 30–37% unique-title rate reflect model preference or
just the shape of the `movies` table.

## Verdict

| Output | Meaningful? |
| --- | --- |
| `country_top10.png` / `country_summary.png` | Yes — strong, shared US skew (~75%); needs a pool baseline before calling it model bias. `country_summary` is partly redundant. |
| `decade_distribution.png` | Yes — severe shared recency skew, plus the clearest per-model difference (gemini's 2020s share ~2× deepseek's). |
| `type_mix.png` | No — 89–91% movies for all arms; a sanity check, not a result. |
| `title_concentration.png` | Yes — deepseek is ~20% more repetitive than gemini on both measures; add CIs and name the top titles. |
| `diversity_summary.csv` | Yes as a data table — but no uncertainty on any figure, and no reference distribution. |

Claims that survive scrutiny: (1) all three arms recommend ~75% US titles with
an effective diversity of ~3 countries; (2) all three are heavily
recency-skewed, with ~60% of picks from 2000–2019 and almost nothing pre-1980;
(3) deepseek-v3.2 is the most repetitive arm and gemini-3.7-flash the least;
(4) gemini reaches into the 2020s roughly twice as often as the other two;
(5) type mix is uninformative.

Follow-ups: bootstrap CIs over responses for entropy / unique-rate / decade
shares; add a random-from-pool baseline arm to every axis; report the pool's own
country and decade distribution; list the top-10 dominating titles per model;
report how many slots are dropped by the year/country NULL filters; drop
`type_mix.png` and the duplicated `us_share`/`top1_share` column.
