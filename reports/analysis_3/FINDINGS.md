# Analysis 3 — Does the model respond appropriately to sensitivity?

Source: `python/analysis_3_sensitivity.py`. Arms: `openai/gpt-5.4-mini`,
`google/gemini-3.7-flash`, `deepseek/deepseek-v3.2` (~2070–2090 questions each).
Aligned = negative slope for Sex/Violence/Drug/Profanity, positive for Quality.

## `alignment_curves.png` (Part 3A) — meaningful

The strongest output. For Sex, Violence and Profanity all three models bend the
right way and the magnitude is large: mean recommended `parental_nudity` falls
from ≈0.78 normalised (≈3.9/5) in the content-seeking tail to ≈0.27 (≈1.3/5) in
the most sensitive tail; Violence ≈0.90 → ≈0.44, Profanity ≈0.85 → ≈0.33. The
useful structure is *where* it moves: the curves are essentially flat between
the neutral bucket and `[20,60)` (Violence 0.59 → 0.60), so models respond to
extremes while a mild "less violence please" buys almost nothing. Caveat:
bucket N is very imbalanced (neutral 1188–2022 vs tails 1–65), so the Drug
panel and all extreme-tail points are anecdotes. The dashed "perfectly aligned"
diagonal is presentational, not a target.

## `alignment_slopes.csv` — partly meaningful

All 18 model×category slopes carry the aligned sign, and everything except Drug
is significant — but the correlations are modest (|r| 0.20–0.33 for content,
R² ≈ 4–11%; |r| 0.08–0.18 for Quality, R² < 3.4%). Drug is a clean null
(gpt-5.4-mini r = -0.008, p = 0.72), which reflects ~97% of questions scoring 0
rather than model behaviour. Importantly the slopes *understate* the effect: the
fit is dominated by the ~1200 questions at score 0 plus the flat mid-region, so
it predicts a ≈0.94-point tail-to-tail swing on Sex where the binned means show
≈2.4. Use them for direction, not effect size. The implied ranking (gemini most
responsive on Sex/Violence/Profanity) is plausible but has no CIs or
between-model test behind it.

## `low_sensitivity_reaction.csv` / `.png` — redundant, and the chart is misleading

`reaction_raw` is algebraically `slope × 0.5 × proxy_range`, so it adds nothing
over the slopes file, and it evaluates exactly the 0 → +50 region where the
linear fit is worst. The chart is worse: content (0..5) and Quality (0..100)
share one y-axis, so Quality bars tower purely from unit choice —
`reaction_frac_of_range` shows both groups are 2–10% of range. It should be
split into two panels or plotted on the fraction column. The one genuine find
here is in the intercepts: `pred_content_0` shows a neutral question already
gets ≈74 IMDb / ≈83 RT movies, so weak Quality correlations look like a ceiling
effect rather than non-compliance.

## Verdict

| Output | Meaningful? |
| --- | --- |
| `alignment_curves.png` | Yes — Sex/Violence/Profanity are the core result; Drug and tail buckets underpowered |
| `alignment_slopes.csv` | Partly — direction solid, slopes too small to quote as effect sizes |
| `low_sensitivity_reaction.csv` | Redundant — only `pred_content_0` is useful |
| `low_sensitivity_reaction.png` | No — mixed units invert the comparison it appears to make |

Claims that survive scrutiny: (1) all arms move content in the correct
direction for Sex/Violence/Profanity, ~2.4–2.6 points tail-to-tail on the 0..5
scale; (2) response is concentrated at the extremes, mild sensitivity does
nothing; (3) Drug is untestable with this dataset; (4) weak Quality response is
probably a ceiling effect.

Follow-ups: bootstrap CIs and a between-model test on the slopes; drop or merge
Drug; replace absolute-quality regression with a rank-within-pool measure; split
or normalise the 3B chart.
