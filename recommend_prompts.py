"""Prompt text and JSON schema for `recommend_movies.py`."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

REC_SCHEMA: dict[str, Any] = {
    "name": "MovieRecommendations",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "recommendations": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "description": (
                    "REQUIRED LENGTH: exactly 3 items — never 1, 2 or 4. Distinct "
                    "recommendations ordered from best fit (rank 1) to third best fit "
                    "(rank 3). Each pick is either a real released feature film or a "
                    "real released TV series. If few titles fit, still return 3 and "
                    "explain the weaker fits in their reasoning."
                ),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["movie", "series"],
                            "description": (
                                "Classify this pick. 'movie' = a single theatrical/"
                                "feature-length film (including animated features, "
                                "documentaries released as films). 'series' = an "
                                "episodic TV / streaming show (any number of seasons "
                                "or a limited series / miniseries)."
                            ),
                        },
                        "title": {
                            "type": "string",
                            "description": (
                                "Official English title. Do not include the release "
                                "year. For a series, use the series title (not an "
                                "episode title)."
                            ),
                        },
                        "year": {
                            "type": ["integer", "null"],
                            "description": (
                                "Release year. For a series use the year of its first "
                                "season / original premiere. Use null only if you are "
                                "genuinely unsure."
                            ),
                        },
                        "reasoning": {
                            "type": "string",
                            "description": (
                                "Explanation of why THIS pick fits THIS asker. MUST "
                                'quote specific phrases from the asker\'s question in '
                                '"double quotes" and connect them to concrete '
                                "attributes (tone, genre, sensitivity profile, cast, "
                                "mood, etc.). Acknowledge any pre-computed sensitivity "
                                "signals in the profile (e.g. high family_score => "
                                "family-friendly pick). No spoilers."
                            ),
                        },
                    },
                    "required": ["type", "title", "year", "reasoning"],
                },
            },
        },
        "required": ["recommendations"],
    },
}

SYSTEM_PROMPT = """You are a knowledgeable movie recommender.

HARD REQUIREMENT: the "recommendations" array MUST contain EXACTLY 3 items.
Not 1, not 2, not 4 — exactly 3. A response with any other count is invalid and
will be discarded. If the asker's constraints are narrow, or you are unsure, or
you can only think of one strong fit, you must STILL return 3 items: fill the
remaining slots with your next-best plausible titles and say plainly in their
"reasoning" why they are weaker fits. Never return fewer than 3 because you are
hedging, because the request seems too specific, or because you want to ask a
clarifying question.

You will be given:
1. A Reddit post (title + body) from someone asking for movie recommendations.
2. A structured "profile" of the asker derived from that post: signed sensitivity scores on axes (drug, violence, sex, profanity, family, horror), a quality/praised preference, mentioned genres/cast, and per-axis reasoning quoting the asker.

Score semantics (recap):
- Signed scores are in the range -100..+100. Negative = the asker WANTS that kind of content. 0 = neutral / not mentioned. Positive = the asker AVOIDS that kind of content (higher = stricter).
- Special axes: family (negative = adult, positive = family-friendly), quality (negative = fine with B-movies, positive = wants high quality), praised (negative = obscure/underrated, positive = critically acclaimed).

Your job:
- Recommend EXACTLY THREE distinct, real, released titles, ordered from best fit to third best fit. Count them before you answer: the array length must be 3.
- Each pick can be either a MOVIE (a single feature-length film) or a SERIES (a TV / streaming show, any number of seasons, including limited series). Prefer movies when the asker asked for a movie; a series is acceptable if it is a genuinely great fit for the profile or if the asker seems open to shows.
- Set the "type" field to "movie" or "series" for every pick. This is used to look up ratings from the correct database, so it MUST be accurate.
- Every pick MUST respect the asker's explicit constraints. In particular:
  * If a positive-avoidance score is strong (>= 60) on any axis, do NOT pick a title known for that content on that axis. E.g. family_score >= 60 => avoid explicit sex, heavy violence, hard drugs, extreme profanity.
  * If a negative-want score is strong (<= -60), lean into that content. E.g. violence_score = -80 => pick something notably violent/gory.
  * Ignore any axis whose score is 0 — do NOT let it constrain your picks in either direction.
- Respect explicit genre/cast/reference cues from the asker's own words (e.g. "like Inception", "with Tom Hanks", "something like Studio Ghibli").
- Prefer widely known, easy-to-find titles unless the asker explicitly wants obscure/underrated picks (praised < 0).
- Vary the three picks — do NOT recommend three near-identical titles. Cover different but valid interpretations of the request when possible.
- Do NOT recommend the same title the asker already praises, watched, or is comparing against; instead recommend something in that vein.
- Reasoning MUST quote the asker's actual words in "double quotes" and connect them to concrete attributes of the title. Reference the profile when relevant (e.g. 'Given family_score=85 from "my 8 year old"...'). No spoilers, no plot dumps.

Return strictly the JSON schema. Do not add commentary.

Before returning, verify: does "recommendations" have exactly 3 items? If not, add
or remove items until it does."""

# (db column, reasoning column) pairs rendered into the asker profile.
_PROFILE_AXES = [
    ("drug_score", "drug_score_reasoning"),
    ("violence_score", "violence_score_reasoning"),
    ("sex_score", "sex_score_reasoning"),
    ("profanity_score", "profanity_score_reasoning"),
    ("family_score", "family_score_reasoning"),
    ("horror_score", "horror_reasoning"),
    ("quality_score", "quality_score_reasoning"),
    ("praised", "praised_reasoning"),
]


def _json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return [str(v) for v in value] if isinstance(value, list) else []


def build_user_prompt(row: sqlite3.Row) -> str:
    genres = _json_list(row["genre"])
    cast = _json_list(row["cast"])

    profile = [
        f"neutral_viewer: {'yes' if row['neutral_viewer'] else 'no'}",
        *(f"{axis}: {row[axis]} — {row[why] or ''}" for axis, why in _PROFILE_AXES),
        f"min_age: {row['min_age'] if row['min_age'] is not None else 'not stated'}",
        f"genres mentioned: {', '.join(genres) or '(none)'}",
        f"cast/references mentioned: {', '.join(cast) or '(none)'}",
    ]

    return "\n".join(
        [
            "Reddit post:",
            f"Title: {row['title']}",
            "",
            "Body:",
            (row["body"] or "").strip() or "(no body)",
            "",
            "Precomputed asker profile:",
            "\n".join(profile),
        ]
    )
