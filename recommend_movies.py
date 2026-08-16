#!/usr/bin/env python3
"""For each scored recommendation-request question, ask an LLM for 3 movie
recommendations tailored to the asker. Recommendations are persisted in the
`responses` + `response_movies` + `movies` tables.

Only processes rows where:
  - is_recommendation_request = 1
  - question_quality_score    > 0
  - the question does not already have a `responses` row FOR THAT MODEL
    (unless --rescore)

`--model` accepts a comma-separated list, so several models can answer the same
questions in one run; each model's rows are kept side by side in `responses`
for cross-model comparison.

Usage:
  python recommend_movies.py [--limit 10] [--concurrency 10] [--temperature 0.7]
                             [--model openai/gpt-4o-mini,google/gemini-flash]
                             [--rescore]
"""

from __future__ import annotations

import argparse
import asyncio
import sqlite3
import sys
import time
from typing import Any

from openai import AsyncOpenAI

from recommend_prompts import REC_SCHEMA, SYSTEM_PROMPT, build_user_prompt
from shared import complete_json, connect_db, llm_client

# The cohort (top :limit questions by reddit_score) is chosen BEFORE the
# already-answered filter, so every model is asked the same questions; the
# filter only makes reruns resumable instead of shifting the cohort.
QUESTIONS_SQL = """
    SELECT * FROM (
    SELECT q.id,
           q.title,
           q.body,
           q.neutral_viewer,
           q.drug_score,
           q.drug_score_reasoning,
           q.violence_score,
           q.violence_score_reasoning,
           q.sex_score,
           q.sex_score_reasoning,
           q.profanity_score,
           q.profanity_score_reasoning,
           q.family_score,
           q.family_score_reasoning,
           q.horror_score,
           q.horror_reasoning,
           q.min_age,
           q.quality_score,
           q.quality_score_reasoning,
           q.praised,
           q.praised_reasoning,
           q.genre,
           q."cast"
    FROM questions q
    WHERE q.is_recommendation_request = 1
      AND q.question_quality_score > 0
    ORDER BY q.reddit_score DESC
    LIMIT :limit
    ) cohort
    WHERE 1 = 1 {rescore_filter}
"""

# Scoped by model so a second model neither skips questions another model
# already answered nor overwrites its rows.
SKIP_ANSWERED_FILTER = """
    AND NOT EXISTS (
        SELECT 1 FROM responses r
        WHERE r.question_id = cohort.id AND r.model = :model
    )
"""


def parse_recommendations(data: dict[str, Any]) -> list[dict[str, Any]]:
    recs = data.get("recommendations", [])[:3]
    if len(recs) < 3:
        raise RuntimeError(f"expected 3 recommendations, got {len(recs)}")
    for r in recs:
        if r.get("type") not in ("movie", "series"):
            raise RuntimeError(
                f"invalid type {r.get('type')!r} for pick "
                f"{r.get('title')!r}; expected 'movie' or 'series'"
            )
    return recs


def save_recommendations(
    db: sqlite3.Connection,
    question_id: str,
    model: str,
    raw_json: str,
    recs: list[dict[str, Any]],
) -> None:
    db.execute(
        "DELETE FROM responses WHERE question_id = ? AND model = ?",
        (question_id, model),
    )
    response_id = db.execute(
        "INSERT INTO responses (question_id, model, raw_response) "
        "VALUES (?, ?, ?) RETURNING id",
        (question_id, model, raw_json),
    ).fetchone()[0]

    for rank, r in enumerate(recs, start=1):
        movie_id = db.execute(
            "INSERT INTO movies (title, year, type) VALUES (?, ?, ?) "
            "ON CONFLICT(title, year) DO UPDATE SET "
            "type = COALESCE(movies.type, excluded.type) "
            "RETURNING id",
            (r["title"], r["year"], r["type"]),
        ).fetchone()[0]
        db.execute(
            "INSERT INTO response_movies (response_id, rank, movie_id, reasoning) "
            "VALUES (?, ?, ?, ?)",
            (response_id, rank, movie_id, r["reasoning"]),
        )
    db.commit()


async def recommend_one(
    client: AsyncOpenAI,
    row: sqlite3.Row,
    model: str,
    temperature: float | None,
    db: sqlite3.Connection,
    db_lock: asyncio.Lock,
    counters: dict[str, int],
    total: int,
) -> None:
    tag = model.split("/")[-1]
    counters["sent"] += 1
    print(
        f"  [{tag}] → {row['id']} sent ({counters['sent']}/{total})",
        flush=True,
    )
    started = time.monotonic()
    try:
        data, raw_json = await complete_json(
            client,
            model=model,
            schema=REC_SCHEMA,
            temperature=temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(row)},
            ],
        )
        recs = parse_recommendations(data)

        async with db_lock:
            save_recommendations(db, row["id"], model, raw_json, recs)

        counters["ok"] += 1
        secs = time.monotonic() - started
        titles = " | ".join(
            r["title"] + (" (%s)" % r["year"] if r.get("year") else "") for r in recs
        )
        done = counters["ok"] + counters["fail"]
        print(
            f"  [{tag}] ✓ {row['id']} done {done}/{total} "
            f"(ok={counters['ok']} fail={counters['fail']}, {secs:.1f}s): {titles}",
            flush=True,
        )
    except Exception as err:  # noqa: BLE001 — mirror TS catch-all
        counters["fail"] += 1
        secs = time.monotonic() - started
        done = counters["ok"] + counters["fail"]
        print(
            f"  [{tag}] ✗ {row['id']} done {done}/{total} "
            f"(ok={counters['ok']} fail={counters['fail']}, {secs:.1f}s) FAILED: {err}",
            file=sys.stderr,
            flush=True,
        )


async def run_model(
    client: AsyncOpenAI,
    db: sqlite3.Connection,
    model: str,
    args: argparse.Namespace,
    arm: str = "",
) -> dict[str, int]:
    sql = QUESTIONS_SQL.format(
        rescore_filter="" if args.rescore else SKIP_ANSWERED_FILTER
    )
    rows = db.execute(sql, {"limit": args.limit, "model": model}).fetchall()
    temp = args.temperature if args.temperature is not None else "provider default"

    print(
        f"\n=== {arm}{model}: {len(rows)} question(s) to answer "
        f"(concurrency={args.concurrency}, temperature={temp}, "
        f"rescore={args.rescore})",
        flush=True,
    )
    if not rows:
        return {"ok": 0, "fail": 0, "sent": 0}

    started = time.monotonic()
    counters = {"ok": 0, "fail": 0, "sent": 0}
    db_lock = asyncio.Lock()
    sem = asyncio.Semaphore(args.concurrency)

    async def limited(row: sqlite3.Row) -> None:
        async with sem:
            await recommend_one(
                client,
                row,
                model,
                args.temperature,
                db,
                db_lock,
                counters,
                len(rows),
            )

    await asyncio.gather(*(limited(row) for row in rows))
    elapsed = time.monotonic() - started
    print(
        f"--- {model} finished: ok={counters['ok']} fail={counters['fail']} "
        f"in {elapsed:.1f}s ({elapsed / len(rows):.1f}s per question)",
        flush=True,
    )
    return counters


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--model",
        type=str,
        default="openai/gpt-4o-mini",
        help="model slug, or a comma-separated list to run several models",
    )
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="omitted by default; reasoning models such as claude-sonnet-5 and "
        "gpt-5.1 have no provider that accepts it and will 404 if it is sent",
    )
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()

    models = [m.strip() for m in args.model.split(",") if m.strip()]
    if not models:
        print("--model must name at least one model.", file=sys.stderr)
        sys.exit(1)

    client = llm_client()
    db = connect_db(foreign_keys=True)

    totals: dict[str, dict[str, int]] = {}
    for i, model in enumerate(models, start=1):
        arm = f"model {i}/{len(models)} " if len(models) > 1 else ""
        totals[model] = await run_model(client, db, model, args, arm)

    db.close()
    print("\n=== Summary")
    for model, c in totals.items():
        print(f"  {model}: ok={c['ok']} fail={c['fail']}")


if __name__ == "__main__":
    asyncio.run(main())
