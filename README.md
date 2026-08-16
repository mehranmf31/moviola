# Python scripts

Python ports of scripts under `scripts/`. Keep functionality equivalent.

## Setup

Requires Python 3.11+.

```bash
cd python
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Environment

Loads `.env.local` from the current directory (i.e. `python/`). Required keys:

- `OPENROUTER_API_KEY` (`recommend_movies.py`)
- `MDBLIST_API_KEY` (`fetch_movie_metadata.py`)

## Shared modules

- `shared.py` — repo paths, `.env.local` loading, SQLite connection, and the
  OpenRouter LLM client + `complete_json()` structured-output helper.
- `recommend_prompts.py` — system prompt, user-prompt builder and JSON schema
  for `recommend_movies.py`.

## Scripts

### `recommend_movies.py`

Ask an LLM for 3 movie/series recommendations per scored recommendation-request
question. Persists to `responses` + `response_movies` + `movies`. Same schema
and behaviour as `scripts/recommend_movies.ts`.

```bash
python recommend_movies.py [--limit 10] [--concurrency 10] \
    [--model openai/gpt-4o-mini] [--rescore]
```

Only processes questions where:
- `is_recommendation_request = 1`
- `question_quality_score > 0`
- no existing `responses` row (unless `--rescore`)

### `fetch_movie_metadata.py`

Fill missing MDBList metadata (ids, ratings, certification, Common Sense
advisories) on the `movies` table. Idempotent — only rows with
`metadata_fetched_at IS NULL` are processed.

```bash
python fetch_movie_metadata.py [--limit N] [--rate 10] [--concurrency 10] [--verbose]
```
