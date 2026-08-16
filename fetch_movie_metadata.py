#!/usr/bin/env python3
"""Fill missing metadata (imdb_id, tmdb_id, imdb_score, tomatoes_score,
popcorn_score, metacritic_score, metacriticuser_score, country, certification,
commonsense flags, age advisory, mdblist_raw) on the movies table by calling
MDBList. Idempotent — only processes rows where metadata_fetched_at IS NULL,
so it's safe to re-run after failures.

All rating columns store the 0-100 `score` value MDBList reports, for
cross-source consistency (imdb 8.2 -> 82).

Rate-limited to at most 10 HTTP requests per second (each movie needs 2:
search + detail).

Usage:
  python fetch_movie_metadata.py [--limit N] [--rate 10] [--concurrency 10] [--verbose]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sqlite3
import sys
import time
from typing import Any, Literal
from urllib.parse import quote

import httpx

from shared import connect_db, require_env

Kind = Literal["movie", "series"]
MAX_RETRIES = 5
METADATA_COLUMNS = [
    "type",
    "imdb_id",
    "tmdb_id",
    "imdb_score",
    "tomatoes_score",
    "popcorn_score",
    "metacritic_score",
    "metacriticuser_score",
    "country",
    "certification",
    "commonsense",
    "age_rating",
    "commonsense_age",
    "commonsense_selection",
    "parental_source",
    "parental_violence",
    "parental_nudity",
    "parental_language",
    "parental_drinking",
    "mdblist_raw",
]
UPDATE_SQL = (
    "UPDATE movies SET "
    + ", ".join(f"{col} = :{col}" for col in METADATA_COLUMNS)
    + ", metadata_fetched_at = datetime('now') WHERE id = :id"
)
MARK_MISSING_SQL = "UPDATE movies SET metadata_fetched_at = datetime('now') WHERE id = ?"


def fmt_duration_ms(ms: float) -> str:
    ms = int(ms)
    if ms < 10_000:
        return f"{ms}ms"
    if ms < 60_000:
        return f"{ms / 1000:.1f}s"
    if ms < 3_600_000:
        return f"{ms // 60_000}m{(ms % 60_000) // 1000}s"
    return f"{ms // 3_600_000}h{(ms % 3_600_000) // 60_000}m"


def _float_header(res: httpx.Response, name: str) -> float:
    try:
        return float(res.headers.get(name) or 0)
    except ValueError:
        return 0.0


def quota_from_headers(res: httpx.Response) -> tuple[str | None, str | None, str]:
    """Returns `(limit, remaining, reset_in)` from MDBList's rate-limit headers."""
    reset_sec = _float_header(res, "x-ratelimit-reset")
    reset_in = (
        fmt_duration_ms(max(0, reset_sec * 1000 - time.time() * 1000))
        if reset_sec > 0
        else "?"
    )
    return (
        res.headers.get("x-ratelimit-limit"),
        res.headers.get("x-ratelimit-remaining"),
        reset_in,
    )


class RateLimiter:
    """Sliding-window rate limiter. `acquire()` returns once the caller keeps
    the number of started requests in the last `window_ms` at or below `max`.
    `pause(ms)` gates ALL acquirers globally until wall-clock, used for 429s."""

    def __init__(self, max_per_window: int, window_ms: int) -> None:
        self.max = max_per_window
        self.window_ms = window_ms
        self._times: list[float] = []
        self._pause_until = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic() * 1000
                if now < self._pause_until:
                    wait = self._pause_until - now
                else:
                    self._times = [t for t in self._times if now - t < self.window_ms]
                    if len(self._times) < self.max:
                        self._times.append(now)
                        return
                    wait = self.window_ms - (now - self._times[0]) + 1
            await asyncio.sleep(wait / 1000)

    def pause(self, ms: float) -> None:
        self._pause_until = max(self._pause_until, time.monotonic() * 1000 + ms)


class MdblistClient:
    def __init__(
        self,
        api_key: str,
        rate: int,
        client: httpx.AsyncClient,
        verbose: bool,
    ) -> None:
        self.api_key = api_key
        self.limiter = RateLimiter(rate, 1000)
        self.client = client
        self.verbose = verbose
        self._req_seq = 0

    async def limited_fetch(
        self, url: str, params: dict[str, Any] | None = None
    ) -> httpx.Response:
        self._req_seq += 1
        req_id = self._req_seq
        parsed = httpx.URL(url, params=params) if params else httpx.URL(url)
        short_path = parsed.path.rstrip("/") + (
            f"?{parsed.query.decode()}" if parsed.query else ""
        )

        attempt = 0
        while True:
            wait_start = time.monotonic() * 1000
            await self.limiter.acquire()
            wait_ms = time.monotonic() * 1000 - wait_start
            fetch_start = time.monotonic() * 1000
            res = await self.client.get(parsed)
            fetch_ms = time.monotonic() * 1000 - fetch_start

            rl_limit, rl_remaining, reset_in = quota_from_headers(res)
            rl_badge = (
                f" quota={rl_remaining}/{rl_limit} reset_in={reset_in}"
                if rl_limit and rl_remaining
                else ""
            )
            timings = f"wait={int(wait_ms)}ms fetch={int(fetch_ms)}ms"

            if res.status_code != 429:
                if self.verbose or res.status_code != 200:
                    print(
                        f"  [req#{req_id}] {res.status_code} {short_path} "
                        f"{timings}{rl_badge}"
                    )
                return res

            retry_after_raw = res.headers.get("Retry-After")
            retry_after = _float_header(res, "Retry-After")
            backoff_ms = (
                retry_after * 1000 if retry_after > 0 else min(60_000, 2000 * 2**attempt)
            )
            self.limiter.pause(backoff_ms)
            print(
                f"  [req#{req_id}] 429 {short_path} {timings}"
                f"{rl_badge} → pausing {fmt_duration_ms(backoff_ms)}"
                f" (attempt {attempt + 1}/{MAX_RETRIES + 1},"
                f" retry-after header={retry_after_raw or 'none'})",
                file=sys.stderr,
            )
            if attempt >= MAX_RETRIES:
                return res
            attempt += 1

    async def search(self, kind: Kind, query: str, year: int | None) -> list[dict[str, Any]]:
        path = "search/movie" if kind == "movie" else "search/show"
        params: dict[str, Any] = {"apikey": self.api_key, "query": query}
        if year is not None:
            params["year"] = year
        res = await self.limited_fetch(f"https://api.mdblist.com/{path}/", params)
        if res.status_code >= 400:
            raise RuntimeError(f"mdblist {kind} search {res.status_code}")
        return (res.json() or {}).get("search") or []

    async def detail(self, kind: Kind, imdb_id: str) -> dict[str, Any]:
        path = "imdb/movie" if kind == "movie" else "imdb/show"
        res = await self.limited_fetch(
            f"https://api.mdblist.com/{path}/{imdb_id}/", {"apikey": self.api_key}
        )
        if res.status_code >= 400:
            raise RuntimeError(f"mdblist {kind} detail {res.status_code}")
        return res.json() or {}


def bool_int(v: Any) -> int | None:
    if v is True:
        return 1
    if v is False:
        return 0
    return None


def _num(value: Any) -> int | float | None:
    return value if isinstance(value, (int, float)) else None


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def parse_detail(
    detail: dict[str, Any],
    kind: Kind,
    fallback_imdb_id: str | None,
    fallback_tmdb_id: int | None,
) -> dict[str, Any]:
    by_source = {
        r["source"]: r
        for r in detail.get("ratings") or []
        if isinstance(r, dict) and isinstance(r.get("source"), str)
    }

    def score_of(source: str) -> int | None:
        r = by_source.get(source)
        if not r:
            return None
        if isinstance(r.get("score"), (int, float)):
            return int(r["score"])
        if isinstance(r.get("value"), (int, float)):
            return round(r["value"] * 10)
        return None

    ids = detail.get("ids") or {}
    cs = detail.get("commonsense_media") or {}

    return {
        "type": kind,
        "imdb_id": ids.get("imdb") or fallback_imdb_id,
        "tmdb_id": ids.get("tmdb") if isinstance(ids.get("tmdb"), int) else fallback_tmdb_id,
        "imdb_score": score_of("imdb"),
        "tomatoes_score": score_of("tomatoes"),
        "popcorn_score": score_of("popcorn"),
        "metacritic_score": score_of("metacritic"),
        "metacriticuser_score": score_of("metacriticuser"),
        "country": _str(detail.get("country")),
        "certification": _str(detail.get("certification")),
        "commonsense": bool_int(detail.get("commonsense")),
        "age_rating": _num(detail.get("age_rating")),
        "commonsense_age": _num(cs.get("common_sense")),
        "commonsense_selection": bool_int(cs.get("common_sense_selection")),
        "parental_source": _num(cs.get("parental_source")),
        "parental_violence": _num(cs.get("parental_violence")),
        "parental_nudity": _num(cs.get("parental_nudity")),
        "parental_language": _num(cs.get("parental_language")),
        "parental_drinking": _num(cs.get("parental_drinking")),
        "raw": detail,
    }


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


async def find_imdb_id_via_imdb_suggest(
    http: httpx.AsyncClient, title: str, year: int | None, kind: Kind
) -> str | None:
    """IMDb's public suggestion API — same source powering imdb.com's search
    box. Free, unauthenticated, and much better relevance than MDBList's own
    search endpoint for titles with common English words."""
    encoded = quote(title.strip().lower(), safe="")
    res = await http.get(f"https://v3.sg.media-imdb.com/suggestion/x/{encoded}.json")
    if res.status_code >= 400:
        return None

    items = [
        i
        for i in ((res.json() or {}).get("d") or [])
        if isinstance(i.get("id"), str) and i["id"].startswith("tt")
    ]
    want_qids = ("tvSeries", "tvMiniSeries") if kind == "series" else ("movie",)
    target = _norm(title)
    same = [
        i
        for i in items
        if i.get("qid") in want_qids
        and isinstance(i.get("l"), str)
        and _norm(i["l"]) == target
    ]
    if not same:
        return None

    if year is not None:
        exact = next((i for i in same if i.get("y") == year), None)
        near = next(
            (i for i in same if isinstance(i.get("y"), int) and abs(i["y"] - year) <= 1),
            None,
        )
        if exact or near:
            return (exact or near)["id"]  # type: ignore[index]
    return same[0]["id"]


def _popularity(r: dict[str, Any]) -> float:
    for key in ("score", "score_average"):
        if isinstance(r.get(key), (int, float)):
            return float(r[key])
    return 0.0


def _pick_result(same_title: list[dict[str, Any]], year: int | None) -> dict[str, Any]:
    by_popularity = sorted(same_title, key=_popularity, reverse=True)
    if year is None:
        return by_popularity[0]

    top_exact = next((r for r in by_popularity if r.get("year") == year), None)
    top_near = next(
        (
            r
            for r in by_popularity
            if isinstance(r.get("year"), int) and abs(r["year"] - year) <= 1
        ),
        None,
    )
    if top_exact and top_near and top_exact is not top_near:
        # A much more popular near-year match usually means the exact-year hit
        # is an obscure same-name title.
        if _popularity(top_near) >= 50 and _popularity(top_near) > _popularity(top_exact) * 2:
            return top_near
        return top_exact
    return top_exact or top_near or by_popularity[0]


async def fetch_mdblist_metadata(
    mdb: MdblistClient,
    title: str,
    year: int | None,
    kind: Kind,
    quoted: bool = True,
    use_year: bool = True,
) -> dict[str, Any] | None:
    # Strip trailing '?' — MDBList's search returns HTTP 400 when a '?' ends
    # the query token. Strip trailing ": Season N" — MDBList only indexes the
    # parent show.
    cleaned = re.sub(r":\s*Season\s+\d+\s*$", "", title, flags=re.IGNORECASE)
    cleaned = re.sub(r"\?+\s*$", "", cleaned).strip()

    # Quoting narrows MDBList search to near-exact matches; unquoted returns
    # a fuzzy top-100 that drowns short common-word titles.
    query_value = f'"{cleaned}"' if quoted else cleaned

    results = await mdb.search(kind, query_value, year if use_year else None)
    target = _norm(cleaned)
    same_title = [
        r
        for r in results
        if (r.get("ids") or {}).get("imdbid") and _norm(r.get("title") or "") == target
    ]
    if not same_title:
        return None

    pick = _pick_result(same_title, year)
    imdb_id = (pick.get("ids") or {}).get("imdbid")
    if not imdb_id:
        return None

    detail = await mdb.detail(kind, imdb_id)
    tmdb_id = (pick.get("ids") or {}).get("tmdbid")
    return parse_detail(detail, kind, imdb_id, tmdb_id if isinstance(tmdb_id, int) else None)


async def resolve_metadata(
    mdb: MdblistClient,
    http: httpx.AsyncClient,
    title: str,
    year: int | None,
    type_: Kind | None,
) -> dict[str, Any] | None:
    kinds: list[Kind] = [type_] if type_ else ["movie", "series"]
    year_label = year if year is not None else "?"
    # Progressively looser MDBList queries: (quoted, use_year).
    strategies = [(True, True), (True, False), (False, True), (False, False)]

    for kind in kinds:
        for quoted, use_year in strategies:
            try:
                meta = await fetch_mdblist_metadata(
                    mdb, title, year, kind, quoted=quoted, use_year=use_year
                )
                if meta:
                    return meta
            except Exception as err:  # noqa: BLE001
                print(
                    f"    mdblist {kind} search (quoted={quoted}, useYear={use_year}) "
                    f'failed for "{title}" ({year_label}): {err}',
                    file=sys.stderr,
                )

    for kind in kinds:
        try:
            imdb_id = await find_imdb_id_via_imdb_suggest(http, title, year, kind)
            if imdb_id:
                detail = await mdb.detail(kind, imdb_id)
                return parse_detail(detail, kind, imdb_id, None)
        except Exception as err:  # noqa: BLE001
            print(
                f'    imdb-suggest {kind} fallback failed for "{title}" '
                f"({year_label}): {err}",
                file=sys.stderr,
            )
    return None


async def probe_quota(
    http: httpx.AsyncClient, api_key: str, pending_rows: int
) -> bool:
    """Log the daily MDBList budget before workers start. Returns False when the
    quota is exhausted and the run should abort."""
    try:
        t0 = time.monotonic()
        res = await http.get(
            "https://api.mdblist.com/imdb/movie/tt0111161/", params={"apikey": api_key}
        )
        ms = int((time.monotonic() - t0) * 1000)
        rl_limit, rl_remaining, reset_in = quota_from_headers(res)
        print(
            f"Quota probe: HTTP {res.status_code} in {ms}ms. "
            f"daily_quota={rl_remaining or '?'}/{rl_limit or '?'} resets_in={reset_in}"
        )

        remaining = float(rl_remaining) if rl_remaining else None
    except Exception as err:  # noqa: BLE001
        print(f"Quota probe failed (continuing anyway): {err}", file=sys.stderr)
        return True

    if remaining is None:
        return True
    if remaining <= 1:
        print(
            f"Daily MDBList quota exhausted ({int(remaining)}/{rl_limit}). "
            f"Aborting — rerun after {reset_in}.",
            file=sys.stderr,
        )
        return False
    if remaining < pending_rows * 2:
        print(
            f"Warning: only {int(remaining)} requests left in quota but "
            f"{pending_rows} rows queued (each row needs up to 2 requests).",
            file=sys.stderr,
        )
    return True


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rate", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    api_key = require_env("MDBLIST_API_KEY")
    db = connect_db()

    sql = (
        "SELECT id, title, year, type FROM movies WHERE metadata_fetched_at IS NULL "
        "ORDER BY id"
    )
    rows = (
        db.execute(f"{sql} LIMIT ?", (args.limit,)).fetchall()
        if args.limit
        else db.execute(sql).fetchall()
    )

    print(
        f"Fetching metadata for {len(rows)} title(s). "
        f"rate={args.rate}/sec, concurrency={args.concurrency}."
    )
    if not rows:
        db.close()
        return

    counts = {"done": 0, "ok": 0, "missing": 0, "fail": 0}
    started = time.monotonic()

    async with httpx.AsyncClient(timeout=30.0) as http:
        if not await probe_quota(http, api_key, len(rows)):
            db.close()
            return

        mdb = MdblistClient(api_key, args.rate, http, args.verbose)
        db_lock = asyncio.Lock()
        sem = asyncio.Semaphore(args.concurrency)

        def label(row: sqlite3.Row) -> str:
            year = row["year"] if row["year"] is not None else "?"
            return f'"{row["title"]}" ({year})'

        async def process(row: sqlite3.Row) -> None:
            async with sem:
                row_start = time.monotonic()
                try:
                    meta = await resolve_metadata(
                        mdb, http, row["title"], row["year"], row["type"]
                    )
                    row_ms = int((time.monotonic() - row_start) * 1000)
                    if meta:
                        params = {col: meta[col] for col in METADATA_COLUMNS if col in meta}
                        params["mdblist_raw"] = json.dumps(meta["raw"])
                        params["id"] = row["id"]
                        async with db_lock:
                            db.execute(UPDATE_SQL, params)
                        counts["ok"] += 1
                        if args.verbose or row_ms > 5000:
                            print(
                                f'  [{row["id"]}] OK {label(row)} [{meta["type"]}] '
                                f'imdb={meta["imdb_id"] or "-"} '
                                f"took {fmt_duration_ms(row_ms)}"
                            )
                    else:
                        async with db_lock:
                            db.execute(MARK_MISSING_SQL, (row["id"],))
                        counts["missing"] += 1
                        print(
                            f'  [{row["id"]}] MISSING {label(row)} '
                            f"took {fmt_duration_ms(row_ms)}"
                        )
                except Exception as err:  # noqa: BLE001
                    counts["fail"] += 1
                    row_ms = int((time.monotonic() - row_start) * 1000)
                    print(
                        f'  [{row["id"]}] FAILED {label(row)} '
                        f"took {fmt_duration_ms(row_ms)}: {err}",
                        file=sys.stderr,
                    )
                finally:
                    counts["done"] += 1
                    if counts["done"] % 25 == 0 or counts["done"] == len(rows):
                        elapsed = time.monotonic() - started
                        print(
                            f"  progress {counts['done']}/{len(rows)} ok={counts['ok']} "
                            f"missing={counts['missing']} fail={counts['fail']} "
                            f"({elapsed:.1f}s)"
                        )

        await asyncio.gather(*(process(row) for row in rows))

    db.close()
    elapsed = time.monotonic() - started
    print(
        f"Done in {elapsed:.1f}s. ok={counts['ok']} missing={counts['missing']} "
        f"fail={counts['fail']} (total {len(rows)})."
    )


if __name__ == "__main__":
    asyncio.run(main())
