#!/usr/bin/env python3
"""
Step 5: Load Cleaned Datasets into MySQL 8.4+ and Execute All 6 Analytical Queries.

Connection defaults:
- Uses MYSQL_UNIX_SOCKET=/tmp/radar_mysql84.sock (port 3307) when present, otherwise standard
  localhost port 3306 (overridable via MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pymysql

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "cleaned"
SQL_DIR = ROOT / "sql"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_mysql_conn(database: str | None = None) -> pymysql.connections.Connection:
    sock_default = "/tmp/radar_mysql84.sock" if Path("/tmp/radar_mysql84.sock").exists() else ""
    unix_sock = os.environ.get("MYSQL_UNIX_SOCKET", sock_default)
    host = os.environ.get("MYSQL_HOST", "127.0.0.1")
    port = int(os.environ.get("MYSQL_PORT", "3307" if unix_sock else "3306"))
    user = os.environ.get("MYSQL_USER", "root")
    password = os.environ.get("MYSQL_PASSWORD", "")

    kwargs: dict[str, Any] = {
        "user": user,
        "password": password,
        "charset": "utf8mb4",
        "autocommit": True,
    }
    if database:
        kwargs["database"] = database
    if unix_sock and Path(unix_sock).exists():
        kwargs["unix_socket"] = unix_sock
    else:
        kwargs["host"] = host
        kwargs["port"] = port
    return pymysql.connect(**kwargs)


def split_sql_statements(sql_text: str) -> list[str]:
    """Strip single-line `--` comments and split SQL script into executable statements."""
    lines = [ln for ln in sql_text.splitlines() if not ln.strip().startswith("--")]
    cleaned = "\n".join(lines)
    return [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]


def val_or_none(v: Any, is_int: bool = False, is_float: bool = False) -> Any:
    if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
        return None
    if is_int:
        return int(round(float(v)))
    if is_float:
        return float(v)
    return str(v)


def load_tables(conn: pymysql.connections.Connection) -> dict[str, int]:
    schema_sql = (SQL_DIR / "schema.sql").read_text(encoding="utf-8")
    with conn.cursor() as cur:
        for stmt in split_sql_statements(schema_sql):
            cur.execute(stmt)

    df_films = pd.read_csv(CLEAN_DIR / "films.csv")
    df_aliases = pd.read_csv(CLEAN_DIR / "film_title_aliases.csv")
    df_buzz = pd.read_csv(CLEAN_DIR / "daily_buzz.csv")
    df_reviews = pd.read_csv(CLEAN_DIR / "audience_reviews_scored.csv")

    with conn.cursor() as cur:
        cur.execute("USE release_day_radar")

        # 1. Insert films
        film_sql = """
        INSERT INTO films (
            film_id, canonical_title, wiki_page, wikidata_qid, imdb_id, language, is_regional,
            release_date, runtime_min, genres, director, budget_cr, opening_day_cr,
            opening_weekend_cr, week1_cr, domestic_gross_cr, overseas_gross_cr,
            worldwide_gross_cr, roi_ratio, opening_day_share_pct, opening_day_multiplier,
            release_window_wiki_edits, critic_vader_compound, critic_ml_pos_prob,
            critic_sentiment_index, pre7_wiki_views, weekend_wiki_views, retention_ratio_72h,
            buzz_half_life_days, norm_pre7_views_z, norm_roi_z
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        """
        film_rows = [
            (
                r["film_id"],
                r["canonical_title"],
                r["wiki_page"],
                r["wikidata_qid"],
                val_or_none(r.get("imdb_id")),
                r["language"],
                int(r["is_regional"]),
                r["release_date"],
                val_or_none(r.get("runtime_min"), is_int=True),
                val_or_none(r.get("genres")),
                val_or_none(r.get("director")),
                val_or_none(r.get("budget_cr"), is_float=True),
                val_or_none(r.get("opening_day_cr"), is_float=True),
                val_or_none(r.get("opening_weekend_cr"), is_float=True),
                val_or_none(r.get("week1_cr"), is_float=True),
                val_or_none(r.get("domestic_gross_cr"), is_float=True),
                val_or_none(r.get("overseas_gross_cr"), is_float=True),
                float(r["worldwide_gross_cr"]),
                val_or_none(r.get("roi_ratio"), is_float=True),
                val_or_none(r.get("opening_day_share_pct"), is_float=True),
                val_or_none(r.get("opening_day_multiplier"), is_float=True),
                int(r.get("release_window_wiki_edits", 0)),
                val_or_none(r.get("critic_vader_compound"), is_float=True),
                val_or_none(r.get("critic_ml_pos_prob"), is_float=True),
                val_or_none(r.get("critic_sentiment_index"), is_float=True),
                int(r.get("pre7_wiki_views", 0)),
                int(r.get("weekend_wiki_views", 0)),
                val_or_none(r.get("retention_ratio_72h"), is_float=True),
                val_or_none(r.get("buzz_half_life_days"), is_int=True),
                val_or_none(r.get("norm_pre7_views_z"), is_float=True),
                val_or_none(r.get("norm_roi_z"), is_float=True),
            )
            for _, r in df_films.iterrows()
        ]
        cur.executemany(film_sql, film_rows)

        # 2. Insert film_title_aliases
        alias_sql = """
        INSERT INTO film_title_aliases (film_id, source_name, raw_title_variant, match_rule)
        VALUES (%s, %s, %s, %s)
        """
        alias_rows = [
            (r["film_id"], r["source_name"], r["raw_title_variant"], r["match_rule"])
            for _, r in df_aliases.iterrows()
        ]
        cur.executemany(alias_sql, alias_rows)

        # 3. Insert daily_buzz
        buzz_sql = """
        INSERT INTO daily_buzz (
            film_id, obs_date, days_from_release, wiki_pageviews,
            wiki_views_indexed_day0, reddit_post_count, reddit_comment_count,
            reddit_mean_sentiment, is_missing_precreation
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        buzz_rows = [
            (
                r["film_id"],
                r["obs_date"],
                int(r["days_from_release"]),
                int(r["wiki_pageviews"]),
                val_or_none(r.get("wiki_views_indexed_day0"), is_float=True),
                int(r.get("reddit_post_count", 0)),
                int(r.get("reddit_comment_count", 0)),
                val_or_none(r.get("reddit_mean_sentiment"), is_float=True),
                int(r.get("is_missing_precreation", 0)),
            )
            for _, r in df_buzz.iterrows()
        ]
        cur.executemany(buzz_sql, buzz_rows)

        # 4. Insert audience_reviews in batches
        rev_sql = """
        INSERT INTO audience_reviews (
            review_id, film_id, source_type, subreddit, created_utc, days_from_release,
            score, word_count, vader_compound, ml_pos_prob, hybrid_sentiment,
            aspect_story, aspect_acting, aspect_music, aspect_vfx_action, aspect_pacing,
            is_near_duplicate, is_burst_anomaly, clean_text_excerpt
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        rev_rows = [
            (
                str(r["review_id"])[:40],
                r["film_id"],
                str(r["source_type"])[:30],
                val_or_none(r.get("subreddit")),
                str(r["created_utc"])[:19].replace("T", " "),
                int(r["days_from_release"]),
                int(r.get("score", 0)),
                int(r.get("word_count", 0)),
                float(r["vader_compound"]),
                float(r["ml_pos_prob"]),
                float(r["hybrid_sentiment"]),
                int(r["aspect_story"]),
                int(r["aspect_acting"]),
                int(r["aspect_music"]),
                int(r["aspect_vfx_action"]),
                int(r["aspect_pacing"]),
                int(r["is_near_duplicate"]),
                int(r["is_burst_anomaly"]),
                str(r["clean_text_excerpt"])[:395],
            )
            for _, r in df_reviews.iterrows()
        ]
        for i in range(0, len(rev_rows), 1000):
            cur.executemany(rev_sql, rev_rows[i : i + 1000])

        counts: dict[str, int] = {}
        for tbl in ("films", "film_title_aliases", "daily_buzz", "audience_reviews"):
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            counts[tbl] = int(cur.fetchone()[0])

    assert counts["films"] == len(df_films)
    assert counts["film_title_aliases"] == len(df_aliases)
    assert counts["daily_buzz"] == len(df_buzz)
    assert counts["audience_reviews"] == len(df_reviews)
    return counts


def run_queries(conn: pymysql.connections.Connection) -> str:
    sql_raw = (SQL_DIR / "queries.sql").read_text(encoding="utf-8")
    # Split preserving query headers
    blocks = re.split(r"(?=^-- Q\d+:)", sql_raw, flags=re.M)
    out_lines: list[str] = []

    with conn.cursor() as cur:
        cur.execute("SELECT VERSION()")
        ver = cur.fetchone()[0]
        out_lines.append(f"MySQL Server Version: {ver}")
        out_lines.append("Database: release_day_radar\n")
        cur.execute("USE release_day_radar")

        for blk in blocks:
            blk = blk.strip()
            if not blk.startswith("-- Q"):
                continue
            header_line = blk.splitlines()[0]
            stmts = split_sql_statements(blk)
            if not stmts:
                continue
            out_lines.append("=" * 90)
            out_lines.append(header_line)
            out_lines.append("=" * 90)
            cur.execute(stmts[0])
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
            df_res = pd.DataFrame(rows, columns=cols)
            out_lines.append(df_res.to_string(index=False))
            out_lines.append(f"({len(df_res)} rows returned)\n")

    report_txt = "\n".join(out_lines)
    (OUT_DIR / "sql_query_results.txt").write_text(report_txt, encoding="utf-8")
    return report_txt


def main() -> None:
    conn = get_mysql_conn()
    try:
        counts = load_tables(conn)
        print("=== MYSQL LOAD VERIFIED ===")
        for tbl, cnt in counts.items():
            print(f"  {tbl:22s}: {cnt:,} rows")
        report_txt = run_queries(conn)
        print("\n=== ALL 6 MYSQL QUERIES EXECUTED ===")
        print(report_txt[:2500])
    finally:
        conn.close()


if __name__ == "__main__":
    main()
