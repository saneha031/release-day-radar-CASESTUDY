#!/usr/bin/env python3
"""
Step 2: Collect Real 2025-26 Film Data Across 5 Sources and All 3 Data Shapes.

Sources:
1. Structured (HTML tables + Infobox/Box Office): Wikipedia 2025/2026 Box Office Lists & Film Pages
2. Semi-structured JSON API #1: Wikidata Action API (wbgetentities + entity labels)
3. Semi-structured JSON API #2: Wikimedia REST Pageviews API (Day -14 to Day +14) + Revisions
4. Unstructured Free Text (Archive JSON API): Arctic Shift Reddit Archive (PII stripped immediately)
5. Unstructured Big-Data & Practice Corpus + Critics: Stanford IMDb 50K Parquet + Wikipedia Reception

Ethical & Privacy Guardrails:
- Official/public documented APIs only; polite User-Agent and rate-limiting respected.
- All Reddit usernames (author, author_fullname, author_flair_text) and profile links are dropped
  in memory immediately upon ingestion and NEVER written to disk.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "outputs"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "ReleaseDayRadarAcademic/1.0 (Saneha Sharma; DataStorytellingModule1)"
}

COHORT: list[dict[str, Any]] = [
    {
        "film_id": "F01",
        "canonical_title": "Dhurandhar",
        "wiki_page": "Dhurandhar",
        "pv_pages": ["Dhurandhar"],
        "wikidata_qid": "Q135230927",
        "language": "Hindi",
        "release_date": "2025-12-05",
        "subreddits": ["bollywood", "BollyBlindsNGossip"],
        "patterns": [r"\bdhurandhar\b"],
        "exclude_patterns": [r"the revenge", r"part\s*2", r"dhurandhar\s*2"],
    },
    {
        "film_id": "F02",
        "canonical_title": "Dhurandhar: The Revenge",
        "wiki_page": "Dhurandhar:_The_Revenge",
        "pv_pages": ["Dhurandhar:_The_Revenge"],
        "wikidata_qid": "Q137998501",
        "language": "Hindi",
        "release_date": "2026-03-19",
        "subreddits": ["bollywood", "BollyBlindsNGossip"],
        "patterns": [r"\bdhurandhar\b"],
        "exclude_patterns": [],
    },
    {
        "film_id": "F03",
        "canonical_title": "Chhaava",
        "wiki_page": "Chhaava",
        "pv_pages": ["Chhaava"],
        "wikidata_qid": "Q127012906",
        "language": "Hindi",
        "release_date": "2025-02-14",
        "subreddits": ["bollywood", "BollyBlindsNGossip"],
        "patterns": [r"\bchhaava\b", r"\bchhava\b"],
        "exclude_patterns": [],
    },
    {
        "film_id": "F04",
        "canonical_title": "Saiyaara",
        "wiki_page": "Saiyaara_(film)",
        "pv_pages": ["Saiyaara", "Saiyaara_(2025_film)", "Saiyaara_(film)"],
        "wikidata_qid": "Q135393743",
        "language": "Hindi",
        "release_date": "2025-07-18",
        "subreddits": ["bollywood", "BollyBlindsNGossip"],
        "patterns": [r"\bsaiyaara\b", r"\bsaiyara\b"],
        "exclude_patterns": [],
    },
    {
        "film_id": "F05",
        "canonical_title": "Border 2",
        "wiki_page": "Border_2",
        "pv_pages": ["Border_2"],
        "wikidata_qid": "Q126734387",
        "language": "Hindi",
        "release_date": "2026-01-23",
        "subreddits": ["bollywood", "BollyBlindsNGossip"],
        "patterns": [r"\bborder\s*2\b"],
        "exclude_patterns": [],
    },
    {
        "film_id": "F06",
        "canonical_title": "Sitaare Zameen Par",
        "wiki_page": "Sitaare_Zameen_Par",
        "pv_pages": ["Sitaare_Zameen_Par"],
        "wikidata_qid": "Q125637377",
        "language": "Hindi",
        "release_date": "2025-06-20",
        "subreddits": ["bollywood", "BollyBlindsNGossip"],
        "patterns": [r"\bsitaare\b", r"\bsitare\b", r"\bszp\b"],
        "exclude_patterns": [],
    },
    {
        "film_id": "F07",
        "canonical_title": "Housefull 5",
        "wiki_page": "Housefull_5",
        "pv_pages": ["Housefull_5"],
        "wikidata_qid": "Q125918989",
        "language": "Hindi",
        "release_date": "2025-06-06",
        "subreddits": ["bollywood", "BollyBlindsNGossip"],
        "patterns": [r"\bhousefull\s*5\b", r"\bhf5\b"],
        "exclude_patterns": [],
    },
    {
        "film_id": "F08",
        "canonical_title": "War 2",
        "wiki_page": "War_2_(film)",
        "pv_pages": ["War_2_(film)"],
        "wikidata_qid": "Q124852530",
        "language": "Hindi",
        "release_date": "2025-08-14",
        "subreddits": ["bollywood", "BollyBlindsNGossip"],
        "patterns": [r"\bwar\s*2\b"],
        "exclude_patterns": [r"world war 2", r"god of war 2"],
    },
    {
        "film_id": "F09",
        "canonical_title": "Sikandar",
        "wiki_page": "Sikandar_(2025_film)",
        "pv_pages": ["Sikandar_(2025_film)"],
        "wikidata_qid": "Q125861557",
        "language": "Hindi",
        "release_date": "2025-03-30",
        "subreddits": ["bollywood", "BollyBlindsNGossip"],
        "patterns": [r"\bsikandar\b"],
        "exclude_patterns": [r"sikandar\s*ka\s*muqaddar", r"alexander"],
    },
    {
        "film_id": "F10",
        "canonical_title": "Coolie",
        "wiki_page": "Coolie_(2025_film)",
        "pv_pages": ["Coolie_(2025_film)"],
        "wikidata_qid": "Q127118132",
        "language": "Tamil",
        "release_date": "2025-08-14",
        "subreddits": ["kollywood"],
        "patterns": [r"\bcoolie\b"],
        "exclude_patterns": [r"coolie\s*no\.?\s*1", r"amitabh"],
    },
    {
        "film_id": "F11",
        "canonical_title": "Lokah Chapter 1: Chandra",
        "wiki_page": "Lokah_Chapter_1:_Chandra",
        "pv_pages": ["Lokah_Chapter_1:_Chandra"],
        "wikidata_qid": "Q134972728",
        "language": "Malayalam",
        "release_date": "2025-08-28",
        "subreddits": ["MalayalamMovies"],
        "patterns": [r"\blokah\b", r"\bchandra\b"],
        "exclude_patterns": [],
    },
    {
        "film_id": "F12",
        "canonical_title": "L2: Empuraan",
        "wiki_page": "L2:_Empuraan",
        "pv_pages": ["L2:_Empuraan"],
        "wikidata_qid": "Q114585733",
        "language": "Malayalam",
        "release_date": "2025-03-27",
        "subreddits": ["MalayalamMovies"],
        "patterns": [r"\bempuraan\b", r"\bl2e?\b"],
        "exclude_patterns": [],
    },
    {
        "film_id": "F13",
        "canonical_title": "They Call Him OG",
        "wiki_page": "They_Call_Him_OG",
        "pv_pages": ["They_Call_Him_OG"],
        "wikidata_qid": "Q121031985",
        "language": "Telugu",
        "release_date": "2025-09-25",
        "subreddits": ["tollywood"],
        "patterns": [r"they call him og", r"\bog\b"],
        "exclude_patterns": [],
    },
    {
        "film_id": "F14",
        "canonical_title": "Game Changer",
        "wiki_page": "Game_Changer_(film)",
        "pv_pages": ["Game_Changer_(film)"],
        "wikidata_qid": "Q110917109",
        "language": "Telugu",
        "release_date": "2025-01-10",
        "subreddits": ["tollywood"],
        "patterns": [r"\bgame\s*changer\b"],
        "exclude_patterns": [],
    },
]

LIST_PAGES = [
    ("List_of_Hindi_films_of_2025", "Hindi", 2025),
    ("List_of_Hindi_films_of_2026", "Hindi", 2026),
    ("List_of_Tamil_films_of_2025", "Tamil", 2025),
    ("List_of_Malayalam_films_of_2025", "Malayalam", 2025),
    ("List_of_Telugu_films_of_2025", "Telugu", 2025),
]


def req_get(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 20,
    retries: int = 4,
    backoff: float = 1.5,
    allow_404: bool = False,
) -> requests.Response | None:
    """HTTP GET with exponential backoff and polite retry handling."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if allow_404 and resp.status_code == 404:
                return None
            if resp.status_code in (422, 429, 500, 502, 503, 504):
                if attempt < retries - 1:
                    time.sleep(backoff * (2**attempt))
                continue
            resp.raise_for_status()
        except requests.RequestException:
            if attempt == retries - 1:
                if allow_404:
                    return None
                raise
            time.sleep(backoff * (2**attempt))
    return None


def collect_wikipedia_list_tables() -> pd.DataFrame:
    """Source 1A: Parse HTML box-office collection tables from Wikipedia 2025/2026 lists."""
    print("[1/5] Collecting Wikipedia 2025-26 Box Office HTML tables...")
    rows: list[dict[str, Any]] = []
    raw_html_dump: dict[str, str] = {}

    for page, lang, year in LIST_PAGES:
        resp = req_get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "parse",
                "page": page,
                "section": 1,
                "prop": "text",
                "format": "json",
            },
        )
        assert resp is not None
        html = resp.json()["parse"]["text"]["*"]
        raw_html_dump[page] = html
        soup = BeautifulSoup(html, "lxml")
        tables = soup.find_all("table", class_="wikitable")
        target_tbl = None
        for tbl in tables:
            hdrs = [th.get_text(" ", strip=True).lower() for th in tbl.find_all("th")]
            if any("gross" in h for h in hdrs) and any("title" in h or "film" in h for h in hdrs):
                target_tbl = tbl
                break
        if target_tbl is None:
            continue

        trs = target_tbl.find_all("tr")
        headers = [re.sub(r"\s+", " ", th.get_text(" ", strip=True)) for th in trs[0].find_all(["th", "td"])]
        for tr in trs[1:]:
            cells = tr.find_all(["th", "td"])
            if len(cells) < 3:
                continue
            vals = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in cells]
            # Extract wiki link for title
            wiki_href = ""
            for c in cells[:3]:
                a = c.find("a", href=re.compile(r"^/wiki/"))
                if a and "List_of_" not in a["href"]:
                    wiki_href = urllib.parse.unquote(a["href"].replace("/wiki/", ""))
                    break
            row_dict = {
                "source_list_page": page,
                "list_language": lang,
                "list_year": year,
                "wiki_link_slug": wiki_href,
            }
            for idx, h in enumerate(headers):
                if idx < len(vals):
                    row_dict[h] = vals[idx]
            rows.append(row_dict)
        time.sleep(0.25)

    with open(RAW_DIR / "wiki_boxoffice_lists_raw.json", "w", encoding="utf-8") as f:
        json.dump(raw_html_dump, f, ensure_ascii=False, indent=2)

    df = pd.DataFrame(rows)
    df.to_csv(RAW_DIR / "wiki_boxoffice_tables_raw.csv", index=False)
    print(f"   -> Saved {len(df)} box-office table rows across {len(LIST_PAGES)} Wikipedia list pages.")
    return df


def extract_infobox_field(wikitext: str, field: str) -> str:
    """Extract raw single-line or template value from Wikipedia film infobox."""
    m = re.search(rf"^\|\s*{re.escape(field)}\s*=\s*(.+)$", wikitext, flags=re.I | re.M)
    if not m:
        return ""
    val = m.group(1).strip()
    # Strip HTML comments
    val = re.sub(r"<!--.*?-->", "", val, flags=re.S).strip()
    return val


def collect_wikipedia_film_pages() -> list[dict[str, Any]]:
    """Source 1B & 5B: Infobox, Box Office section, Reception section, and release-window revisions."""
    print("[2/5] Collecting Wikipedia individual film Infobox, Box Office & Critical Reception...")
    film_records: list[dict[str, Any]] = []

    for film in COHORT:
        page = film["wiki_page"]
        # Fetch infobox wikitext (section 0) and section index
        q_resp = req_get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "titles": page,
                "prop": "pageprops|revisions",
                "rvprop": "content",
                "rvslots": "main",
                "rvsection": 0,
                "format": "json",
            },
        )
        assert q_resp is not None
        pages_dict = q_resp.json()["query"]["pages"]
        pg = next(iter(pages_dict.values()))
        wikitext0 = pg.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("*", "")

        sec_resp = req_get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "parse", "page": page, "prop": "sections", "format": "json"},
        )
        assert sec_resp is not None
        sections = sec_resp.json()["parse"]["sections"]

        def get_section_text(keywords: tuple[str, ...]) -> tuple[str, str]:
            idx = next(
                (s["index"] for s in sections if any(kw in s["line"].lower() for kw in keywords)),
                None,
            )
            if idx is None:
                return "", ""
            p_resp = req_get(
                "https://en.wikipedia.org/w/api.php",
                params={"action": "parse", "page": page, "section": idx, "prop": "text", "format": "json"},
            )
            assert p_resp is not None
            raw_html = p_resp.json()["parse"]["text"]["*"]
            soup = BeautifulSoup(raw_html, "lxml")
            # Remove reference citation blocks and edit links
            for tag in soup.select("span.mw-editsection, div.reflist, ol.references, sup.reference"):
                tag.decompose()
            clean_txt = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
            return raw_html, clean_txt

        bo_html, bo_text = get_section_text(("box office", "commercial"))
        rec_html, rec_text = get_section_text(("critical", "reception", "response"))
        # If reception top section is short header-only, also grab subsections under Reception
        rec_sub_texts: list[str] = []
        rec_parent = next((s for s in sections if any(k in s["line"].lower() for k in ("reception", "critical"))), None)
        if rec_parent:
            p_num = rec_parent["number"]
            for s in sections:
                if s["number"].startswith(p_num + ".") and "box office" not in s["line"].lower():
                    sr = req_get(
                        "https://en.wikipedia.org/w/api.php",
                        params={"action": "parse", "page": page, "section": s["index"], "prop": "text", "format": "json"},
                    )
                    if sr is not None:
                        sp = BeautifulSoup(sr.json()["parse"]["text"]["*"], "lxml")
                        for tag in sp.select("span.mw-editsection, div.reflist, ol.references, sup.reference"):
                            tag.decompose()
                        rec_sub_texts.append(re.sub(r"\s+", " ", sp.get_text(" ", strip=True)).strip())
        full_rec_text = " ".join([rec_text] + rec_sub_texts).strip()

        # Release-window Wikipedia edit velocity [-1d, +3d]
        rel_dt = dt.date.fromisoformat(film["release_date"])
        rv_start = (rel_dt - dt.timedelta(days=1)).isoformat() + "T00:00:00Z"
        rv_end = (rel_dt + dt.timedelta(days=4)).isoformat() + "T00:00:00Z"
        rv_resp = req_get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "titles": page,
                "prop": "revisions",
                "rvprop": "ids|timestamp|size",
                "rvstart": rv_end,
                "rvend": rv_start,
                "rvlimit": 500,
                "format": "json",
            },
        )
        assert rv_resp is not None
        rv_pg = next(iter(rv_resp.json()["query"]["pages"].values()))
        revs = rv_pg.get("revisions", [])

        film_records.append(
            {
                "film_id": film["film_id"],
                "canonical_title": film["canonical_title"],
                "wiki_page": page,
                "language": film["language"],
                "release_date": film["release_date"],
                "wikidata_qid": pg.get("pageprops", {}).get("wikibase_item", film["wikidata_qid"]),
                "infobox_raw_title": extract_infobox_field(wikitext0, "name"),
                "infobox_raw_released": extract_infobox_field(wikitext0, "released"),
                "infobox_raw_runtime": extract_infobox_field(wikitext0, "runtime"),
                "infobox_raw_budget": extract_infobox_field(wikitext0, "budget"),
                "infobox_raw_gross": extract_infobox_field(wikitext0, "gross"),
                "infobox_raw_language": extract_infobox_field(wikitext0, "language"),
                "box_office_text": bo_text,
                "reception_text": full_rec_text,
                "release_window_wiki_edits": len(revs),
            }
        )
        time.sleep(0.25)

    with open(RAW_DIR / "wiki_films_raw.json", "w", encoding="utf-8") as f:
        json.dump(film_records, f, ensure_ascii=False, indent=2)

    pd.DataFrame(film_records).drop(columns=["box_office_text", "reception_text"]).to_csv(
        RAW_DIR / "wiki_film_boxoffice_raw.csv", index=False
    )
    print(f"   -> Saved raw Wikipedia Infobox/BoxOffice/Reception for {len(film_records)} films.")
    return film_records


def collect_wikidata_json() -> dict[str, Any]:
    """Source 2: Wikidata Action API JSON (wbgetentities + label resolution for linked QIDs)."""
    print("[3/5] Collecting Wikidata JSON entities...")
    qids = "|".join(f["wikidata_qid"] for f in COHORT)
    resp = req_get(
        "https://www.wikidata.org/w/api.php",
        params={
            "action": "wbgetentities",
            "ids": qids,
            "props": "labels|descriptions|claims|sitelinks",
            "languages": "en",
            "format": "json",
        },
    )
    assert resp is not None
    raw_data = resp.json()

    # Collect linked QIDs for genre (P136), director (P57), language (P364), producer (P272)
    linked_qids: set[str] = set()
    for ent in raw_data.get("entities", {}).values():
        claims = ent.get("claims", {})
        for prop in ("P136", "P57", "P364", "P272"):
            for cl in claims.get(prop, [])[:5]:
                dv = cl.get("mainsnak", {}).get("datavalue", {}).get("value", {})
                if isinstance(dv, dict) and "id" in dv:
                    linked_qids.add(dv["id"])

    linked_labels: dict[str, str] = {}
    linked_list = sorted(linked_qids)
    for i in range(0, len(linked_list), 45):
        batch = "|".join(linked_list[i : i + 45])
        lresp = req_get(
            "https://www.wikidata.org/w/api.php",
            params={
                "action": "wbgetentities",
                "ids": batch,
                "props": "labels",
                "languages": "en",
                "format": "json",
            },
        )
        assert lresp is not None
        for qid, lent in lresp.json().get("entities", {}).items():
            linked_labels[qid] = lent.get("labels", {}).get("en", {}).get("value", qid)
        time.sleep(0.2)

    out_payload = {"entities": raw_data.get("entities", {}), "linked_labels": linked_labels}
    with open(RAW_DIR / "wikidata_films_raw.json", "w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)
    print(f"   -> Saved Wikidata JSON for {len(raw_data.get('entities', {}))} films + {len(linked_labels)} linked entities.")
    return out_payload


def collect_wikimedia_pageviews() -> list[dict[str, Any]]:
    """Source 3: Wikimedia REST Pageviews API (Day -14 to Day +14) with redirect slug handling."""
    print("[4/5] Collecting Wikimedia daily Pageviews JSON (Day -14 to Day +14)...")
    all_responses: list[dict[str, Any]] = []

    for film in COHORT:
        rel_dt = dt.date.fromisoformat(film["release_date"])
        s_str = (rel_dt - dt.timedelta(days=14)).strftime("%Y%m%d")
        e_str = (rel_dt + dt.timedelta(days=14)).strftime("%Y%m%d")

        for pv_slug in film["pv_pages"]:
            enc_slug = urllib.parse.quote(pv_slug, safe="")
            url = (
                "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
                f"en.wikipedia/all-access/user/{enc_slug}/daily/{s_str}/{e_str}"
            )
            resp = req_get(url, allow_404=True)
            items = resp.json().get("items", []) if resp is not None else []
            all_responses.append(
                {
                    "film_id": film["film_id"],
                    "canonical_title": film["canonical_title"],
                    "release_date": film["release_date"],
                    "queried_wiki_slug": pv_slug,
                    "status": 200 if resp is not None else 404,
                    "items": items,
                }
            )
            time.sleep(0.2)

    with open(RAW_DIR / "wiki_pageviews_raw.json", "w", encoding="utf-8") as f:
        json.dump(all_responses, f, ensure_ascii=False, indent=2)
    total_items = sum(len(x["items"]) for x in all_responses)
    print(f"   -> Saved Wikimedia Pageviews JSON ({total_items} daily item records across {len(all_responses)} slug queries).")
    return all_responses


def strip_reddit_pii(obj: dict[str, Any], keep_fields: tuple[str, ...]) -> dict[str, Any]:
    """Enforce Ground Rule #2: strip usernames, flairs, and profile URLs immediately."""
    cleaned = {k: obj.get(k) for k in keep_fields}
    # Redact any u/username mentions inside text body as an extra privacy safeguard
    for txt_col in ("title", "selftext", "body"):
        if txt_col in cleaned and isinstance(cleaned[txt_col], str):
            cleaned[txt_col] = re.sub(r"(?i)\b/?u/[A-Za-z0-9_-]{3,}\b", "[USER]", cleaned[txt_col])
    return cleaned


def match_film_post(post: dict[str, Any], film: dict[str, Any]) -> bool:
    """Check whether a Reddit submission belongs to the target film without false positives."""
    text = f"{post.get('title', '')} {post.get('selftext', '')}".lower()
    if any(re.search(ex, text, flags=re.I) for ex in film["exclude_patterns"]):
        return False
    return any(re.search(pat, text, flags=re.I) for pat in film["patterns"])


def fetch_arctic_posts_day_cached(
    subreddit: str,
    start_date: dt.date,
    end_date: dt.date,
    day_cache: dict[tuple[str, str], list[dict[str, Any]]],
    post_fields: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Fetch Reddit submissions from Arctic Shift in 2-day chunks (splitting to 1-day on 422)."""
    collected: list[dict[str, Any]] = []
    cur = start_date
    url = "https://arctic-shift.photon-reddit.com/api/posts/search"
    while cur <= end_date:
        days_left = (end_date - cur).days + 1
        step = min(2, days_left)
        day_keys = [(subreddit, (cur + dt.timedelta(days=i)).isoformat()) for i in range(step)]
        if all(k in day_cache for k in day_keys):
            for k in day_keys:
                collected.extend(day_cache[k])
            cur += dt.timedelta(days=step)
            continue

        nxt = cur + dt.timedelta(days=step)
        resp = req_get(
            url,
            params={"subreddit": subreddit, "after": cur.isoformat(), "before": nxt.isoformat(), "limit": 100},
            timeout=14,
            retries=1,
            backoff=0.8,
            allow_404=True,
        )
        if resp is not None:
            cleaned = [strip_reddit_pii(p, post_fields) for p in resp.json().get("data", [])]
            for d_i in range(step):
                d_str = (cur + dt.timedelta(days=d_i)).isoformat()
                day_cache[(subreddit, d_str)] = cleaned if d_i == 0 else []
            collected.extend(cleaned)
        else:
            # Fallback to 1-day chunks if 2-day chunk timed out
            for d_i in range(step):
                d_cur = cur + dt.timedelta(days=d_i)
                k = (subreddit, d_cur.isoformat())
                if k not in day_cache:
                    r1 = req_get(
                        url,
                        params={
                            "subreddit": subreddit,
                            "after": d_cur.isoformat(),
                            "before": (d_cur + dt.timedelta(days=1)).isoformat(),
                            "limit": 100,
                        },
                        timeout=14,
                        retries=2,
                        backoff=1.0,
                        allow_404=True,
                    )
                    day_cache[k] = [strip_reddit_pii(p, post_fields) for p in r1.json().get("data", [])] if r1 else []
                    time.sleep(0.35)
                collected.extend(day_cache[k])
        cur = nxt
        time.sleep(0.35)
    return collected


def collect_reddit_arctic_shift() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Source 4: Collect anonymized Reddit posts & comments across 2025-26 release windows."""
    print("[5/5] Collecting Arctic Shift Reddit posts & comments (anonymizing immediately)...", flush=True)
    day_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

    matched_posts_all: list[dict[str, Any]] = []
    comments_all: list[dict[str, Any]] = []
    seen_post_film: set[tuple[str, str]] = set()
    seen_comment_film: set[tuple[str, str]] = set()

    post_fields = ("id", "subreddit", "created_utc", "title", "selftext", "score", "num_comments")
    comment_fields = ("id", "link_id", "parent_id", "subreddit", "created_utc", "body", "score")

    def gather_for_film(
        film: dict[str, Any], days_before: int, days_after: int, subs: list[str]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        rel_dt = dt.date.fromisoformat(film["release_date"])
        s_dt = rel_dt - dt.timedelta(days=days_before)
        e_dt = rel_dt + dt.timedelta(days=days_after)
        film_posts: list[dict[str, Any]] = []

        for sub in subs:
            raw_posts = fetch_arctic_posts_day_cached(sub, s_dt, e_dt, day_cache, post_fields)
            for p in raw_posts:
                if match_film_post(p, film) and (film["film_id"], p["id"]) not in seen_post_film:
                    seen_post_film.add((film["film_id"], p["id"]))
                    p_copy = dict(p)
                    p_copy["matched_film_id"] = film["film_id"]
                    p_copy["raw_query_alias"] = film["canonical_title"]
                    film_posts.append(p_copy)

        # Fetch comments for top 15 posts by num_comments (up to 100 comments each)
        film_posts_sorted = sorted(film_posts, key=lambda x: x.get("num_comments") or 0, reverse=True)[:15]
        film_comments: list[dict[str, Any]] = []
        for p in film_posts_sorted:
            if (p.get("num_comments") or 0) == 0:
                continue
            c_resp = req_get(
                "https://arctic-shift.photon-reddit.com/api/comments/search",
                params={"link_id": p["id"], "limit": 100},
                timeout=15,
                retries=2,
                backoff=1.0,
                allow_404=True,
            )
            if c_resp is not None:
                for raw_c in c_resp.json().get("data", []):
                    if (film["film_id"], raw_c.get("id", "")) in seen_comment_film:
                        continue
                    seen_comment_film.add((film["film_id"], raw_c.get("id", "")))
                    c_clean = strip_reddit_pii(raw_c, comment_fields)
                    c_clean["matched_film_id"] = film["film_id"]
                    c_clean["matched_post_title"] = p.get("title", "")
                    film_comments.append(c_clean)
            time.sleep(0.25)
        return film_posts, film_comments

    for film in COHORT:
        f_posts, f_comments = gather_for_film(film, days_before=3, days_after=14, subs=film["subreddits"])
        if len(f_comments) < 40:
            extra_posts, extra_comments = gather_for_film(film, days_before=10, days_after=21, subs=film["subreddits"])
            f_posts.extend(extra_posts)
            f_comments.extend(extra_comments)

        matched_posts_all.extend(f_posts)
        comments_all.extend(f_comments)
        print(
            f"   -> {film['film_id']} {film['canonical_title']:26s} | "
            f"posts={len(f_posts):3d} | comments={len(f_comments):4d}",
            flush=True,
        )

    with open(RAW_DIR / "reddit_posts_raw.json", "w", encoding="utf-8") as f:
        json.dump(matched_posts_all, f, ensure_ascii=False, indent=2)
    with open(RAW_DIR / "reddit_comments_raw.json", "w", encoding="utf-8") as f:
        json.dump(comments_all, f, ensure_ascii=False, indent=2)

    print(f"   -> Total anonymized Reddit records: {len(matched_posts_all)} posts, {len(comments_all)} comments.", flush=True)
    return matched_posts_all, comments_all


def download_imdb_50k() -> dict[str, int]:
    """Source 5A: Download Stanford IMDb 50K labelled movie reviews Parquet (25K train + 25K test)."""
    print("[Extra] Verifying / downloading Stanford IMDb 50K Parquet corpus...")
    urls = {
        "imdb_50k_train.parquet": "https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/plain_text/train-00000-of-00001.parquet",
        "imdb_50k_test.parquet": "https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/plain_text/test-00000-of-00001.parquet",
    }
    counts: dict[str, int] = {}
    for fname, url in urls.items():
        fpath = RAW_DIR / fname
        if not fpath.exists() or fpath.stat().st_size < 1_000_000:
            resp = req_get(url, timeout=60)
            assert resp is not None
            with open(fpath, "wb") as f:
                f.write(resp.content)
        df_part = pd.read_parquet(fpath)
        counts[fname] = len(df_part)
        print(f"   -> {fname}: {len(df_part):,} rows ({fpath.stat().st_size / (1024*1024):.2f} MB)")
    return counts


def main() -> None:
    access_ts = dt.datetime.now(dt.timezone.utc).isoformat()
    df_lists = collect_wikipedia_list_tables()
    film_records = collect_wikipedia_film_pages()
    wikidata_payload = collect_wikidata_json()
    pv_records = collect_wikimedia_pageviews()
    r_posts, r_comments = collect_reddit_arctic_shift()
    imdb_counts = download_imdb_50k()

    raw_bytes = sum(p.stat().st_size for p in RAW_DIR.glob("*") if p.is_file())
    summary = {
        "access_timestamp_utc": access_ts,
        "cohort_count": len(COHORT),
        "wiki_list_table_rows": int(len(df_lists)),
        "wiki_film_pages": int(len(film_records)),
        "wikidata_entities": int(len(wikidata_payload.get("entities", {}))),
        "wiki_pageview_rows": int(sum(len(x["items"]) for x in pv_records)),
        "reddit_posts": int(len(r_posts)),
        "reddit_comments": int(len(r_comments)),
        "imdb_train_rows": int(imdb_counts["imdb_50k_train.parquet"]),
        "imdb_test_rows": int(imdb_counts["imdb_50k_test.parquet"]),
        "total_raw_bytes": int(raw_bytes),
        "total_raw_mb": round(raw_bytes / (1024 * 1024), 2),
    }
    with open(OUT_DIR / "source_inventory_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== RAW COLLECTION AUDIT COMPLETE ===")
    print(json.dumps(summary, indent=2))

    print("\n=== DIAGNOSTIC AUDIT OF ALL 14 FILMS (INFOBOX + BOX OFFICE TEXT) ===")
    for r in film_records:
        print(f"\n[{r['film_id']}] {r['canonical_title']} ({r['language']}, {r['release_date']})")
        print(f"  Infobox Budget : {r['infobox_raw_budget']}")
        print(f"  Infobox Gross  : {r['infobox_raw_gross']}")
        print(f"  Infobox Runtime: {r['infobox_raw_runtime']}")
        print(f"  BO Text[:350]  : {r['box_office_text'][:350]}")


if __name__ == "__main__":
    main()
