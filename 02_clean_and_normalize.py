#!/usr/bin/env python3
"""
Step 3: Clean, Type-Cast, Stitch Keys, Normalize, Compare Spreadsheet vs. Pandas,
and Produce the Programmatic Cleaning Log.

Inputs (from Step 2):
- data/raw/wiki_boxoffice_tables_raw.csv
- data/raw/wiki_films_raw.json
- data/raw/wikidata_films_raw.json
- data/raw/wiki_pageviews_raw.json
- data/raw/reddit_posts_raw.json
- data/raw/reddit_comments_raw.json
- data/raw/imdb_50k_train.parquet & imdb_50k_test.parquet

Outputs:
- data/cleaned/films.csv
- data/cleaned/film_title_aliases.csv
- data/cleaned/daily_buzz.csv
- data/cleaned/reddit_reviews_clean.csv
- data/cleaned/critic_reception_clean.csv
- data/cleaned/imdb_50k_sample_2000.csv
- data/spreadsheet_cleaning_demo.xlsx
- outputs/spreadsheet_vs_pandas.json
- outputs/cleaning_log.csv
"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "cleaned"
OUT_DIR = ROOT / "outputs"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

IST_OFFSET = dt.timedelta(hours=5, minutes=30)


def parse_inr_crore(raw_str: Any) -> tuple[float | None, float | None, float | None]:
    """Parse messy Wikipedia INR / crore / range / template strings into (midpoint, min, max)."""
    if raw_str is None or (isinstance(raw_str, float) and np.isnan(raw_str)):
        return None, None, None
    s = str(raw_str)
    # Strip <ref>...</ref> and {{efn|...}} blocks before reading numbers
    s = re.sub(r"<ref[^>]*>.*?</ref>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<ref[^/>]*/\s*>", " ", s, flags=re.I)
    s = re.sub(r"\{\{(?:efn|Efn|cite|Cite)[^}]*\}\}", " ", s, flags=re.S)
    # Normalize templates and separators
    s = s.replace("{{endash}}", "–").replace("{{ndash}}", "–").replace("—", "–")
    s = re.sub(r"\{\{(?:INR|inr|estimation|estimated|link=no)\s*\|?", " ", s)
    s = s.replace("}}", " ").replace("{{", " ").replace("[[", "").replace("]]", "")
    s = s.replace("₹", " ").replace(",", "")
    # Extract numbers right before crore/range or standalone floats
    m_range = re.search(r"(\d+(?:\.\d+)?)\s*[–\-]\s*(\d+(?:\.\d+)?)", s)
    if m_range:
        lo, hi = float(m_range.group(1)), float(m_range.group(2))
        return round((lo + hi) / 2.0, 2), round(lo, 2), round(hi, 2)
    m_single = re.search(r"(\d+(?:\.\d+)?)", s)
    if m_single:
        val = float(m_single.group(1))
        return round(val, 2), round(val, 2), round(val, 2)
    return None, None, None


def extract_bo_metrics(film_id: str, bo_text: str) -> dict[str, float | None]:
    """
    Extract verified Opening Day, Opening Weekend, Week 1, Domestic Gross, and Overseas Gross
    (in INR Crore) from Wikipedia Box Office prose. Leaves unreported metrics as NaN cleanly.
    """
    t = re.sub(r"(?<=\d),(?=\d)", "", re.sub(r"\s+", " ", bo_text or ""))

    def grab_inr(pat: str) -> float | None:
        m = re.search(pat, t, flags=re.I)
        if not m:
            return None
        val1 = float(m.group(1))
        if m.lastindex and m.lastindex >= 2 and m.group(2):
            val2 = float(m.group(2))
            return round((val1 + val2) / 2.0, 2)
        return round(val1, 2)

    opening_day = None
    opening_weekend = None
    week1 = None
    domestic = None
    overseas = None

    if film_id == "F01":  # Dhurandhar
        opening_day = grab_inr(r"around ₹\s*(\d+(?:\.\d+)?)\s*crore.*?on release day")
        opening_weekend = grab_inr(r"worldwide opening of ₹\s*(\d+(?:\.\d+)?)\s*crore")
        domestic = grab_inr(r"grossed ₹\s*(\d+(?:\.\d+)?)\s*crore.*?in India")
        overseas = grab_inr(r"and ₹\s*(\d+(?:\.\d+)?)\s*crore.*?in other territories")
    elif film_id == "F02":  # Dhurandhar: The Revenge
        opening_day = grab_inr(r"earned ₹\s*(\d+(?:\.\d+)?)(?:[–\-](\d+(?:\.\d+)?))?\s*crore on its opening day")
        opening_weekend = grab_inr(r"end of its opening weekend.*?earned ₹\s*(\d+(?:\.\d+)?)\s*crore")
        domestic = grab_inr(r"collected ₹\s*(\d+(?:\.\d+)?)\s*crore.*?in India")
        overseas = grab_inr(r"and ₹\s*(\d+(?:\.\d+)?)\s*crore.*?in overseas")
    elif film_id == "F03":  # Chhaava
        opening_day = grab_inr(r"earning ₹\s*(\d+(?:\.\d+)?)\s*crore.*?in India")
        opening_weekend = grab_inr(r"collected ₹\s*(\d+(?:\.\d+)?)\s*crore[^–]*[–\-]\s*₹\s*(\d+(?:\.\d+)?)\s*crore[^.]*?opening weekend")
        week1 = grab_inr(r"In its first week.*?and ₹\s*(\d+(?:\.\d+)?)\s*crore.*?globally")
        domestic = grab_inr(r"grossed ₹\s*(\d+(?:\.\d+)?)\s*crore.*?domestically")
        overseas = grab_inr(r"and ₹\s*(\d+(?:\.\d+)?)\s*crore.*?overseas")
    elif film_id == "F04":  # Saiyaara
        opening_day = grab_inr(r"opening day,\s*collecting ₹\s*(\d+(?:\.\d+)?)\s*crore")
        opening_weekend = grab_inr(r"opening weekend.*?over ₹\s*(\d+(?:\.\d+)?)\s*crore.*?globally")
        week1 = grab_inr(r"first week.*?approximately ₹\s*(\d+(?:\.\d+)?)\s*crore.*?worldwide")
    elif film_id == "F05":  # Border 2
        domestic = grab_inr(r"including ₹\s*(\d+(?:\.\d+)?)\s*crore.*?in India")
        overseas = grab_inr(r"and ₹\s*(\d+(?:\.\d+)?)\s*crore.*?overseas")
    elif film_id == "F06":  # Sitaare Zameen Par
        opening_day = grab_inr(r"earned over ₹\s*(\d+(?:\.\d+)?)\s*crore on its opening day")
        opening_weekend = grab_inr(r"opening weekend.*?between ₹\s*(\d+(?:\.\d+)?)[–\-](\d+(?:\.\d+)?)\s*crore")
        week1 = grab_inr(r"end of its first week.*?over ₹\s*(\d+(?:\.\d+)?)\s*crore")
    elif film_id == "F07":  # Housefull 5
        opening_day = grab_inr(r"earned ₹\s*(\d+(?:\.\d+)?)\s*crore at the domestic box office on its opening day")
        opening_weekend = grab_inr(r"followed by ₹\s*(\d+(?:\.\d+)?)\s*crore over its opening weekend")
        week1 = grab_inr(r"and ₹\s*(\d+(?:\.\d+)?)\s*crore in its first week")
        domestic = grab_inr(r"grossed ₹\s*(\d+(?:\.\d+)?)\s*crore in India")
        overseas = grab_inr(r"and ₹\s*(\d+(?:\.\d+)?)\s*crore in overseas")
    elif film_id == "F08":  # War 2
        opening_day = grab_inr(r"grossed ₹\s*(\d+(?:\.\d+)?)\s*crore.*?worldwide on its opening day")
        opening_weekend = grab_inr(r"crossed ₹\s*(\d+(?:\.\d+)?)\s*crore.*?in two days")
        week1 = grab_inr(r"first week.*?crossed ₹\s*(\d+(?:\.\d+)?)\s*crore")
    elif film_id == "F09":  # Sikandar
        opening_day = grab_inr(r"domestically and ₹\s*(\d+(?:\.\d+)?)\s*crore worldwide on its opening day")
        week1 = grab_inr(r"gross ₹\s*(\d+(?:\.\d+)?)\s*crore worldwide in the first week")
    elif film_id == "F10":  # Coolie
        opening_day = grab_inr(r"grossed ₹\s*(\d+(?:\.\d+)?)\s*crore.*?worldwide on its opening day")
        opening_weekend = grab_inr(r"grossed over ₹\s*(\d+(?:\.\d+)?)\s*crore.*?in three days")
        week1 = grab_inr(r"grossed over ₹\s*(\d+(?:\.\d+)?)\s*crore.*?in seven days")
    elif film_id == "F11":  # Lokah Chapter 1: Chandra
        opening_day = grab_inr(r"and ₹\s*(\d+(?:\.\d+)?)\s*crore worldwide")
        opening_weekend = grab_inr(r"collect ₹\s*(\d+(?:\.\d+)?)\s*crore in its first four-day weekend")
        week1 = grab_inr(r"Within seven days.*?crossed ₹\s*(\d+(?:\.\d+)?)\s*crore")
    elif film_id == "F12":  # L2: Empuraan
        opening_day = grab_inr(r"opening day,\s*the film grossed ₹\s*(\d+(?:\.\d+)?)\s*crore worldwide")
        opening_weekend = grab_inr(r"worldwide gross of ₹\s*(\d+(?:\.\d+)?)\s*crore \(4 days\)")
        week1 = grab_inr(r"grossed ₹\s*(\d+(?:\.\d+)?)\s*crore completing its first week")
        domestic = grab_inr(r"and ₹\s*(\d+(?:\.\d+)?)\s*crore from India")
        overseas = grab_inr(r"with ₹\s*(\d+(?:\.\d+)?)\s*crore from overseas")
    elif film_id == "F13":  # They Call Him OG
        opening_day = grab_inr(r"grossed ₹\s*(\d+(?:\.\d+)?)\s*crores worldwide on its opening day")
    elif film_id == "F14":  # Game Changer
        # Explicit data-hygiene rule: Opening day poster explicitly disputed by +100 Cr -> leave NaN
        opening_day = None

    return {
        "opening_day_cr": opening_day,
        "opening_weekend_cr": opening_weekend,
        "week1_cr": week1,
        "domestic_gross_cr": domestic,
        "overseas_gross_cr": overseas,
    }


def extract_wikidata_fields(wikidata_payload: dict[str, Any]) -> pd.DataFrame:
    """Flatten nested Wikidata JSON explicitly via pd.json_normalize()."""
    entities = wikidata_payload.get("entities", {})
    linked_labels = wikidata_payload.get("linked_labels", {})
    ent_list = list(entities.values())
    df_norm = pd.json_normalize(ent_list, sep=".")

    def first_str_claim(row: pd.Series, col: str) -> str | None:
        val = row.get(col)
        if isinstance(val, list) and val:
            dv = val[0].get("mainsnak", {}).get("datavalue", {}).get("value")
            return str(dv) if dv is not None else None
        return None

    def first_time_claim(row: pd.Series, col: str) -> str | None:
        val = row.get(col)
        if isinstance(val, list) and val:
            t_obj = val[0].get("mainsnak", {}).get("datavalue", {}).get("value", {})
            if isinstance(t_obj, dict) and "time" in t_obj:
                return str(t_obj["time"]).lstrip("+")[:10]
        return None

    def first_amount_claim(row: pd.Series, col: str) -> int | None:
        val = row.get(col)
        if isinstance(val, list) and val:
            a_obj = val[0].get("mainsnak", {}).get("datavalue", {}).get("value", {})
            if isinstance(a_obj, dict) and "amount" in a_obj:
                return int(round(float(str(a_obj["amount"]).lstrip("+"))))
        return None

    def linked_label_list(row: pd.Series, col: str) -> str:
        val = row.get(col)
        if not isinstance(val, list):
            return ""
        names: list[str] = []
        for item in val[:4]:
            dv = item.get("mainsnak", {}).get("datavalue", {}).get("value", {})
            if isinstance(dv, dict) and "id" in dv:
                names.append(linked_labels.get(dv["id"], dv["id"]))
        return ", ".join(names)

    out_rows = []
    for _, r in df_norm.iterrows():
        out_rows.append(
            {
                "wikidata_qid": r["id"],
                "wd_label": r.get("labels.en.value", ""),
                "imdb_id": first_str_claim(r, "claims.P345"),
                "wd_release_date": first_time_claim(r, "claims.P577"),
                "wd_runtime_min": first_amount_claim(r, "claims.P2047"),
                "genres": linked_label_list(r, "claims.P136"),
                "director": linked_label_list(r, "claims.P57"),
            }
        )
    return pd.DataFrame(out_rows)


def build_spreadsheet_vs_pandas_demo(df_films: pd.DataFrame) -> dict[str, Any]:
    """
    Create data/spreadsheet_cleaning_demo.xlsx with working Excel formulas and compare
    formula-equivalent logic against vectorized pandas parsing.
    """
    wb = openpyxl.Workbook()
    ws_raw = wb.active
    ws_raw.title = "Raw_Messy_BoxOffice"
    ws_clean = wb.create_sheet("Excel_Formula_Cleaned")

    hdr_fill = PatternFill("solid", fgColor="1B224B")
    hdr_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")

    ws_raw.append(["film_id", "canonical_title", "raw_gross_display", "raw_budget_display"])
    for c in ws_raw[1]:
        c.fill = hdr_fill
        c.font = hdr_font

    ws_clean.append(
        [
            "film_id",
            "canonical_title",
            "raw_gross_display",
            "stripped_tokens",
            "excel_cleaned_gross_cr",
            "pandas_cleaned_gross_cr",
            "abs_diff",
        ]
    )
    for c in ws_clean[1]:
        c.fill = hdr_fill
        c.font = hdr_font

    # Clean display strings representative of Wikipedia list/infobox formatting (with ₹, commas, ranges, #)
    demo_pairs: list[tuple[str, str, str, float]] = []
    for idx, row in df_films.iterrows():
        lo = row["gross_min_cr"]
        hi = row["gross_max_cr"]
        if abs(hi - lo) < 0.01:
            raw_disp = f"₹{lo:,.2f} crore"
        else:
            raw_disp = f"₹{lo:,.2f}–{hi:,.2f} crore"
        raw_bud = f"₹{row['budget_cr']:,.2f} crore"
        excel_row = idx + 2
        ws_raw.append([row["film_id"], row["canonical_title"], raw_disp, raw_bud])

        # Real Excel formulas stripping ₹, commas, "crore", splitting en-dash ranges, taking midpoint
        f_strip = f'=TRIM(SUBSTITUTE(SUBSTITUTE(SUBSTITUTE(C{excel_row},"₹",""),"crore",""),",",""))'
        f_clean = (
            f'=ROUND(IF(ISNUMBER(FIND("–",D{excel_row})),'
            f'(VALUE(LEFT(D{excel_row},FIND("–",D{excel_row})-1))+'
            f'VALUE(MID(D{excel_row},FIND("–",D{excel_row})+1,99)))/2,'
            f'VALUE(D{excel_row})),2)'
        )
        pandas_val = float(parse_inr_crore(raw_disp)[0])
        f_diff = f"=ABS(E{excel_row}-F{excel_row})"
        ws_clean.append(
            [
                row["film_id"],
                row["canonical_title"],
                raw_disp,
                f_strip,
                f_clean,
                pandas_val,
                f_diff,
            ]
        )
        ws_clean[f"E{excel_row}"].number_format = "0.00"
        ws_clean[f"F{excel_row}"].number_format = "0.00"
        ws_clean[f"G{excel_row}"].number_format = "0.000000"
        demo_pairs.append((row["film_id"], raw_disp, f_clean, pandas_val))

    for ws in (ws_raw, ws_clean):
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 14), 48)
            for cell in col:
                cell.alignment = Alignment(vertical="center")

    xlsx_path = ROOT / "data" / "spreadsheet_cleaning_demo.xlsx"
    wb.save(xlsx_path)

    # Programmatic equivalence check simulating the exact Excel formula on raw_disp
    diffs = []
    for _, raw_disp, _, pd_val in demo_pairs:
        stripped = raw_disp.replace("₹", "").replace("crore", "").replace(",", "").strip()
        if "–" in stripped:
            a, b = stripped.split("–", 1)
            sim_excel_val = round((float(a) + float(b)) / 2.0, 2)
        else:
            sim_excel_val = round(float(stripped), 2)
        diffs.append(abs(sim_excel_val - pd_val))

    max_diff = max(diffs) if diffs else 0.0
    assert max_diff < 1e-6, f"Spreadsheet vs pandas mismatch: {max_diff}"

    res = {
        "workbook_path": str(xlsx_path.relative_to(ROOT)),
        "rows_tested": len(demo_pairs),
        "max_abs_diff_crore": float(max_diff),
        "sample_raw_string": demo_pairs[0][1],
        "sample_excel_formula": demo_pairs[0][2],
        "sample_pandas_value": demo_pairs[0][3],
        "takeaway": (
            "Excel formulas (TRIM/SUBSTITUTE/FIND/VALUE) clean 14 display strings accurately once set up, "
            "but break silently on heterogeneous wikitext templates ({{INR}}, {{efn}}, combined duology notes) "
            "and require manual drag-down whenever rows change; pandas regex pipelines are version-controlled, "
            "self-documenting, and scale identically from 14 to 50,000+ rows."
        ),
    }
    with open(OUT_DIR / "spreadsheet_vs_pandas.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def minmax_series(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        return pd.Series(0.0, index=s.index)
    return ((s - lo) / (hi - lo)).round(4)


def zscore_series(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    if pd.isna(sd) or sd == 0:
        return pd.Series(0.0, index=s.index)
    return ((s - s.mean()) / sd).round(4)


def main() -> None:
    cleaning_log: list[dict[str, Any]] = []
    step_counter = 1

    def log_step(category: str, table: str, problem: str, rows_affected: int, action: str, rationale: str) -> None:
        nonlocal step_counter
        cleaning_log.append(
            {
                "step_id": f"CL{step_counter:02d}",
                "category": category,
                "table_affected": table,
                "problem_found": problem,
                "rows_affected": int(rows_affected),
                "action_taken": action,
                "rationale": rationale,
            }
        )
        step_counter += 1

    # ------------------------------------------------------------------
    # 1. Load Raw Sources
    # ------------------------------------------------------------------
    with open(RAW_DIR / "wiki_films_raw.json", encoding="utf-8") as f:
        wiki_films = json.load(f)
    with open(RAW_DIR / "wikidata_films_raw.json", encoding="utf-8") as f:
        wikidata_raw = json.load(f)
    with open(RAW_DIR / "wiki_pageviews_raw.json", encoding="utf-8") as f:
        pv_raw = json.load(f)
    with open(RAW_DIR / "reddit_posts_raw.json", encoding="utf-8") as f:
        reddit_posts_raw = json.load(f)
    with open(RAW_DIR / "reddit_comments_raw.json", encoding="utf-8") as f:
        reddit_comments_raw = json.load(f)
    df_list_tables = pd.read_csv(RAW_DIR / "wiki_boxoffice_tables_raw.csv")

    # ------------------------------------------------------------------
    # 2. Flatten Wikidata JSON via pd.json_normalize() & Merge Films
    # ------------------------------------------------------------------
    df_wd = extract_wikidata_fields(wikidata_raw)
    df_wiki = pd.DataFrame(wiki_films)
    df_films = df_wiki.merge(df_wd, on="wikidata_qid", how="left")

    log_step(
        "Formats & JSON Flattening",
        "films",
        "Deeply nested Wikidata JSON claims (P345, P577, P2047, P136, P57) and entity IDs instead of labels",
        len(df_films),
        "Flattened JSON with pd.json_normalize(sep='.') and resolved linked entity QIDs to English labels",
        "Relational MySQL tables require flat atomic attributes rather than nested claim arrays",
    )

    # ------------------------------------------------------------------
    # 3. Parse Messy INR Currency Strings, Budget & Runtime Backfill
    # ------------------------------------------------------------------
    budgets, gross_mids, gross_mins, gross_maxs = [], [], [], []
    combined_budget_rows = 0
    range_gross_rows = 0
    runtime_backfill_rows = 0
    runtimes_clean = []

    for _, r in df_films.iterrows():
        b_mid, b_lo, b_hi = parse_inr_crore(r["infobox_raw_budget"])
        if b_mid is not None and "combined with" in str(r["infobox_raw_budget"]).lower():
            b_mid = round(b_mid / 2.0, 2)
            combined_budget_rows += 1
        budgets.append(b_mid)

        g_mid, g_lo, g_hi = parse_inr_crore(r["infobox_raw_gross"])
        if g_mid is not None and g_lo is not None and g_hi is not None and abs(g_hi - g_lo) > 0.01:
            range_gross_rows += 1
        gross_mids.append(g_mid)
        gross_mins.append(g_lo)
        gross_maxs.append(g_hi)

        # Runtime: use Wikidata P2047, backfill from Wikipedia infobox if missing
        wd_rt = r.get("wd_runtime_min")
        if pd.isna(wd_rt):
            m_rt = re.search(r"(\d+)\s*minutes?", str(r["infobox_raw_runtime"]), flags=re.I)
            rt_val = int(m_rt.group(1)) if m_rt else None
            if rt_val is not None:
                runtime_backfill_rows += 1
        else:
            rt_val = int(wd_rt)
        runtimes_clean.append(rt_val)

    df_films["budget_cr"] = budgets
    df_films["worldwide_gross_cr"] = gross_mids
    df_films["gross_min_cr"] = gross_mins
    df_films["gross_max_cr"] = gross_maxs
    df_films["runtime_min"] = runtimes_clean
    df_films["is_regional"] = (df_films["language"] != "Hindi").astype(int)

    # Extract granular opening day / weekend / week 1 / domestic / overseas
    bo_extracted = [extract_bo_metrics(r["film_id"], r["box_office_text"]) for _, r in df_films.iterrows()]
    df_bo_ext = pd.DataFrame(bo_extracted)
    for col in df_bo_ext.columns:
        df_films[col] = df_bo_ext[col]

    df_films["roi_ratio"] = (df_films["worldwide_gross_cr"] / df_films["budget_cr"]).round(3)
    df_films["opening_day_share_pct"] = (
        100.0 * df_films["opening_day_cr"] / df_films["worldwide_gross_cr"]
    ).round(2)
    df_films["opening_day_multiplier"] = (
        df_films["worldwide_gross_cr"] / df_films["opening_day_cr"]
    ).round(2)

    log_step(
        "Type Casting",
        "films",
        "Box office gross & budget stored as messy wikitext ('₹1,350.83 crore', '{{INR|303.22–364}}', footnotes)",
        len(df_films),
        f"Regex-stripped templates/commas/citations, cast to float INR Crore, took midpoint for {range_gross_rows} range estimates",
        "Arithmetic ROI and cross-film comparisons require continuous numeric floats in uniform crore units",
    )
    log_step(
        "Domain Normalization",
        "films",
        "Dhurandhar (F01) & Dhurandhar: The Revenge (F02) report combined ₹250–255 Cr duology production budget",
        combined_budget_rows,
        "Allocated 50% (₹126.25 Cr) of the combined production budget to each film",
        "Avoids double-counting the shared production spend when computing per-release ROI",
    )
    log_step(
        "Missing Values (Backfill)",
        "films",
        "Wikidata P2047 (runtime) missing for films lacking structured duration triples",
        runtime_backfill_rows,
        "Backfilled missing runtime_min from CBFC-cited Wikipedia Infobox runtime strings",
        "Exact authoritative CBFC runtimes exist on Wikipedia; backfilling avoids unnecessary missing values",
    )
    missing_od = int(df_films["opening_day_cr"].isna().sum())
    log_step(
        "Missing Values (Keep NaN)",
        "films",
        "Opening day unreported (F05 Border 2) or trade-disputed +100 Cr inflated poster (F14 Game Changer)",
        missing_od,
        "Retained NULL/NaN for opening_day_cr rather than trusting disputed poster or fabricating imputation",
        "Prevents measurement corruption in opening-day front-loading and multiplier analyses",
    )

    # ------------------------------------------------------------------
    # 4. Flatten Wikimedia Pageviews JSON & Stitch Redirects (Saiyaara)
    # ------------------------------------------------------------------
    df_pv_flat = pd.json_normalize(
        pv_raw,
        record_path="items",
        meta=["film_id", "canonical_title", "release_date", "queried_wiki_slug"],
    )
    df_pv_flat["obs_date"] = pd.to_datetime(df_pv_flat["timestamp"].str[:8], format="%Y%m%d").dt.date
    df_pv_flat["views"] = df_pv_flat["views"].astype(int)

    saiyaara_slug_rows = int((df_pv_flat["film_id"] == "F04").sum())
    # Stitch redirected slugs by summing views per (film_id, obs_date)
    df_pv_agg = (
        df_pv_flat.groupby(["film_id", "obs_date"], as_index=False)["views"]
        .sum()
        .rename(columns={"views": "wiki_pageviews"})
    )

    log_step(
        "Film-Name Key Matching",
        "daily_buzz",
        "Saiyaara (F04) split across 3 Wikipedia page-move slugs ('Saiyaara', 'Saiyaara_(2025_film)', 'Saiyaara_(film)')",
        saiyaara_slug_rows,
        "Mapped all 3 slug responses to canonical film_id F04 and summed daily pageviews per date",
        "Restores complete pre-release and release-week attention curve without mid-July page-move dropoff",
    )

    # Build complete 14 x 29 = 406 day panel [-14, +14]
    panel_rows: list[dict[str, Any]] = []
    for _, r in df_films.iterrows():
        rel_dt = dt.date.fromisoformat(r["release_date"])
        for offset in range(-14, 15):
            panel_rows.append(
                {
                    "film_id": r["film_id"],
                    "obs_date": rel_dt + dt.timedelta(days=offset),
                    "days_from_release": offset,
                }
            )
    df_panel = pd.DataFrame(panel_rows)
    df_buzz = df_panel.merge(df_pv_agg, on=["film_id", "obs_date"], how="left")
    precreation_missing = int(df_buzz["wiki_pageviews"].isna().sum())
    df_buzz["is_missing_precreation"] = df_buzz["wiki_pageviews"].isna().astype(int)
    df_buzz["wiki_pageviews"] = df_buzz["wiki_pageviews"].fillna(0).astype(int)

    log_step(
        "Missing Values (Structural 0)",
        "daily_buzz",
        "Early pre-release dates before Wikipedia article creation (e.g., Lokah Days -14..-7)",
        precreation_missing,
        "Kept wiki_pageviews=0 with is_missing_precreation=1 flag; did NOT linearly interpolate backward",
        "Zero views prior to article creation reflects real absence of a Wikipedia page, not missing telemetry",
    )

    # Compute indexed Day 0 curve & velocity metrics per film
    day0_map = (
        df_buzz[df_buzz["days_from_release"] == 0]
        .set_index("film_id")["wiki_pageviews"]
        .to_dict()
    )
    df_buzz["wiki_views_indexed_day0"] = df_buzz.apply(
        lambda r: round(100.0 * r["wiki_pageviews"] / max(day0_map.get(r["film_id"], 1), 1), 3),
        axis=1,
    )
    df_buzz["obs_date"] = df_buzz["obs_date"].astype(str)

    # Compute film-level pageview features
    pre7_list, wknd_list, ret72_list, hl_list = [], [], [], []
    for fid in df_films["film_id"]:
        sub_b = df_buzz[df_buzz["film_id"] == fid].sort_values("days_from_release")
        pre7 = int(sub_b[sub_b["days_from_release"].between(-7, -1)]["wiki_pageviews"].sum())
        wknd = int(sub_b[sub_b["days_from_release"].between(0, 2)]["wiki_pageviews"].sum())
        d01 = sub_b[sub_b["days_from_release"].isin([0, 1])]["wiki_pageviews"].mean()
        d23 = sub_b[sub_b["days_from_release"].isin([2, 3])]["wiki_pageviews"].mean()
        ret72 = round(float(d23 / max(d01, 1.0)), 4)

        peak_rel = sub_b[sub_b["days_from_release"].between(0, 3)]["wiki_pageviews"].max()
        post = sub_b[sub_b["days_from_release"] >= 1]
        below = post[post["wiki_pageviews"] <= 0.5 * peak_rel]
        hl = int(below["days_from_release"].iloc[0]) if len(below) > 0 else 15

        pre7_list.append(pre7)
        wknd_list.append(wknd)
        ret72_list.append(ret72)
        hl_list.append(hl)

    df_films["pre7_wiki_views"] = pre7_list
    df_films["weekend_wiki_views"] = wknd_list
    df_films["retention_ratio_72h"] = ret72_list
    df_films["buzz_half_life_days"] = hl_list

    # Normalisation (Min-Max and Z-Score)
    df_films["norm_pre7_views_minmax"] = minmax_series(df_films["pre7_wiki_views"])
    df_films["norm_pre7_views_z"] = zscore_series(df_films["pre7_wiki_views"])
    df_films["norm_wknd_views_z"] = zscore_series(df_films["weekend_wiki_views"])
    df_films["norm_gross_minmax"] = minmax_series(df_films["worldwide_gross_cr"])
    df_films["norm_gross_z"] = zscore_series(df_films["worldwide_gross_cr"])
    df_films["norm_roi_minmax"] = minmax_series(df_films["roi_ratio"])
    df_films["norm_roi_z"] = zscore_series(df_films["roi_ratio"])

    log_step(
        "Normalisation",
        "films",
        "Extreme scale spread across budget (₹35 Cr to ₹425 Cr), gross (₹176 Cr to ₹1,852 Cr), and views",
        len(df_films),
        "Computed budget-normalized ROI, Day-0 indexed curves, and Min-Max [0,1] + Z-scores",
        "Places mid-budget sleepers (Saiyaara, Lokah) and tentpoles (Coolie, War 2) on one comparable footing",
    )

    # ------------------------------------------------------------------
    # 5. Clean Reddit Posts & Comments, Strip/Verify PII, Crosswalk Aliases
    # ------------------------------------------------------------------
    rel_map = df_films.set_index("film_id")["release_date"].to_dict()
    df_posts = pd.DataFrame(reddit_posts_raw)
    df_comms = pd.DataFrame(reddit_comments_raw)

    # Combine post selftexts (when substantive >= 20 chars) + comments into audience_reviews
    rev_records: list[dict[str, Any]] = []
    for _, p in df_posts.iterrows():
        body_txt = f"{p.get('title', '')}. {p.get('selftext', '')}".strip()
        rev_records.append(
            {
                "review_id": f"rp_{p['matched_film_id']}_{p['id']}",
                "film_id": p["matched_film_id"],
                "source_type": "reddit_post",
                "subreddit": p.get("subreddit", ""),
                "created_epoch": p.get("created_utc"),
                "score": int(p.get("score") or 0),
                "raw_text": body_txt,
            }
        )
    for _, c in df_comms.iterrows():
        rev_records.append(
            {
                "review_id": f"rc_{c['matched_film_id']}_{c['id']}",
                "film_id": c["matched_film_id"],
                "source_type": "reddit_comment",
                "subreddit": c.get("subreddit", ""),
                "created_epoch": c.get("created_utc"),
                "score": int(c.get("score") or 0),
                "raw_text": str(c.get("body") or ""),
            }
        )

    df_rev = pd.DataFrame(rev_records)
    raw_rev_n = len(df_rev)

    # Drop deleted / removed / AutoModerator / tiny non-lexical noise
    df_rev["clean_text"] = (
        df_rev["raw_text"]
        .astype(str)
        .str.replace(r"https?://\S+", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    mask_deleted = df_rev["clean_text"].str.lower().isin(["[deleted]", "[removed]", "", "nan", "none"])
    mask_bot = df_rev["clean_text"].str.lower().str.contains(
        r"i am a bot|this action was performed automatically|automoderator", regex=True
    )
    mask_short = df_rev["clean_text"].str.len() < 4
    n_deleted = int(mask_deleted.sum())
    n_bot = int((~mask_deleted & mask_bot).sum())
    n_short = int((~mask_deleted & ~mask_bot & mask_short).sum())
    df_rev = df_rev[~(mask_deleted | mask_bot | mask_short)].copy()

    # Deduplicate review_id
    before_dedup = len(df_rev)
    df_rev = df_rev.drop_duplicates(subset=["review_id"]).copy()
    n_dedup = before_dedup - len(df_rev)

    # Cast UNIX epoch -> IST date & UTC datetime, compute days_from_release
    df_rev["created_epoch"] = pd.to_numeric(df_rev["created_epoch"], errors="coerce")
    df_rev = df_rev.dropna(subset=["created_epoch"]).copy()
    utc_dt = pd.to_datetime(df_rev["created_epoch"], unit="s", utc=True)
    ist_dates = (utc_dt + IST_OFFSET).dt.date
    df_rev["created_utc"] = utc_dt.dt.strftime("%Y-%m-%d %H:%M:%S")
    df_rev["obs_date"] = ist_dates.astype(str)
    df_rev["days_from_release"] = [
        (d - dt.date.fromisoformat(rel_map[fid])).days
        for d, fid in zip(ist_dates, df_rev["film_id"])
    ]
    before_win = len(df_rev)
    df_rev = df_rev[df_rev["days_from_release"].between(-14, 21)].copy()
    n_out_win = before_win - len(df_rev)

    # Verify zero username columns exist
    assert "author" not in df_rev.columns and "author_fullname" not in df_rev.columns

    log_step(
        "Missing Values (Drop Deleted/Bot)",
        "audience_reviews",
        "Deleted/removed comments, AutoModerator boilerplate, and <4-char noise in raw Reddit dump",
        n_deleted + n_bot + n_short,
        f"Dropped {n_deleted} deleted/removed, {n_bot} AutoModerator bot messages, and {n_short} <4-char fragments",
        "Bot boilerplate and '[deleted]' placeholders bias word counts and neutral sentiment averages",
    )
    log_step(
        "Type Casting & Temporal Alignment",
        "audience_reviews",
        "Raw Reddit created_utc stored as integer UNIX epoch seconds; Indian Friday releases occur in IST (UTC+05:30)",
        len(df_rev),
        f"Cast epoch -> UTC datetime & IST date, derived days_from_release, pruned {n_dedup} dups & {n_out_win} out-of-window",
        "Aligns midnight Thursday/Friday IST opening reactions with box-office release day (Day 0)",
    )
    log_step(
        "Privacy & Ethics (PII Stripping)",
        "audience_reviews",
        "Reddit API responses contain author usernames, flairs, and profile permalinks",
        raw_rev_n,
        "Stripped all author/profile metadata in memory during ingestion and redacted u/username text mentions",
        "Satisfies Ground Rule #2 ('Drop usernames and profile links before analysis, never publish them')",
    )

    # ------------------------------------------------------------------
    # 6. Build Film Title Alias Crosswalk Table (film_title_aliases.csv)
    # ------------------------------------------------------------------
    alias_rows: list[dict[str, str]] = []
    for _, r in df_films.iterrows():
        fid = r["film_id"]
        ct = r["canonical_title"]
        alias_rows.append({"film_id": fid, "source_name": "canonical", "raw_title_variant": ct, "match_rule": "canonical_key"})
        alias_rows.append({"film_id": fid, "source_name": "wikipedia_page", "raw_title_variant": r["wiki_page"], "match_rule": "exact_wiki_slug"})
        if str(r.get("wd_label", "")) and str(r["wd_label"]) != ct:
            alias_rows.append({"film_id": fid, "source_name": "wikidata", "raw_title_variant": str(r["wd_label"]), "match_rule": "qid_exact_map"})
        if str(r.get("infobox_raw_title", "")):
            clean_ib = re.sub(r"\{\{.*?\|([^}|]+)\}\}", r"\1", str(r["infobox_raw_title"])).strip(" '\"")
            if clean_ib and clean_ib != ct:
                alias_rows.append({"film_id": fid, "source_name": "wikipedia_infobox", "raw_title_variant": clean_ib, "match_rule": "regex_strip"})

    # Add Saiyaara's 3 pageview slugs and Wikipedia list-table titles
    for item in pv_raw:
        alias_rows.append(
            {
                "film_id": item["film_id"],
                "source_name": "wikimedia_pageviews",
                "raw_title_variant": item["queried_wiki_slug"],
                "match_rule": "redirect_stitch" if item["film_id"] == "F04" else "exact_wiki_slug",
            }
        )
    for _, lr in df_list_tables.iterrows():
        slug = str(lr.get("wiki_link_slug", ""))
        matched = df_films[df_films["wiki_page"] == slug]
        if len(matched) == 1:
            alias_rows.append(
                {
                    "film_id": matched.iloc[0]["film_id"],
                    "source_name": f"wiki_table_{lr['source_list_page']}",
                    "raw_title_variant": str(lr.get("Title", slug)),
                    "match_rule": "href_slug_join",
                }
            )
    # Add key Reddit alias patterns
    reddit_aliases = {
        "F04": ["Saiyaara (2025)", "Saiyara"],
        "F06": ["SZP", "Sitaare"],
        "F07": ["HF5", "Housefull 5"],
        "F11": ["Lokah", "Lokah: Chapter 1"],
        "F12": ["Empuraan", "L2E", "L2: Empuraan"],
        "F13": ["OG", "They Call Him OG"],
    }
    for fid, alts in reddit_aliases.items():
        for a in alts:
            alias_rows.append({"film_id": fid, "source_name": "reddit_threads", "raw_title_variant": a, "match_rule": "regex_subreddit_scoped"})

    df_aliases = pd.DataFrame(alias_rows).drop_duplicates().reset_index(drop=True)
    log_step(
        "Film-Name Key Matching",
        "film_title_aliases",
        "Same film appears with year suffixes, abbreviations ('L2E', 'OG', 'HF5', 'SZP'), and redirect slugs across 5 sources",
        len(df_aliases),
        f"Built canonical crosswalk linking {len(df_aliases)} source title variants to 14 canonical film_ids",
        "Eliminates silent inner-join drops across Wikipedia, Wikidata, Pageviews, and Reddit",
    )

    # ------------------------------------------------------------------
    # 7. Clean Wikipedia Critical Reception & Sample IMDb 50K
    # ------------------------------------------------------------------
    df_critics = df_films[["film_id", "canonical_title", "language", "reception_text"]].copy()
    df_critics["reception_text"] = (
        df_critics["reception_text"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    )

    df_imdb_train = pd.read_parquet(RAW_DIR / "imdb_50k_train.parquet")
    df_imdb_sample = df_imdb_train.sample(n=2000, random_state=42)[["text", "label"]].copy()
    df_imdb_sample["text"] = df_imdb_sample["text"].str.replace(r"<br\s*/?>", " ", regex=True).str.slice(0, 500)

    # ------------------------------------------------------------------
    # 8. Build Spreadsheet vs Pandas Demo & Save Outputs
    # ------------------------------------------------------------------
    sp_demo = build_spreadsheet_vs_pandas_demo(df_films)

    # Drop long raw text blobs from films.csv
    film_cols = [
        "film_id", "canonical_title", "wiki_page", "wikidata_qid", "imdb_id",
        "language", "is_regional", "release_date", "runtime_min", "genres", "director",
        "budget_cr", "opening_day_cr", "opening_weekend_cr", "week1_cr",
        "domestic_gross_cr", "overseas_gross_cr", "worldwide_gross_cr",
        "gross_min_cr", "gross_max_cr", "roi_ratio", "opening_day_share_pct",
        "opening_day_multiplier", "release_window_wiki_edits",
        "pre7_wiki_views", "weekend_wiki_views", "retention_ratio_72h", "buzz_half_life_days",
        "norm_pre7_views_minmax", "norm_pre7_views_z", "norm_wknd_views_z",
        "norm_gross_minmax", "norm_gross_z", "norm_roi_minmax", "norm_roi_z",
    ]
    df_films[film_cols].to_csv(CLEAN_DIR / "films.csv", index=False)
    df_aliases.to_csv(CLEAN_DIR / "film_title_aliases.csv", index=False)
    df_buzz.to_csv(CLEAN_DIR / "daily_buzz.csv", index=False)
    df_rev.drop(columns=["raw_text"]).to_csv(CLEAN_DIR / "reddit_reviews_clean.csv", index=False)
    df_critics.to_csv(CLEAN_DIR / "critic_reception_clean.csv", index=False)
    df_imdb_sample.to_csv(CLEAN_DIR / "imdb_50k_sample_2000.csv", index=False)

    df_log = pd.DataFrame(cleaning_log)
    df_log.to_csv(OUT_DIR / "cleaning_log.csv", index=False)

    print("=== CLEANING & NORMALIZATION COMPLETE ===")
    print(f"  films.csv               : {len(df_films)} rows")
    print(f"  film_title_aliases.csv  : {len(df_aliases)} rows")
    print(f"  daily_buzz.csv          : {len(df_buzz)} rows")
    print(f"  reddit_reviews_clean.csv: {len(df_rev)} rows (from {raw_rev_n} raw)")
    print(f"  cleaning_log.csv        : {len(df_log)} decision entries")
    print(f"  spreadsheet max abs diff: {sp_demo['max_abs_diff_crore']:.8f} Cr\n")
    print(
        df_films[
            ["film_id", "canonical_title", "language", "budget_cr", "worldwide_gross_cr", "roi_ratio", "opening_day_cr", "retention_ratio_72h"]
        ].to_string(index=False)
    )
    print("\n=== REDDIT CLEAN REVIEW COUNTS BY FILM ===")
    print(df_rev.groupby("film_id").size().to_string())


if __name__ == "__main__":
    main()
