#!/usr/bin/env python3
"""
Build notebooks/Release_Day_Radar_EndToEnd.ipynb so it can be executed cleanly via
`jupyter nbconvert --to notebook --execute --inplace`.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "Release_Day_Radar_EndToEnd.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in text.strip().splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in code.strip().splitlines()],
    }


def main() -> None:
    cells = [
        md_cell(
            """
# Case Study A — Release Day Radar (End-to-End Reproducible Notebook)
**Module 1: Understanding Data — Types, Sources and Preparation**  
**Author:** Saneha Sharma

This notebook reproduces the full pipeline from cleaned multi-source tables through PySpark (50,000+ text rows), live MySQL 8.4 relational queries, 14-fold LOOCV validation of the Monday 9 AM **Release Day Buzz Index (RDBI)**, and the 6 publication-grade figures.
"""
        ),
        code_cell(
            """
import json, os
from pathlib import Path
import pandas as pd
import numpy as np
from IPython.display import display, Image

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent

print("Workspace Root:", ROOT.name)
"""
        ),
        md_cell("## 1. Multi-Source Inventory, Cleaning Log & Spreadsheet-vs-Pandas Audit"),
        code_cell(
            """
src_stats = json.loads((ROOT / "outputs" / "source_inventory_stats.json").read_text())
sp_vs_pd = json.loads((ROOT / "outputs" / "spreadsheet_vs_pandas.json").read_text())
cleaning_log = pd.read_csv(ROOT / "outputs" / "cleaning_log.csv")
films = pd.read_csv(ROOT / "data" / "cleaned" / "films_master_scored.csv")
aliases = pd.read_csv(ROOT / "data" / "cleaned" / "film_title_aliases.csv")

print("Raw Source Inventory:", json.dumps(src_stats, indent=2))
print("Spreadsheet vs Pandas Max Abs Diff (INR Crore):", sp_vs_pd["max_abs_diff_crore"])
print(f"Canonical films: {len(films)}, Source title aliases linked: {len(aliases)}")
display(cleaning_log)
"""
        ),
        md_cell("## 2. PySpark Big-Data Pipeline Summary (50K IMDb Benchmark + 2025-26 Reddit & Critics)"),
        code_cell(
            """
pyspark_sum = json.loads((ROOT / "outputs" / "pyspark_summary.json").read_text())
top_terms = pd.read_csv(ROOT / "data" / "cleaned" / "pyspark_top_terms.csv")
print("PySpark Summary:", json.dumps(pyspark_sum, indent=2))
display(top_terms[top_terms["scope"] == "imdb_50k_global"].head(15))
"""
        ),
        md_cell("## 3. Live MySQL 8.4 Relational Query Verification"),
        code_cell(
            """
import pymysql

sock_default = "/tmp/radar_mysql84.sock" if Path("/tmp/radar_mysql84.sock").exists() else ""
unix_sock = os.environ.get("MYSQL_UNIX_SOCKET", sock_default)
conn_kwargs = dict(
    user=os.environ.get("MYSQL_USER", "root"),
    password=os.environ.get("MYSQL_PASSWORD", ""),
    database="release_day_radar",
    charset="utf8mb4",
)
if unix_sock and Path(unix_sock).exists():
    conn_kwargs["unix_socket"] = unix_sock
else:
    conn_kwargs["host"] = os.environ.get("MYSQL_HOST", "127.0.0.1")
    conn_kwargs["port"] = int(os.environ.get("MYSQL_PORT", "3306"))

conn = pymysql.connect(**conn_kwargs)
q1 = '''
SELECT f.film_id, f.canonical_title, f.language, f.budget_cr, f.worldwide_gross_cr,
       f.roi_ratio, f.retention_ratio_72h,
       COALESCE(b.views_72h, 0) AS wiki_views_72h,
       COALESCE(r.comments_72h, 0) AS reddit_comments_72h,
       ROUND(COALESCE(r.sent_72h, 0), 4) AS reddit_sentiment_72h
FROM films f
LEFT JOIN (SELECT film_id, SUM(wiki_pageviews) AS views_72h FROM daily_buzz WHERE days_from_release BETWEEN 0 AND 2 GROUP BY film_id) b
  ON f.film_id = b.film_id
LEFT JOIN (SELECT film_id, COUNT(*) AS comments_72h, AVG(hybrid_sentiment) AS sent_72h FROM audience_reviews WHERE days_from_release BETWEEN 0 AND 2 GROUP BY film_id) r
  ON f.film_id = r.film_id
ORDER BY f.roi_ratio DESC;
'''
df_q1 = pd.read_sql(q1, conn)
conn.close()
display(df_q1)
"""
        ),
        md_cell("## 4. Statistical Hypothesis Tests, 14-Fold LOOCV & Executive Radar Visualizations"),
        code_cell(
            """
findings = json.loads((ROOT / "outputs" / "research_findings.json").read_text())
print("Correlations:", json.dumps(findings["correlations"], indent=2))
print("LOOCV Validation:", json.dumps(findings["rdbi_validation"], indent=2))

for fig_name in [
    "fig1_pipeline_er.png",
    "fig2_velocity_decay_curves.png",
    "fig3_normalized_buzz_vs_roi.png",
    "fig4_aspect_sentiment_drivers.png",
    "fig5_regional_and_integrity.png",
    "fig6_friday_radar_dashboard.png",
]:
    print("\\n---", fig_name, "---")
    display(Image(filename=str(ROOT / "outputs" / "figures" / fig_name), width=900))
"""
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.14"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote {NB_PATH}")


if __name__ == "__main__":
    main()
