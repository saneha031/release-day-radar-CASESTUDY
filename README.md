# Case Study A — Release Day Radar: 72-Hour Multi-Source Box-Office Intelligence

**Module 1: Understanding Data — Types, Sources and Preparation**  
**Author:** Saneha Sharma (`100%` solo contribution — see [TEAM_CONTRIBUTION.md](TEAM_CONTRIBUTION.md))

---

## Live Deliverables

- **Project Report (Google Docs):** [Open Live Google Doc](https://docs.google.com/document/d/1xbSTWpbOIFNTZhyJwR5-xZMt6L8nkdkaNPGDz5YbbIw/edit) (`7` pages main report Sections `a–i` + `4` pages Appendices = `11` total pages)
- **Project Report (DOCX & PDF Exports):** [`report/Release_Day_Radar_Report.docx`](report/Release_Day_Radar_Report.docx) · [`report/Release_Day_Radar_Report.pdf`](report/Release_Day_Radar_Report.pdf)
- **Executive Presentation (Google Slides):** [Open Live Google Slides](https://docs.google.com/presentation/d/1_FXSMnsj0COasIxUXelsD-gN4ld3H9oF59lY8chQvKI/edit) (`10` slides with speaker notes)
- **Executive Presentation (PPTX & PDF Exports):** [`slides/Release_Day_Radar_Slides.pptx`](slides/Release_Day_Radar_Slides.pptx) · [`slides/Release_Day_Radar_Slides.pdf`](slides/Release_Day_Radar_Slides.pdf)
- **Interactive End-to-End Notebook:** [`notebooks/Release_Day_Radar_EndToEnd.ipynb`](notebooks/Release_Day_Radar_EndToEnd.ipynb)
- **GitHub Repository:** `<ADD_GITHUB_REPO_URL_AFTER_PUSH>`

---

## Research Question & Headline Findings

> **Decision Problem:** Across `14` real 2025–26 Indian theatrical releases (`9` Hindi, `5` Regional: Malayalam, Tamil, Telugu), does pre-release buzz volume or 72-hour post-release attention retention and audience sentiment better predict budget-normalized ROI—and how should a Mumbai distributor allocate Week-2 screens on Monday morning at 9 AM?

### Verified Empirical Results
- **Pre-Release Hype Fails to Predict ROI:** Pre-release 7-day Wikipedia pageviews correlate negatively/weakly with budget-normalized ROI (Pearson `r = -0.0892`, `p = 0.7618`; Spearman `ρ = -0.2791`, `p = 0.3338`).
- **72-Hour Attention Retention Drives Lifetime Legs:** Post-weekend attention persistence (`retention_ratio_72h = Day+2..+3 / Day0..+1`) predicts opening-to-lifetime multiplier (`r = +0.6569`, `p = 0.0203`, `n = 12`) and positively ranks ROI (`ρ = +0.4901`, `p = 0.0752`, `n = 14`).
- **Aspect Sentiment Cleanly Separates Breakouts from Flops:** Across `14,768` Reddit audience discussions analyzed with PySpark 4.3.0, High-ROI hits (`>= 2.0x`, `7,089` reviews) outperform Underperformers (`< 1.3x`, `3,628` reviews) on every cinematic aspect: Story (`+0.1095` vs `+0.0353`), Acting (`+0.1663` vs `+0.0153`), Music (`+0.1366` vs `-0.0022`), Action/VFX (`+0.1144` vs `+0.0038`), and Pacing (`+0.1115` vs `-0.0006`). Meanwhile, Wikipedia critic scores and Reddit audience scores diverge (`r = -0.0495`, `p = 0.8664`).
- **PySpark MLlib Calibration Beats Baseline VADER:** Evaluated on `25,000` held-out Stanford IMDb test reviews, PySpark MLlib (`RegexTokenizer -> StopWordsRemover -> HashingTF[16,384] -> IDF -> LogisticRegression`) achieved **`84.15%` accuracy** (`F1 = 0.8414`, `ROC-AUC = 0.9089`) vs. VADER's `69.87%` (`F1 = 0.7410`)—a **`+14.28` percentage-point domain lift**.
- **Regional Front-Loading & Data Integrity Screening:** Regional releases capture `26.33%` of lifetime gross on Opening Day vs. `10.65%` for Hindi releases (MySQL Q2; one-sided Mann-Whitney `U = 24.0`, `p = 0.1071`). PySpark burst/cosine duplicate screening flagged `450` near-duplicate and `2,799` burst/short-hype comments across Reddit threads.
- **Monday 9 AM Action Rule (14-Fold LOOCV):** Using strictly `<= 72h` post-release features inside 14-fold Leave-One-Out Cross-Validation, the Release Day Buzz Index (RDBI) achieves **`71.4%` (`10/14`) out-of-sample breakout accuracy**:
  - `ADD SCREENS` (`RDBI >= 58` or `72h Retention >= 1.15` with rising Day+3)
  - `BOOST PROMO` (`RDBI 42.0–57.9`)
  - `CUT SCREENS` (`RDBI < 42.0` without sequel/mass-center override)

---

## 3 Vs Profile & Five Public Sources (All 3 Canonical Data Shapes)

| Source | Shape & Format | Access Method | Volume / Scope |
|---|---|---|---|
| **Wikipedia 2025–26 Box Office Lists & Film Pages** | Structured (`HTML` tables, Wikitext) | MediaWiki Action API (`en.wikipedia.org/w/api.php`) | `50` table rows + `14` film pages |
| **Wikidata Knowledge Graph** | Semi-structured (Nested `JSON`) | `wbgetentities` API (`www.wikidata.org`) | `14` film QIDs + `34` linked English labels |
| **Wikimedia Daily Pageviews REST API** | Semi-structured (Time-series `JSON`) | `wikimedia.org/api/rest_v1/metrics/pageviews` | `393` API items -> `406` IST day rows (`-14..+14`) |
| **Arctic Shift Reddit Archive** | Unstructured (Social `JSON` / text) | `arctic-shift.photon-reddit.com/api` | `14,768` clean posts & comments (out of `2,478` posts + `15,174` raw comments) |
| **Stanford IMDb 50K + Wikipedia Reception** | Unstructured (`Parquet` + Prose) | Hugging Face `stanfordnlp/imdb` + Wikipedia sections | `50,000` labeled reviews (`25K` train / `25K` test) + `14` critic summaries |

- **Volume:** `48.65 MB` raw (`51,010,667` bytes); `64,782` total text documents processed in PySpark 4.3.0; `406` daily panel rows; `72` title aliases.
- **Velocity:** Peak `785,824` Wikipedia views/day (`~32,742.7` views/hr, *Dhurandhar: The Revenge* on `2026-03-20`); peak `78` Reddit comments/hr; median buzz half-life `7.0` days.
- **Variety (Dominant V):** Spanning 3 shapes and 6 formats drove our hybrid stack (`pandas` + regex/currency normalization -> 4-table `MySQL 8.4` schema -> `PySpark 4.3.0` MLlib + VADER hybrid scoring).

### Privacy & Ground Rule #2 Compliance
All Reddit author fields (`author`, `author_fullname`, author flair, and profile/comment permalinks) are stripped in memory immediately inside `scripts/01_collect_data.py` prior to writing any raw or cleaned file, and `u/<username>` mentions are redacted in `clean_text`. Zero user PII exists in `data/`, `MySQL`, or `ReleaseDayRadar_FinalSubmission.zip`.

---

## Repository Structure

```
Radar/
├── README.md
├── TEAM_CONTRIBUTION.md
├── requirements.txt
├── docs/
│   └── phase1_framing.md
├── sql/
│   ├── schema.sql                         # 4-table normalized MySQL 8.4 DDL (PKs, FKs, indexes)
│   └── queries.sql                        # 6 verified analytical queries (JOINs, GROUP BY, CTE+LAG)
├── scripts/
│   ├── 01_collect_data.py                 # Live ingestion across 5 public APIs/Parquet + PII stripping
│   ├── 02_clean_and_normalize.py          # Crosswalk (72 aliases), Saiyaara 3-slug stitch, Excel vs Pandas parity
│   ├── 03_load_mysql_and_query.py         # Idempotent MySQL 8.4 loader & 6-query runner
│   ├── 04_pyspark_text_pipeline.py        # PySpark 4.3.0 (64,782 texts): MLlib vs VADER, 5 aspects, burst/dup flags
│   ├── 05_analysis_and_charts.py          # Correlations, 14-fold LOOCV RDBI, 6 publication PNG charts
│   ├── 06_publish_google_deliverables.py  # Google Slides & Google Docs batch API builder + PDF exporter
│   └── 07_package_submission.py           # Submission bundler (< 50 MB zip verification)
├── notebooks/
│   ├── build_notebook.py
│   └── Release_Day_Radar_EndToEnd.ipynb   # Executed end-to-end Jupyter notebook with inline figures
├── data/
│   ├── spreadsheet_cleaning_demo.xlsx     # Excel formula vs Pandas regex equivalence proof (diff = 0.000000)
│   └── cleaned/                           # Cleaned CSVs (films, film_title_aliases, daily_buzz, audience_reviews_scored)
├── outputs/
│   ├── cleaning_log.csv                   # 12 documented Module 1 cleaning rules
│   ├── sql_query_results.txt              # MySQL 8.4.13 verified output for all 6 queries
│   ├── pyspark_summary.json
│   ├── research_findings.json
│   ├── spreadsheet_vs_pandas.json
│   ├── source_inventory_stats.json
│   └── figures/                           # fig1_pipeline_er.png .. fig6_friday_radar_dashboard.png
├── report/
│   ├── google_links.json
│   ├── Release_Day_Radar_Report.docx
│   └── Release_Day_Radar_Report.pdf
└── slides/
    ├── Release_Day_Radar_Slides.pptx
    └── Release_Day_Radar_Slides.pdf
```

---

## Reproducibility & Setup Instructions

### 1. Prerequisites
- **Python:** `3.12` (tested with `.venv`, `pandas==2.3.3` pinned `<3.0.0` for PySpark Arrow compatibility)
- **Java:** JDK `17` or `21` (required by `pyspark==4.3.0`)
- **Database:** `MySQL 8.4+` (`mysql-server` running locally; scripts read `MYSQL_UNIX_SOCKET` or `MYSQL_HOST`/`MYSQL_PORT`)
- **Optional (to re-publish cloud Docs/Slides):** `gdocs` and `gslides` CLIs authenticated to a Google Workspace/Gmail account

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Raw Data Download Instructions
To keep the submission archive comfortably under the `50 MB` limit, the `data/raw/` directory (which includes the `48.65 MB` raw dumps dominated by Stanford IMDb 50K Parquet) is excluded from `ReleaseDayRadar_FinalSubmission.zip` and regenerated deterministically via `scripts/01_collect_data.py`:
- **Stanford IMDb 50K Parquet (`25,000` train + `25,000` test):**
  - `https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/plain_text/train-00000-of-00001.parquet`
  - `https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/plain_text/test-00000-of-00001.parquet`
- Running `scripts/01_collect_data.py` fetches all 5 live sources cleanly, strips all Reddit PII in memory, and writes `data/raw/`.

### 3. Full End-to-End Pipeline Execution Order
```bash
# Step 1: Collect 5 live sources into data/raw/ (strips Reddit PII in memory)
.venv/bin/python scripts/01_collect_data.py

# Step 2: Clean, normalize, verify Excel-vs-Pandas parity, and write Cleaning Log
.venv/bin/python scripts/02_clean_and_normalize.py

# Step 3: Run PySpark 4.3.0 distributed text pipeline across 64,782 documents
.venv/bin/python scripts/04_pyspark_text_pipeline.py

# Step 4: Load normalized CSVs into MySQL 8.4 and execute all 6 SQL queries
# (Set MYSQL_UNIX_SOCKET / MYSQL_PORT if using an isolated MySQL daemon)
.venv/bin/python scripts/03_load_mysql_and_query.py

# Step 5: Compute correlations, 14-fold LOOCV RDBI, and generate fig1..fig6 PNG charts
.venv/bin/python scripts/05_analysis_and_charts.py

# Step 6: Execute end-to-end Jupyter notebook & render outputs inline
.venv/bin/python notebooks/build_notebook.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/Release_Day_Radar_EndToEnd.ipynb

# Step 7 (Optional cloud publish using existing IDs in report/google_links.json)
RADAR_REUSE_IDS=1 RADAR_SKIP_SLIDES=1 .venv/bin/python scripts/06_publish_google_deliverables.py

# Step 8: Build verified < 50 MB submission bundle
.venv/bin/python scripts/07_package_submission.py
```

---

## GitHub Repository Push Instructions

```bash
git init
git add .
git commit -m "Initial commit: Release Day Radar"
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```
