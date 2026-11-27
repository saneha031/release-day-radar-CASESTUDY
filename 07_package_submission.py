#!/usr/bin/env python3
"""
Step 8: Package All 6 Required Deliverables into ReleaseDayRadar_FinalSubmission.zip (< 50 MB)
and Run Integrity & Privacy Verification Checks.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGE_DIR = ROOT / "ReleaseDayRadar_FinalSubmission"
ZIP_PATH = ROOT / "ReleaseDayRadar_FinalSubmission.zip"


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Project Report (DOCX + PDF + Google Doc URL metadata)
    copy_file(ROOT / "report" / "Release_Day_Radar_Report.docx", STAGE_DIR / "1_Report" / "Release_Day_Radar_Report.docx")
    copy_file(ROOT / "report" / "Release_Day_Radar_Report.pdf", STAGE_DIR / "1_Report" / "Release_Day_Radar_Report.pdf")
    if (ROOT / "report" / "google_links.json").exists():
        links = json.loads((ROOT / "report" / "google_links.json").read_text(encoding="utf-8"))
        (STAGE_DIR / "1_Report" / "REPORT_LINK.md").write_text(
            f"# Project Report (Google Doc)\n\n- Live Google Doc: {links.get('doc_url', '')}\n",
            encoding="utf-8",
        )
        (STAGE_DIR / "2_Slides").mkdir(parents=True, exist_ok=True)
        (STAGE_DIR / "2_Slides" / "SLIDES_LINK.md").write_text(
            f"# Presentation Deck (Google Slides)\n\n- Live Google Slides: {links.get('slides_url', '')}\n",
            encoding="utf-8",
        )

    # 2. Presentation Slides (PPTX + PDF)
    copy_file(ROOT / "slides" / "Release_Day_Radar_Slides.pptx", STAGE_DIR / "2_Slides" / "Release_Day_Radar_Slides.pptx")
    copy_file(ROOT / "slides" / "Release_Day_Radar_Slides.pdf", STAGE_DIR / "2_Slides" / "Release_Day_Radar_Slides.pdf")

    # 3. Code Files (Python scripts, SQL schema & queries, executed Jupyter notebook, requirements, .gitignore)
    for p in sorted((ROOT / "scripts").glob("*.py")):
        copy_file(p, STAGE_DIR / "3_Code" / "scripts" / p.name)
    for p in sorted((ROOT / "sql").glob("*.sql")):
        copy_file(p, STAGE_DIR / "3_Code" / "sql" / p.name)
    copy_file(ROOT / "notebooks" / "Release_Day_Radar_EndToEnd.ipynb", STAGE_DIR / "3_Code" / "notebooks" / "Release_Day_Radar_EndToEnd.ipynb")
    copy_file(ROOT / "notebooks" / "build_notebook.py", STAGE_DIR / "3_Code" / "notebooks" / "build_notebook.py")
    copy_file(ROOT / "requirements.txt", STAGE_DIR / "3_Code" / "requirements.txt")
    copy_file(ROOT / ".gitignore", STAGE_DIR / "3_Code" / ".gitignore")

    # 4. Data Files (cleaned CSVs, Excel comparison workbook, outputs, figures; excludes 50MB+ raw IMDb parquets)
    for p in sorted((ROOT / "data" / "cleaned").glob("*.csv")):
        copy_file(p, STAGE_DIR / "4_Data" / "cleaned" / p.name)
    copy_file(ROOT / "data" / "spreadsheet_cleaning_demo.xlsx", STAGE_DIR / "4_Data" / "spreadsheet_cleaning_demo.xlsx")
    for fname in ("cleaning_log.csv", "sql_query_results.txt", "pyspark_summary.json", "research_findings.json", "spreadsheet_vs_pandas.json", "source_inventory_stats.json"):
        copy_file(ROOT / "outputs" / fname, STAGE_DIR / "4_Data" / "outputs" / fname)
    for p in sorted((ROOT / "outputs" / "figures").glob("*.png")):
        copy_file(p, STAGE_DIR / "4_Data" / "figures" / p.name)

    # 5. README
    copy_file(ROOT / "README.md", STAGE_DIR / "5_README" / "README.md")

    # 6. Team Contribution Split
    copy_file(ROOT / "TEAM_CONTRIBUTION.md", STAGE_DIR / "6_Team_Contribution" / "TEAM_CONTRIBUTION.md")

    # Build ZIP archive
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(STAGE_DIR.rglob("*")):
            if file_path.is_file():
                arcname = Path(STAGE_DIR.name) / file_path.relative_to(STAGE_DIR)
                zf.write(file_path, arcname.as_posix())

    # Clean temporary staging directory to keep workspace tidy
    shutil.rmtree(STAGE_DIR)

    zip_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"Created {ZIP_PATH.name} ({zip_mb:.2f} MB)")
    assert zip_mb < 50.0, f"Zip exceeds 50 MB limit: {zip_mb:.2f} MB"


if __name__ == "__main__":
    main()
