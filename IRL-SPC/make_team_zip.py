"""
make_team_zip.py - build ONE zip file with everything the team needs.

What goes in (all paths resolved through config.py):
  1. All project code files (config, metrics, step scripts, packaging scripts).
  2. The data file (Data1-XML.xlsx).
  3. The complete results/ tree (figures, tables, CSV/JSON/XLSX outputs),
     excluding __pycache__ and .pyc files.
  4. The implementation report (IRL-SPC_Implementation_Report.docx) if it is
     in the project folder.

Output:
  IRL-SPC_team_package_<YYYYMMDD>.zip  (written next to the scripts)

Run:  python make_team_zip.py
"""
import zipfile
from datetime import datetime
from pathlib import Path

import config

# ---------------------------------------------------------------------------
# Settings (edit here if needed)
# ---------------------------------------------------------------------------
CODE_FILES = [
    "config.py",
    "metrics.py",
    "step1_data_check.py",
    "step2_standalone.py",
    "step3_irl_spc.py",
    "step4_outputs.py",
    "step4b_shap_fix.py",
    "make_team_zip.py",
    "make_github_zip.py",
]
REPORT_CANDIDATES = [
    "IRL-SPC_Implementation_Report.docx",
    "IRL-SPC_Implementation_Report.pdf",
]
EXCLUDE_DIR_NAMES = {"__pycache__"}
EXCLUDE_SUFFIXES = {".pyc"}
INCLUDE_DATA = True          # set False only if you must send the zip without data


def iter_results_files(results_dir: Path):
    """Yield every file under results/ excluding caches."""
    if not results_dir.exists():
        return
    for path in sorted(results_dir.rglob("*")):
        if path.is_file():
            if any(part in EXCLUDE_DIR_NAMES for part in path.parts):
                continue
            if path.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            yield path


def human(nbytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024 or unit == "GB":
            return f"{nbytes:,.1f} {unit}" if unit != "B" else f"{nbytes} B"
        nbytes /= 1024


def main():
    stamp = datetime.now().strftime("%Y%m%d")
    out_path = config.PROJECT_DIR / f"IRL-SPC_team_package_{stamp}.zip"

    entries = []  # (arcname, source_path)

    # 1. code files
    missing_code = []
    for name in CODE_FILES:
        src = config.PROJECT_DIR / name
        if src.exists():
            entries.append((f"IRL-SPC/{name}", src))
        else:
            missing_code.append(name)

    # 2. data file
    data_path = Path(config.DATA_FILE)
    if INCLUDE_DATA:
        if data_path.exists():
            entries.append((f"IRL-SPC/{data_path.name}", data_path))
        else:
            print(f"WARNING: data file not found at {data_path} - zip will lack the data")

    # 3. results tree
    n_results = 0
    for path in iter_results_files(config.RESULTS_DIR):
        rel = path.relative_to(config.RESULTS_DIR)
        entries.append((f"IRL-SPC/results/{rel.as_posix()}", path))
        n_results += 1

    # 4. report (docx preferred, pdf optional)
    reports_included = []
    for cand in REPORT_CANDIDATES:
        src = config.PROJECT_DIR / cand
        if src.exists():
            entries.append((f"IRL-SPC/{cand}", src))
            reports_included.append(cand)
    if not reports_included:
        print("WARNING: no implementation report found in the project folder - "
              f"expected one of {REPORT_CANDIDATES}")

    # write the zip (deterministic-ish: sorted by arcname)
    entries.sort(key=lambda e: e[0])
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arcname, src in entries:
            zf.write(src, arcname)

    # ---- paste-back summary ------------------------------------------------
    total_raw = sum(p.stat().st_size for _, p in entries)
    print("=" * 62)
    print("TEAM PACKAGE BUILT")
    print("=" * 62)
    print(f"zip file      : {out_path.name}")
    print(f"zip size      : {human(out_path.stat().st_size)}")
    print(f"files inside  : {len(entries)}")
    print(f"  - code      : {len(CODE_FILES) - len(missing_code)} / {len(CODE_FILES)}")
    print(f"  - data      : {'yes' if data_path.exists() and INCLUDE_DATA else 'NO'}")
    print(f"  - results   : {n_results} files")
    print(f"  - report    : {', '.join(reports_included) if reports_included else 'MISSING'}")
    if missing_code:
        print(f"  !! missing code files: {missing_code}")
    print(f"uncompressed  : {human(total_raw)}")
    print("=" * 62)


if __name__ == "__main__":
    main()
