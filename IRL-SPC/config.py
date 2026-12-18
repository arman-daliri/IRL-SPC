"""
config.py - ONE shared settings file for every step of the IRL-SPC project.

You change settings HERE, never inside the step scripts.
Every step script imports this file.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# 1. File locations
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "Data1-XML.xlsx"   # <-- edit this line if your Excel file lives elsewhere
RESULTS_DIR = PROJECT_DIR / "results"

# ---------------------------------------------------------------------------
# 2. THE ONE-LINE MATERIAL SWITCH
#    MATERIAL_KEEP = "auto"  -> Step 1 chooses the material by DATA QUALITY only
#    MATERIAL_KEEP = 1 or 2  -> forces that material (data-quality comparison
#                               is still printed, for transparency)
# ---------------------------------------------------------------------------
MATERIAL_KEEP = "auto"
MATERIAL_FALLBACK = 1        # used only if the automatic criteria end in a complete tie

# ---------------------------------------------------------------------------
# 3. Columns (exact header names in Data1-XML.xlsx)
# ---------------------------------------------------------------------------
MATERIAL_COLUMN = "PVK material"
FEATURES = ["PVK thickness", "ETL thickness", "HTL thickness",
            "PVK/ETL Defect", "PVK/HTL Defect"]
TARGETS = ["Jsc", "Voc", "FF", "PCE"]
CANONICAL_COLUMNS = FEATURES + TARGETS + [MATERIAL_COLUMN]

# ---------------------------------------------------------------------------
# 4. Metric constants (paper Eqs. 1-5)
# ---------------------------------------------------------------------------
EPS = 1e-8        # small constant in the MAPE denominator; Step 1 verifies that
                  # EVERY target minimum is > 0 before this value is allowed.

# ---------------------------------------------------------------------------
# 5. Reproducibility and evaluation protocol (used from Step 2 onward)
# ---------------------------------------------------------------------------
SEED = 2026       # one fixed seed for all shuffling in the whole project
N_FOLDS = 5       # 5-fold cross-validation
T_MAX = 100       # IRL-SPC iterations (rounds). Step 2 may lower this to 50
                  # automatically if the projected runtime is too long.

# ---------------------------------------------------------------------------
# 6. Outlier rule used ONLY for the Step-1 report (no rows are ever deleted)
# ---------------------------------------------------------------------------
IQR_K = 1.5


# ---------------------------------------------------------------------------
# Helper functions shared by all step scripts (you do not need to touch these)
# ---------------------------------------------------------------------------
def normalize_columns(df):
    """Rename a DataFrame's columns to the canonical spelling, tolerating
    accidental differences in upper/lower case or stray spaces around the
    header names. Columns that do not match anything are left unchanged."""
    lookup = {str(c).strip().lower(): str(c) for c in CANONICAL_COLUMNS}
    rename_map = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in lookup and str(col) != lookup[key]:
            rename_map[col] = lookup[key]
    return df.rename(columns=rename_map)


def find_data_file():
    """Locate the Excel data file: DATA_FILE first, then any *.xlsx whose name
    contains 'data' next to the scripts or in the current working folder."""
    p = Path(DATA_FILE)
    if p.exists():
        return p
    for folder in (PROJECT_DIR, Path.cwd()):
        for cand in sorted(folder.glob("*.xlsx")):
            if "data" in cand.name.lower():
                return cand
    raise FileNotFoundError(
        "Could not find the Excel data file. Put 'Data1-XML.xlsx' in the same "
        "folder as the scripts, or set DATA_FILE in config.py to its full path.")


def ensure_dirs():
    """Create the result folders needed so far."""
    (RESULTS_DIR / "data_check").mkdir(parents=True, exist_ok=True)


def write_results_readme():
    """Regenerate results/README.md with an index of every file currently
    saved under results/. Every step script calls this at the end."""
    lines = ["# IRL-SPC results - file index (auto-generated, newest run)", ""]
    if RESULTS_DIR.exists():
        for f in sorted(RESULTS_DIR.rglob("*")):
            if f.is_file() and f.name != "README.md":
                rel = f.relative_to(RESULTS_DIR)
                lines.append(f"- `{rel}` ({f.stat().st_size:,} bytes)")
    out = RESULTS_DIR / "README.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
