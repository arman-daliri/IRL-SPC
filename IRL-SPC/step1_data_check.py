"""
STEP 1 - Setup, data check, material choice
===========================================

What it does
  1. Reads ALL sheets of the Excel file and merges them into one table.
  2. Reports, for each PVK material (1 and 2): number of rows, duplicate rows,
     missing values, min/max/mean/std of each target (flagging zeros and
     negatives), number of unique values per feature, and IQR outliers.
  3. Chooses ONE material by DATA QUALITY ONLY (never by model scores):
        (1) no zero/negative targets,
        (2) fewer missing values + duplicate rows,
        (3) more rows,
        (4) wider feature coverage (more unique feature values);
     if tied on all of these -> more rows; complete tie -> material 1.
     You can force a material any time by editing MATERIAL_KEEP in config.py.
  4. Hard gate: eps = 1e-8 is allowed ONLY if EVERY target minimum is > 0 on
     the kept material. If not, the script STOPS and writes a report file.
  5. Builds group ids: identical feature configurations get the SAME group id,
     so the later cross-validation folds keep duplicates together
     (group-aware splitting with shuffled groups).
  6. Computes and saves the normalization constants C_MAE, C_RMSE, C_MAPE
     per target (raw MAE, RMSE, MAPE of a predict-the-mean model on the
     filtered dataset; fixed for all algorithms and all iterations).
  7. Runs the metric sanity test:
        perfect predictor -> HRL = 1
        mean predictor    -> exp-type metrics = exp(-1) = 0.3679 (~0.37)

How to run
  1) Install once:   pip install pandas numpy openpyxl
  2) Put Data1-XML.xlsx in the same folder as the scripts
     (or set DATA_FILE in config.py to its full path).
  3) Run:            python step1_data_check.py

Files created (all under results/data_check/ unless noted)
  step1_report.txt            full copy of this console output
  comparison_by_material.csv  side-by-side data-quality table
  material_stats.csv          per-material, per-column statistics
  material_choice.json        chosen material + the exact reasons
  STOP_eps_gate.txt           (only written if the gate FAILS - paste it back!)
  modeling_dataset.csv        filtered dataset, material column dropped, + group_id
  C_constants.csv / .json     per-target C_MAE, C_RMSE, C_MAPE
  sanity_test.json            sanity-test results
  results/README.md           auto-generated index of every result file

Paste back to me: the whole console output (or at least the
"PASTE-BACK SUMMARY" block between the ====== lines at the end).
"""

import json
import sys

import numpy as np
import pandas as pd

from config import (EPS, FEATURES, IQR_K, MATERIAL_COLUMN, MATERIAL_FALLBACK,
                    MATERIAL_KEEP, RESULTS_DIR, SEED, TARGETS, ensure_dirs,
                    find_data_file, normalize_columns, write_results_readme)
from metrics import evaluate, mae, mape_pct, rmse


class Tee:
    """Print to the console AND save a copy of everything to a report file."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, data):
        self.file.write(data)
        self.stdout.write(data)

    def flush(self):
        self.file.flush()
        self.stdout.flush()


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------
def load_all_sheets(data_path):
    """Read every sheet, normalize the header names, merge into one DataFrame."""
    sheets = pd.read_excel(data_path, sheet_name=None)
    frames = []
    used_sheets = []
    for name, df in sheets.items():
        if df.empty and df.shape[1] == 0:
            continue
        df = normalize_columns(df.copy())
        frames.append(df)
        used_sheets.append(name)
    if not frames:
        raise SystemExit("ERROR: the Excel file contains no data.")
    merged = pd.concat(frames, ignore_index=True)
    return merged, used_sheets


def material_stats(df, material):
    """All Step-1 statistics for ONE material."""
    d = df[df[MATERIAL_COLUMN] == material]
    s = {"material": int(material), "n_rows": int(len(d))}

    # duplicate rows: identical feature AND target values
    s["n_duplicate_rows"] = int(d.duplicated(subset=FEATURES + TARGETS).sum())
    # duplicate feature rows: identical feature configuration (any targets)
    s["n_duplicate_feature_rows"] = int(d.duplicated(subset=FEATURES).sum())

    # missing values
    s["n_missing_per_column"] = {c: int(d[c].isna().sum())
                                 for c in FEATURES + TARGETS}
    s["n_missing_total"] = int(sum(s["n_missing_per_column"].values()))

    # target statistics
    s["targets"] = {}
    for t in TARGETS:
        y = d[t].dropna()
        if len(y) == 0:
            s["targets"][t] = {"min": None, "max": None, "mean": None,
                               "std": None, "n_zeros": 0, "n_negatives": 0,
                               "n_missing": int(d[t].isna().sum())}
            continue
        s["targets"][t] = {
            "min": float(y.min()), "max": float(y.max()),
            "mean": float(y.mean()), "std": float(y.std()),  # ddof=1 (report only)
            "n_zeros": int((y == 0).sum()),
            "n_negatives": int((y < 0).sum()),
            "n_missing": int(d[t].isna().sum()),
        }

    # unique values per feature
    s["n_unique"] = {f: int(d[f].nunique()) for f in FEATURES}

    # IQR outliers (report only, nothing is deleted)
    s["n_outliers"] = {}
    s["outlier_bounds"] = {}
    for c in FEATURES + TARGETS:
        v = d[c].dropna()
        if len(v) == 0:
            s["n_outliers"][c] = 0
            s["outlier_bounds"][c] = None
            continue
        q1, q3 = v.quantile(0.25), v.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - IQR_K * iqr, q3 + IQR_K * iqr
        s["n_outliers"][c] = int(((v < lo) | (v > hi)).sum())
        s["outlier_bounds"][c] = [float(lo), float(hi)]
    return s


def comparison_table(all_stats):
    """One row per material: the fields used for the data-quality choice."""
    rows = []
    for m, s in all_stats.items():
        zero_neg = sum(t["n_zeros"] + t["n_negatives"]
                       for t in s["targets"].values())
        rows.append({
            "material": m,
            "rows": s["n_rows"],
            "duplicate_rows": s["n_duplicate_rows"],
            "duplicate_feature_rows": s["n_duplicate_feature_rows"],
            "missing_values": s["n_missing_total"],
            "target_zeros_or_negatives": zero_neg,
            "targets_all_positive": zero_neg == 0,
            "unique_feature_values_total": sum(s["n_unique"].values()),
            "outliers_total": sum(s["n_outliers"].values()),
        })
    return pd.DataFrame(rows).sort_values("material").reset_index(drop=True)


def choose_material(comp, keep_setting):
    """The documented data-quality choice. Returns (material, reasons list).
    Order: (1) no zero/negative targets, (2) fewer missing+duplicates,
    (3) more rows, (4) wider feature coverage; tie -> more rows (already in 3);
    complete tie -> MATERIAL_FALLBACK."""
    reasons = []

    if str(keep_setting) != "auto":
        m = int(keep_setting)
        if m not in comp["material"].values:
            raise SystemExit(
                f"ERROR: MATERIAL_KEEP={keep_setting} but material {m} is not "
                f"in the data. Found materials: {comp['material'].tolist()}.")
        reasons.append(
            f"Manual override: MATERIAL_KEEP={keep_setting} is set in config.py; "
            "the data-quality comparison is still shown for transparency.")
        return m, reasons

    def val(m, col):
        return comp.loc[comp["material"] == m, col].iloc[0]

    materials = list(comp["material"])

    # Criterion 1: no zero/negative targets
    ok = [m for m in materials if val(m, "targets_all_positive")]
    if ok:
        reasons.append(f"Criterion 1 (no zero/negative targets): PASS for "
                       f"material(s) {ok}; eliminated {[m for m in materials if m not in ok]}.")
        cand = ok
    else:
        reasons.append("Criterion 1 (no zero/negative targets): NO material "
                       "passes; continuing with all materials.")
        cand = materials
    if len(cand) == 1:
        return cand[0], reasons

    # Criterion 2: fewer missing values + duplicate rows
    pen = {m: int(val(m, "missing_values")) + int(val(m, "duplicate_rows"))
           for m in cand}
    best = min(pen.values())
    reasons.append(f"Criterion 2 (fewer missing values + duplicate rows): "
                   f"penalties {pen}; best = {best}.")
    cand = [m for m in cand if pen[m] == best]
    if len(cand) == 1:
        reasons.append(f"Criterion 2 decides: material {cand[0]}.")
        return cand[0], reasons

    # Criterion 3: more rows
    rows = {m: int(val(m, "rows")) for m in cand}
    best = max(rows.values())
    reasons.append(f"Criterion 3 (more rows): {rows}; best = {best}.")
    cand = [m for m in cand if rows[m] == best]
    if len(cand) == 1:
        reasons.append(f"Criterion 3 decides: material {cand[0]}.")
        return cand[0], reasons

    # Criterion 4: wider feature coverage (more unique feature values in total)
    cov = {m: int(val(m, "unique_feature_values_total")) for m in cand}
    best = max(cov.values())
    reasons.append(f"Criterion 4 (wider feature coverage, total unique feature "
                   f"values): {cov}; best = {best}.")
    cand = [m for m in cand if cov[m] == best]
    if len(cand) == 1:
        reasons.append(f"Criterion 4 decides: material {cand[0]}.")
        return cand[0], reasons

    # Complete tie -> fallback
    fallback = min(cand) if MATERIAL_FALLBACK not in cand else MATERIAL_FALLBACK
    reasons.append(f"Complete tie between {cand}; falling back to material "
                   f"{fallback} (MATERIAL_FALLBACK in config.py).")
    return fallback, reasons


def save_stats_csv(all_stats, path):
    """Long-format per-material, per-column statistics."""
    rows = []
    for m, s in all_stats.items():
        for c in FEATURES + TARGETS:
            kind = "target" if c in TARGETS else "feature"
            row = {"material": m, "column": c, "kind": kind,
                   "n_missing": s["n_missing_per_column"][c],
                   "n_unique": s["n_unique"].get(c, None),
                   "n_outliers": s["n_outliers"][c]}
            if kind == "target":
                t = s["targets"][c]
                row.update({"min": t["min"], "max": t["max"], "mean": t["mean"],
                            "std": t["std"], "n_zeros": t["n_zeros"],
                            "n_negatives": t["n_negatives"]})
            else:
                row.update({"min": None, "max": None, "mean": None, "std": None,
                            "n_zeros": None, "n_negatives": None})
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ensure_dirs()
    report_path = RESULTS_DIR / "data_check" / "step1_report.txt"
    sys.stdout = Tee(report_path)
    try:
        run()
    finally:
        sys.stdout.file.close()
        sys.stdout = sys.stdout.stdout


def run():
    np.random.seed(SEED)
    dc = RESULTS_DIR / "data_check"

    print("=" * 70)
    print("STEP 1 - SETUP, DATA CHECK, MATERIAL CHOICE")
    print("=" * 70)
    print(f"Random seed: {SEED}   eps: {EPS}   MATERIAL_KEEP: {MATERIAL_KEEP!r}")
    print(f"Features ({len(FEATURES)}): {FEATURES}")
    print(f"Targets  ({len(TARGETS)}): {TARGETS}")

    # ---- [1/7] read -------------------------------------------------------
    print("\n[1/7] Reading ALL sheets of the Excel file ...")
    data_path = find_data_file()
    raw, used_sheets = load_all_sheets(data_path)
    print(f"    File: {data_path}")
    print(f"    Sheets used: {used_sheets}")
    print(f"    Raw shape (rows x cols): {raw.shape[0]} x {raw.shape[1]}")

    needed = FEATURES + TARGETS + [MATERIAL_COLUMN]
    missing_cols = [c for c in needed if c not in raw.columns]
    if missing_cols:
        raise SystemExit(
            f"ERROR: these expected columns are missing: {missing_cols}\n"
            f"Columns found: {list(raw.columns)}\n"
            "Check the names in config.py or fix the header row in Excel.")
    raw = raw[needed].copy()
    for c in needed:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    print("    All 10 columns found; all values coerced to numeric "
          "(unparseable cells became missing values).")

    materials = sorted(int(m) for m in raw[MATERIAL_COLUMN].dropna().unique())
    print(f"    Materials found: {materials} "
          f"(counts: {raw[MATERIAL_COLUMN].value_counts().to_dict()})")

    # ---- [2/7] per-material data check ------------------------------------
    print("\n[2/7] Per-material data check ...")
    all_stats = {m: material_stats(raw, m) for m in materials}
    for m in materials:
        s = all_stats[m]
        print(f"\n  --- Material {m} ---")
        print(f"  rows: {s['n_rows']}   duplicate rows (feature+target): "
              f"{s['n_duplicate_rows']}   duplicate feature configs: "
              f"{s['n_duplicate_feature_rows']}   missing values total: "
              f"{s['n_missing_total']}")
        miss_txt = ", ".join(f"{c}={n}" for c, n
                             in s["n_missing_per_column"].items() if n > 0)
        print("  missing per column: " + (miss_txt if miss_txt else "none"))
        print("  targets:")
        for t in TARGETS:
            tt = s["targets"][t]
            if tt["min"] is None:
                print(f"    {t:<5} NO VALID VALUES (all missing)")
                continue
            flags = []
            if tt["n_zeros"]:
                flags.append(f"{tt['n_zeros']} ZEROS")
            if tt["n_negatives"]:
                flags.append(f"{tt['n_negatives']} NEGATIVES")
            if tt["n_missing"]:
                flags.append(f"{tt['n_missing']} missing")
            flag_txt = ("   <<< " + ", ".join(flags)) if flags else ""
            print(f"    {t:<5} min={tt['min']:.6g}  max={tt['max']:.6g}  "
                  f"mean={tt['mean']:.6g}  std={tt['std']:.6g}{flag_txt}")
        print("  unique values per feature: "
              + ", ".join(f"{f}={n}" for f, n in s["n_unique"].items()))
        out_txt = ", ".join(f"{c}={n}" for c, n in s["n_outliers"].items() if n > 0)
        print(f"  IQR outliers (1.5*IQR, report only): total "
              f"{sum(s['n_outliers'].values())}"
              + (f" -> {out_txt}" if out_txt else ""))
    save_stats_csv(all_stats, dc / "material_stats.csv")
    print(f"\n  Saved per-column statistics -> {dc / 'material_stats.csv'}")

    # ---- [3/7] comparison + choice -----------------------------------------
    print("\n[3/7] Comparison table and material choice (DATA QUALITY ONLY) ...")
    comp = comparison_table(all_stats)
    print(comp.to_string(index=False))
    comp.to_csv(dc / "comparison_by_material.csv", index=False)

    chosen, reasons = choose_material(comp, MATERIAL_KEEP)
    print(f"\n  >>> CHOSEN MATERIAL: {chosen}")
    for i, r in enumerate(reasons, 1):
        print(f"      ({i}) {r}")
    with open(dc / "material_choice.json", "w", encoding="utf-8") as f:
        json.dump({"chosen_material": chosen,
                   "MATERIAL_KEEP_setting": str(MATERIAL_KEEP),
                   "reasons": reasons,
                   "comparison": comp.to_dict(orient="records")},
                  f, indent=2)

    # ---- [4/7] filter + drop missing + eps gate ----------------------------
    print(f"\n[4/7] Filtering to material {chosen}, dropping rows with missing "
          "values, and running the eps gate ...")
    data = raw[raw[MATERIAL_COLUMN] == chosen].drop(columns=[MATERIAL_COLUMN])
    n_before = len(data)
    data = data.dropna(subset=FEATURES + TARGETS).reset_index(drop=True)
    n_dropped_missing = n_before - len(data)
    if n_dropped_missing:
        print(f"    Dropped {n_dropped_missing} rows that had missing values "
              "(a row with a missing feature or target cannot be modeled).")
    data = data.reset_index(drop=True)
    print(f"    Modeling dataset: {data.shape[0]} rows x {data.shape[1]} columns "
          f"({len(FEATURES)} features + {len(TARGETS)} targets)")

    mins = {t: float(data[t].min()) for t in TARGETS}
    zero_neg = {t: {"min": mins[t],
                    "n_zeros": int((data[t] == 0).sum()),
                    "n_negatives": int((data[t] < 0).sum())}
                for t in TARGETS}
    bad = {t: v for t, v in zero_neg.items() if v["min"] <= 0}
    if bad:
        stop_path = dc / "STOP_eps_gate.txt"
        with open(stop_path, "w", encoding="utf-8") as f:
            f.write("EPS GATE FAILED - every target minimum must be > 0\n\n")
            f.write(f"Chosen material: {chosen}\n")
            for t, v in zero_neg.items():
                f.write(f"{t}: min={v['min']:.10g}, zeros={v['n_zeros']}, "
                        f"negatives={v['n_negatives']}\n")
        print("\n    *** STOP: EPS GATE FAILED ***")
        for t, v in bad.items():
            print(f"    Target {t}: min={v['min']:.10g} "
                  f"({v['n_zeros']} zeros, {v['n_negatives']} negatives)")
        print(f"    eps = {EPS} is NOT allowed; the pipeline stops here on purpose.")
        print(f"    Details written to: {stop_path}")
        print("    Paste this output (or the file) back to the assistant.")
        write_results_readme()
        sys.exit(1)
    print(f"    eps gate PASSED: every target minimum is > 0 "
          f"({', '.join(f'{t} min={v:.6g}' for t, v in mins.items())}).")
    print(f"    -> eps = {EPS} is enabled for MAPE (Eq. 4).")

    # ---- [5/7] group ids ----------------------------------------------------
    print("\n[5/7] Group ids for duplicate feature configurations ...")
    data["group_id"] = data.groupby(FEATURES, sort=True).ngroup() + 1
    sizes = data["group_id"].value_counts()
    n_groups = int(len(sizes))
    n_multi = int((sizes > 1).sum())
    print(f"    Distinct feature configurations (groups): {n_groups}")
    print(f"    Groups containing duplicates: {n_multi} "
          f"(rows in duplicated groups: {int(sizes[sizes > 1].sum())}, "
          f"largest group: {int(sizes.max())} rows)")
    print("    Later CV folds will keep each group inside ONE fold "
          "(group-aware, shuffled).")
    data.to_csv(dc / "modeling_dataset.csv", index=False)
    print(f"    Saved -> {dc / 'modeling_dataset.csv'}")

    # ---- [6/7] C constants ---------------------------------------------------
    print("\n[6/7] Normalization constants C_MAE, C_RMSE, C_MAPE (predict-the-mean "
          "model on the filtered dataset, fixed for ALL algorithms/iterations) ...")
    C = {}
    for t in TARGETS:
        y = data[t].to_numpy(dtype=float)
        ybar = float(np.mean(y))
        yhat = np.full_like(y, ybar)
        C[t] = {"C_MAE": mae(y, yhat),
                "C_RMSE": rmse(y, yhat),
                "C_MAPE": mape_pct(y, yhat, eps=EPS)}
    cdf = pd.DataFrame(C).T  # rows = targets
    cdf.index.name = "target"
    print(cdf.to_string(float_format=lambda v: f"{v:.6g}"))
    cdf.to_csv(dc / "C_constants.csv")
    with open(dc / "C_constants.json", "w", encoding="utf-8") as f:
        json.dump(C, f, indent=2)
    for t in TARGETS:
        for k in ("C_MAE", "C_RMSE", "C_MAPE"):
            if not C[t][k] > 0:
                raise SystemExit(
                    f"ERROR: {k} for target {t} is {C[t][k]} (not > 0). The target "
                    "is probably constant; normalization is impossible. Report back.")

    # ---- [7/7] sanity test ----------------------------------------------------
    print("\n[7/7] Sanity test of the metric machinery ...")
    sanity, all_ok = {}, True
    exp_minus_1 = float(np.exp(-1.0))
    for t in TARGETS:
        y = data[t].to_numpy(dtype=float)
        ybar = float(np.mean(y))
        perfect = evaluate(y, y, C[t], eps=EPS)
        meanp = evaluate(y, np.full_like(y, ybar), C[t], eps=EPS)
        checks = {
            "perfect_HRL_is_1": abs(perfect["HRL"] - 1.0) < 1e-9,
            "mean_MAE_n_is_exp(-1)": abs(meanp["MAE_n"] - exp_minus_1) < 1e-6,
            "mean_RMSE_n_is_exp(-1)": abs(meanp["RMSE_n"] - exp_minus_1) < 1e-6,
            "mean_MAPE_n_is_exp(-1)": abs(meanp["MAPE_n"] - exp_minus_1) < 1e-6,
            "mean_R2_n_is_0.5": abs(meanp["R2_n"] - 0.5) < 1e-9,
        }
        ok = all(checks.values())
        all_ok = all_ok and ok
        sanity[t] = {"perfect_predictor": perfect, "mean_predictor": meanp,
                     "checks": checks, "passed": ok}
        print(f"  {t}: perfect HRL = {perfect['HRL']:.6f} (want 1.0) | "
              f"mean predictor: MAE_n={meanp['MAE_n']:.4f}, "
              f"RMSE_n={meanp['RMSE_n']:.4f}, MAPE_n={meanp['MAPE_n']:.4f} "
              f"(want ~0.3679), R2_n={meanp['R2_n']:.4f} (want 0.5) -> "
              f"{'PASS' if ok else 'FAIL'}")
    with open(dc / "sanity_test.json", "w", encoding="utf-8") as f:
        json.dump(sanity, f, indent=2)
    if not all_ok:
        print("\n    *** SANITY TEST FAILED - the metric code is wrong. "
              "Paste this output back to the assistant. ***")
        write_results_readme()
        sys.exit(1)
    print("  Sanity test PASSED for all targets.")

    # ---- paste-back summary -----------------------------------------------------
    files_written = sorted(p.name for p in dc.glob("*") if p.is_file())
    print("\n" + "=" * 70)
    print("PASTE-BACK SUMMARY (copy everything between the two ====== lines)")
    print("=" * 70)
    print(f"- File/sheets read: {data_path.name} / {used_sheets}; "
          f"{raw.shape[0]} raw rows")
    for m in materials:
        print(f"- Material {m}: {all_stats[m]['n_rows']} rows, "
              f"{all_stats[m]['n_duplicate_rows']} duplicate rows, "
              f"{all_stats[m]['n_missing_total']} missing values")
    print(f"- CHOSEN MATERIAL: {chosen} (MATERIAL_KEEP={MATERIAL_KEEP!r})")
    for r in reasons:
        print(f"    * {r}")
    print(f"- Modeling dataset: {data.shape[0]} rows "
          f"({n_dropped_missing} dropped for missing values)")
    print(f"- eps gate: PASSED (target minima: "
          f"{', '.join(f'{t}={v:.6g}' for t, v in mins.items())})")
    print(f"- Duplicate feature configs: {n_multi} groups with duplicates, "
          f"{n_groups} groups total, largest group {int(sizes.max())} rows")
    print("- C constants:")
    for t in TARGETS:
        print(f"    {t}: C_MAE={C[t]['C_MAE']:.6g}, C_RMSE={C[t]['C_RMSE']:.6g}, "
              f"C_MAPE={C[t]['C_MAPE']:.6g}")
    print(f"- Sanity test: {'PASSED' if all_ok else 'FAILED'}")
    print(f"- Files written: {', '.join(files_written)}")
    print("=" * 70)
    write_results_readme()
    print(f"\nFile index saved to {RESULTS_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
