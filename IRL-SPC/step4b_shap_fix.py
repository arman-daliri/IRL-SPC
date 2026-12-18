#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
STEP 4B - SHAP repair (closes the [6/10] SHAP failure from step 4).

What happened in step 4: section [6/10] crashed with
    ValueError: could not convert string to float: '[1.4983478E1]'
This is a known shap <-> XGBoost 2.x incompatibility: XGBoost 2.x stores the
learned intercept (base_score) as a STRING ARRAY in the model config, and the
TreeExplainer parser of the installed shap version cannot convert it. Nothing
about the data, the split, or the models is wrong (LIME, IG and the adversarial
study all ran on the exact same fitted models).

What this script does (nothing else is rerun; steps 1-4 outputs are untouched
except the rewrite of ig_shap_spearman.csv and the Excel workbook rebuild):
  1. Recovers the EXACT fixed 80/20 split of step 4 from
     results/summary/fixed_split_rows.csv (saved by step 4 for exactly this
     purpose). Fallback if that file is missing: reconstruct the split from the
     same seed/code as step 4 (deterministic) - loudly flagged.
  2. Refits each target's a* on the 80% train part with the SAME build_model as
     step 2 and VERIFIES the test metrics against the values step 4 saved in
     results/<target>/xai/a_star_fixed_split_metrics.json - proving we explain
     the same models step 4 fitted.
  3. Computes SHAP with a version-proof, model-agnostic KernelSHAP protocol,
     uniform for all four targets (TreeExplainer is deliberately avoided - it
     is the crashing component):
       - explained rows: the full 190-row test part
       - background: 100 train rows (seed 2026)
       - nsamples=200 >= 2^5 = 32 coalitions -> KernelSHAP enumerates ALL
         coalitions, so the Shapley values are essentially exact
       - additivity residual check printed per target
  4. Writes the same artifacts step 4 would have written (same filenames):
       results/<target>/xai/shap_mean_abs_<a>.csv, shap_values_<a>.csv,
       shap_rows_<a>.csv, shap_bar_<a>.png, shap_summary_<a>.png,
       shap_beeswarm_<a>.png (+ shap_base_value_<a>.json)
  5. Computes Spearman rank agreement of SHAP vs IG (ig_mean_abs.csv) and
     SHAP vs LIME (lime_mean_abs_weights_<a>.csv) and REWRITES
     results/summary/ig_shap_spearman.csv (which step 4 left with n/a),
     writes results/summary/shap_top3_a_star.csv, rebuilds the Excel workbook
     (same 6 sheets, now with a filled IG_vs_SHAP sheet) and regenerates
     results/README.md.

Run:  python step4b_shap_fix.py      (after step4_outputs.py)
"""

import json
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy.stats import spearmanr
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

try:
    from step2_standalone import build_model, compute_metrics
except ImportError:
    sys.exit("step2_standalone.py must be in the same folder as step4b_shap_fix.py "
             "(build_model and compute_metrics are imported from it).")

try:
    import shap
except ImportError:
    sys.exit("shap is not installed. Run:  pip install shap")

# ---------------------------------------------------------------------------
# Settings: read config.py when present, otherwise fall back to safe defaults
# ---------------------------------------------------------------------------
import config

def _cfg(*names, default=None):
    """Return the first attribute that exists in config.py, else the default."""
    for name in names:
        if hasattr(config, name):
            return getattr(config, name)
    return default

SEED        = int(_cfg("SEED", "RANDOM_SEED", "GLOBAL_SEED", default=2026))
EPS         = float(_cfg("EPS", "EPS_MAPE", "MAPE_EPS", default=1e-8))
FEATURES    = list(_cfg("FEATURES", default=[
              "PVK thickness", "ETL thickness", "HTL thickness",
              "PVK/ETL Defect", "PVK/HTL Defect"]))
TARGETS     = list(_cfg("TARGETS", default=["Jsc", "Voc", "FF", "PCE"]))
RESULTS_DIR = Path(_cfg("RESULTS_DIR", default="results"))
SPLIT_SEED  = int(_cfg("XAI_SPLIT_SEED", "SEED", default=2026))
TRAIN_FRAC  = float(_cfg("XAI_TRAIN_FRAC", default=0.8))
BG_ROWS     = int(_cfg("SHAP4B_BACKGROUND", "SHAP_BACKGROUND_ROWS", default=100))
NSAMPLES    = int(_cfg("SHAP4B_NSAMPLES", "SHAP_NSAMPLES_KERNEL", default=200))
VERIFY_TOL  = 1e-6      # max allowed |metric - saved metric| for the refit check
ADD_TOL     = 1e-6      # max allowed additivity residual (absolute)

METRIC_KEYS = ["MAE", "RMSE", "R2", "MAPE", "HRL"]


def _save(fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)


def predict_batched(model, X, batch=2000):
    """model.predict in row batches (keeps KernelSHAP evaluation chunks sane)."""
    X = np.asarray(X, dtype=float)
    if len(X) <= batch:
        return np.asarray(model.predict(X), dtype=float).ravel()
    out = []
    for i in range(0, len(X), batch):
        out.append(np.asarray(model.predict(X[i:i + batch]), dtype=float).ravel())
    return np.concatenate(out)


def group_split(groups, train_frac, rng):
    """Identical to step 4: shuffled groups assigned to train until the row
    budget is reached; duplicates never straddle the split."""
    uniq = np.unique(groups)
    order = rng.permutation(uniq.shape[0])
    counts = dict(zip(uniq.tolist(), np.bincount(groups)[uniq].tolist()))
    budget = int(round(train_frac * len(groups)))
    train_groups, acc = [], 0
    for gi in order:
        g = uniq[gi]
        if acc >= budget:
            break
        train_groups.append(int(g))
        acc += counts[int(g)]
    mask = np.isin(groups, np.asarray(train_groups))
    return np.where(mask)[0], np.where(~mask)[0]


def recover_split(df):
    """Step-4 split recovery: CSV first, deterministic reconstruction fallback."""
    row_ids = df["row_id"].to_numpy()
    groups = pd.factorize(df[FEATURES].round(10).apply(tuple, axis=1))[0]
    info_path = RESULTS_DIR / "summary" / "fixed_split_info.json"
    csv_path = RESULTS_DIR / "summary" / "fixed_split_rows.csv"
    source = None
    split_col = None
    if csv_path.exists():
        sr = pd.read_csv(csv_path)
        lut = {int(r): s for r, s in zip(sr["row_id"], sr["split"])}
        if all(int(r) in lut for r in row_ids):
            split_col = np.array([lut[int(r)] for r in row_ids])
            source = "results/summary/fixed_split_rows.csv"
    if split_col is None:
        rng = np.random.default_rng(SPLIT_SEED)
        _, test_idx = group_split(groups, TRAIN_FRAC, rng)
        split_col = np.where(np.isin(np.arange(len(row_ids)), test_idx), "test", "train")
        source = ("RECONSTRUCTED from seed (fixed_split_rows.csv missing) - the "
                  "code+seed are identical to step 4, so the split is the same; "
                  "verify the PASS lines below")
        print(f"    [!] {source}")
    train_idx = np.where(split_col == "train")[0]
    test_idx = np.where(split_col == "test")[0]
    if info_path.exists():
        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        ok = (info.get("n_train") == len(train_idx) and
              info.get("n_test") == len(test_idx))
        print(f"    split sizes vs fixed_split_info.json: "
              f"{len(train_idx)}/{len(test_idx)} vs {info.get('n_train')}/{info.get('n_test')} "
              f"-> {'MATCH' if ok else 'MISMATCH'}")
    print(f"    split source: {source}")
    print(f"    rows: {len(train_idx)} train / {len(test_idx)} test "
          f"({np.unique(groups[train_idx]).shape[0]} / "
          f"{np.unique(groups[test_idx]).shape[0]} feature groups)")
    return train_idx, test_idx, source


def main():
    t0 = time.perf_counter()
    exact_enum = NSAMPLES >= 2 ** len(FEATURES) - 2
    print("=" * 70)
    print("STEP 4B - SHAP REPAIR (KernelSHAP, version-proof; closes [6/10] failure)")
    print("=" * 70)
    print(f"Seed: {SEED}   split seed: {SPLIT_SEED}   eps: {EPS}")
    print(f"Targets (4): {TARGETS}")
    print(f"KernelSHAP: background = {BG_ROWS} train rows (seed {SPLIT_SEED}), "
          f"nsamples = {NSAMPLES} -> "
          f"{'ALL 2^5 coalitions enumerated (exact)' if exact_enum else 'sampled coalitions (additivity-checked)'}")
    print(f"shap version: {shap.__version__}")

    # ---- load data ---------------------------------------------------------
    data_path = RESULTS_DIR / "data_check" / "modeling_dataset.csv"
    if not data_path.exists():
        sys.exit(f"Missing {data_path} - run step1_data_check.py first.")
    df = pd.read_csv(data_path)
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "row_id"})
    if "row_id" not in df.columns:
        df["row_id"] = np.arange(len(df))
    missing_cols = [c for c in FEATURES + TARGETS if c not in df.columns]
    if missing_cols:
        sys.exit(f"Columns missing in modeling_dataset.csv: {missing_cols}")
    X = df[FEATURES].to_numpy(dtype=float)
    Y = {tg: df[tg].to_numpy(dtype=float) for tg in TARGETS}
    c_path = RESULTS_DIR / "data_check" / "C_constants.json"
    if not c_path.exists():
        sys.exit(f"Missing {c_path} - run step1_data_check.py first.")
    with open(c_path, "r", encoding="utf-8") as f:
        CONSTS = json.load(f)

    a_star = {}
    for tg in TARGETS:
        p = RESULTS_DIR / tg / "irl_spc" / "tournament_summary.json"
        if not p.exists():
            sys.exit(f"Missing {p} - run step3_irl_spc.py first.")
        with open(p, "r", encoding="utf-8") as f:
            a_star[tg] = json.load(f)["a_star"]
    print(f"a* = {a_star}")

    train_idx, test_idx, split_source = recover_split(df)
    X_train, X_test = X[train_idx], X[test_idx]
    row_ids_test = df["row_id"].to_numpy()[test_idx]

    # ---- per target: refit + verify + KernelSHAP ----------------------------
    digest = {}
    for tg in TARGETS:
        a = a_star[tg]
        y = Y[tg]
        ytr, yte = y[train_idx], y[test_idx]
        xdir = RESULTS_DIR / tg / "xai"
        xdir.mkdir(parents=True, exist_ok=True)
        print("\n" + "-" * 70)
        print(f"Target {tg} - a* = {a}")
        try:
            # (1) refit on the 80% part and verify against step 4's saved metrics
            model = build_model(a)
            model.fit(X_train, ytr)
            pred_te = predict_batched(model, X_test)
            m = compute_metrics(yte, pred_te, CONSTS[tg], EPS)
            saved_path = xdir / "a_star_fixed_split_metrics.json"
            verify = "NO REFERENCE (a_star_fixed_split_metrics.json missing)"
            max_diff = float("nan")
            if saved_path.exists():
                with open(saved_path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                diffs = {k: abs(float(m[k]) - float(saved[k])) for k in METRIC_KEYS}
                max_diff = max(diffs.values())
                verify = ("PASS - same models as step 4" if max_diff <= VERIFY_TOL
                          else f"FAIL (max |diff| = {max_diff:.3e}; explainability still "
                               f"valid but check why the refit differs)")
            print(f"    refit verification: {verify}")
            print(f"    test metrics: MAE = {m['MAE']:.4f} RMSE = {m['RMSE']:.4f} "
                  f"R2 = {m['R2']:.4f} HRL = {m['HRL']:.4f}")

            # (2) KernelSHAP, uniform protocol for all four targets
            rng = np.random.default_rng(SPLIT_SEED)
            bg_idx = rng.choice(len(X_train), size=min(BG_ROWS, len(X_train)),
                                replace=False)
            background = X_train[bg_idx]
            explainer = shap.KernelExplainer(
                lambda d: predict_batched(model, d), background)
            print(f"    explaining {len(X_test)} test rows "
                  f"(background {len(background)}, nsamples {NSAMPLES}) ...")
            ts = time.perf_counter()
            try:
                sv = np.asarray(explainer.shap_values(
                    X_test, nsamples=NSAMPLES, silent=True), dtype=float)
            except TypeError:  # older shap without the silent kwarg
                sv = np.asarray(explainer.shap_values(X_test, nsamples=NSAMPLES),
                                dtype=float)
            if sv.ndim == 3:
                sv = sv[..., 0] if sv.shape[-1] == 1 else sv.mean(axis=-1)
            ev = float(np.ravel(explainer.expected_value)[0])
            print(f"    KernelSHAP done in {time.perf_counter() - ts:.1f} s "
                  f"(base value = {ev:.4f})")

            # (3) additivity check: base + sum(SHAP) must equal f(x)
            fx = predict_batched(model, X_test)
            resid = np.abs(ev + sv.sum(axis=1) - fx)
            add_max = float(resid.max())
            add_ok = add_max <= ADD_TOL
            print(f"    additivity residual: max = {add_max:.3e} -> "
                  f"{'PASS (Shapley values essentially exact)' if add_ok else 'WARNING: unexpected residual'}")

            # (4) artifacts (same filenames step 4 would have written)
            mean_abs = np.abs(sv).mean(axis=0)
            ma = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": mean_abs})
            ma = ma.sort_values("mean_abs_shap", ascending=False)
            ma.to_csv(xdir / f"shap_mean_abs_{a}.csv", index=False, float_format="%.6f")
            pd.DataFrame(sv, columns=[f"shap_{f}" for f in FEATURES]).to_csv(
                xdir / f"shap_values_{a}.csv", index=False, float_format="%.6f")
            pd.DataFrame({"row_id": row_ids_test,
                          **{f: X_test[:, j] for j, f in enumerate(FEATURES)}}).to_csv(
                xdir / f"shap_rows_{a}.csv", index=False, float_format="%.6f")
            with open(xdir / f"shap_base_value_{a}.json", "w", encoding="utf-8") as f:
                json.dump({"target": tg, "a_star": a, "base_value": ev,
                           "background_rows": int(len(background)),
                           "nsamples": NSAMPLES, "additivity_max_residual": add_max,
                           "note": "KernelSHAP, all 32 coalitions enumerated"}, f, indent=2)

            fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
            order = np.argsort(mean_abs)
            ax.barh(np.array(FEATURES)[order], mean_abs[order], color="#1f77b4")
            ax.set_xlabel("mean |SHAP value|")
            ax.set_title(f"SHAP feature importance - {tg} / {a} (KernelSHAP)")
            _save(fig, xdir / f"shap_bar_{a}.png")

            fig, axes = plt.subplots(1, len(FEATURES), figsize=(13.5, 3.3),
                                     constrained_layout=True)
            for j in range(len(FEATURES)):
                axes[j].scatter(X_test[:, j], sv[:, j], s=8, alpha=0.5,
                                color="#1f77b4", edgecolors="none")
                axes[j].set_title(FEATURES[j], fontsize=9)
                axes[j].set_xlabel("feature value", fontsize=8)
                if j == 0:
                    axes[j].set_ylabel("SHAP value")
                axes[j].tick_params(labelsize=7)
                axes[j].grid(alpha=0.25)
            fig.suptitle(f"SHAP summary / dependence - {tg} / {a} (KernelSHAP)",
                         fontsize=10)
            _save(fig, xdir / f"shap_summary_{a}.png")

            try:
                shap.summary_plot(sv, X_test, feature_names=FEATURES, show=False)
                plt.savefig(xdir / f"shap_beeswarm_{a}.png", dpi=150,
                            bbox_inches="tight")
                plt.close("all")
            except Exception:
                plt.close("all")

            top3 = list(ma["feature"].head(3))
            print(f"    SHAP top-3: {top3}")
            digest[tg] = {"a_star": a, "verify": verify, "max_diff": max_diff,
                          "additivity": add_max, "top3": top3,
                          "mean_abs": dict(zip(FEATURES, mean_abs))}
        except Exception as e:
            traceback.print_exc()
            digest[tg] = {"a_star": a, "error": str(e)}
            print(f"    [!] {tg} FAILED: {e}")

    # ---- Spearman agreement: SHAP vs IG, SHAP vs LIME ------------------------
    print("\n" + "-" * 70)
    print("Rank agreement: SHAP vs IG (surrogate) and SHAP vs LIME")
    rows = []
    for tg in TARGETS:
        a = a_star[tg]
        xdir = RESULTS_DIR / tg / "xai"
        d = digest.get(tg, {})
        row = {"target": tg, "a_star": a,
               "spearman_rho_IG_vs_SHAP": None, "p_value_IG_vs_SHAP": None,
               "spearman_rho_SHAP_vs_LIME": None, "p_value_SHAP_vs_LIME": None,
               "shap_verified": d.get("verify", "FAILED").split(" ")[0],
               "shap_additivity_max_residual": d.get("additivity")}
        shap_ma = d.get("mean_abs")
        if shap_ma is None and (xdir / f"shap_mean_abs_{a}.csv").exists():
            t = pd.read_csv(xdir / f"shap_mean_abs_{a}.csv")
            shap_ma = dict(zip(t["feature"], t["mean_abs_shap"]))
        ig_path = xdir / "ig_mean_abs.csv"
        if shap_ma is not None and ig_path.exists() and HAVE_SCIPY:
            t = pd.read_csv(ig_path)
            ig_ma = dict(zip(t["feature"], t["mean_abs_ig"]))
            common = [f for f in FEATURES if f in ig_ma and f in shap_ma]
            rho, pv = spearmanr([shap_ma[f] for f in common],
                                [ig_ma[f] for f in common])
            row["spearman_rho_IG_vs_SHAP"] = float(rho)
            row["p_value_IG_vs_SHAP"] = float(pv)
            print(f"    {tg}: SHAP vs IG rho = {rho:.3f}")
        lime_path = xdir / f"lime_mean_abs_weights_{a}.csv"
        if shap_ma is not None and lime_path.exists() and HAVE_SCIPY:
            t = pd.read_csv(lime_path)
            lime_ma = dict(zip(t["feature"], t["mean_abs_lime_weight"]))
            common = [f for f in FEATURES if f in lime_ma and f in shap_ma]
            rho, pv = spearmanr([shap_ma[f] for f in common],
                                [lime_ma[f] for f in common])
            row["spearman_rho_SHAP_vs_LIME"] = float(rho)
            row["p_value_SHAP_vs_LIME"] = float(pv)
            print(f"    {tg}: SHAP vs LIME rho = {rho:.3f}")
        rows.append(row)
    sdir = RESULTS_DIR / "summary"
    sdir.mkdir(parents=True, exist_ok=True)
    ig_df = pd.DataFrame(rows)
    ig_df.to_csv(sdir / "ig_shap_spearman.csv", index=False, float_format="%.6f")
    print(f"    rewritten -> {sdir / 'ig_shap_spearman.csv'}")

    # ---- top-3 table ----------------------------------------------------------
    top_rows = []
    for tg in TARGETS:
        d = digest.get(tg, {})
        a = d.get("a_star", a_star[tg])
        t3 = d.get("top3")
        if t3 is None:
            p = RESULTS_DIR / tg / "xai" / f"shap_mean_abs_{a}.csv"
            if p.exists():
                t = pd.read_csv(p)
                t3 = list(t["feature"].head(3))
        top_rows.append({"target": tg, "a_star": a,
                         "shap_rank_1": t3[0] if t3 and len(t3) > 0 else None,
                         "shap_rank_2": t3[1] if t3 and len(t3) > 1 else None,
                         "shap_rank_3": t3[2] if t3 and len(t3) > 2 else None})
    pd.DataFrame(top_rows).to_csv(sdir / "shap_top3_a_star.csv", index=False)

    # ---- rebuild the Excel workbook (same 6 sheets as step 4) ------------------
    sheets = []
    for name, fname in (("Algorithm_Summary", "step4_summary_algorithms.csv"),
                        ("IRL_SPC_Summary", "step4_summary_irl_spc.csv"),
                        ("Calibration", "calibration_stats.csv"),
                        ("IG_vs_SHAP", "ig_shap_spearman.csv"),
                        ("Pearson", "pearson_correlations.csv")):
        p = sdir / fname
        if p.exists():
            sheets.append((name, pd.read_csv(p)))
    adv_parts = []
    for tg in TARGETS:
        p = RESULTS_DIR / tg / "adversarial" / "adversarial_metrics.csv"
        if p.exists():
            dd = pd.read_csv(p)
            dd.insert(0, "target", tg)
            adv_parts.append(dd)
    if adv_parts:
        sheets.append(("Adversarial_a_star", pd.concat(adv_parts, ignore_index=True)))
    xlsx_path = sdir / "step4_summary_tables.xlsx"
    if sheets:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            for name, d in sheets:
                d.to_excel(writer, sheet_name=name[:31], index=False)
        print(f"    Excel workbook rebuilt ({len(sheets)} sheets) -> {xlsx_path}")

    if hasattr(config, "write_results_readme"):
        config.write_results_readme()
        print("    results/README.md regenerated (now includes the SHAP files)")

    # ---- paste-back summary ----------------------------------------------------
    print("\n" + "=" * 70)
    print("PASTE-BACK SUMMARY (copy everything between the two ====== lines)")
    print("=" * 70)
    print(f"- Split: {split_source}")
    print(f"- Protocol: KernelSHAP (no TreeExplainer), background = {BG_ROWS} train rows "
          f"(seed {SPLIT_SEED}), nsamples = {NSAMPLES} -> "
          f"{'all 32 coalitions enumerated (exact)' if exact_enum else 'sampled coalitions (additivity-checked)'}, "
          f"shap version {shap.__version__}")
    fmt_rho = lambda v: "n/a" if v is None else f"{v:.3f}"
    for tg in TARGETS:
        d = digest.get(tg, {})
        if "error" in d:
            print(f"- {tg} (a* = {d.get('a_star')}): FAILED - {d['error']}")
            continue
        print(f"- {tg} (a* = {d['a_star']}): refit verification = {d['verify']} "
              f"(max |diff| = {d['max_diff']:.3e}) | additivity residual = "
              f"{d['additivity']:.3e} | SHAP top-3 = {d['top3']}")
    if HAVE_SCIPY and len(rows):
        for r in rows:
            print(f"- {r['target']}: Spearman SHAP vs IG = "
                  f"{fmt_rho(r['spearman_rho_IG_vs_SHAP'])} | SHAP vs LIME = "
                  f"{fmt_rho(r['spearman_rho_SHAP_vs_LIME'])}")
    print("- Files written: results/<target>/xai/(shap_mean_abs_<a*>.csv, "
          "shap_values_<a*>.csv, shap_rows_<a*>.csv, shap_base_value_<a*>.json, "
          "shap_bar_<a*>.png, shap_summary_<a*>.png, shap_beeswarm_<a*>.png); "
          "results/summary/(ig_shap_spearman.csv [REWRITTEN], shap_top3_a_star.csv, "
          "step4_summary_tables.xlsx [rebuilt]); results/README.md [regenerated]")
    print(f"- Total step-4b runtime: {(time.perf_counter() - t0) / 60:.1f} min")
    print("- NEXT: paste this block back to the assistant to receive the final "
          "cross-step wrap-up of the IRL-SPC project.")
    print("=" * 70)


if __name__ == "__main__":
    main()
