#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
STEP 4 - Outputs: figures, summary tables, calibration, explainability (SHAP, LIME),
Integrated Gradients via a PyTorch MLP surrogate (Captum), and adversarial robustness.

Inputs (all produced by Steps 1-3; nothing needs to be recomputed for plots):
  results/data_check/modeling_dataset.csv       modeling dataset (Step 1)
  results/data_check/C_constants.json           fixed normalization constants (Step 1)
  results/standalone/all_rounds_metrics.csv     HRL table, round x algorithm x target (Step 2)
  results/<target>/<algorithm>/predictions.csv  pooled out-of-fold predictions per round (Step 2)
  results/<target>/irl_spc/tournament_summary.json  a* per target (Step 3)
  results/<target>/irl_spc/reward_trajectory.csv    cumulative rewards (Step 3)
  results/<target>/irl_spc/replay_*_frequency.csv   replay stability (Step 3)
  results/irl_spc/consistency_check.csv         a* vs standalone winner (Step 3)

What it produces (per target, regression versions only):
  1. ONE fixed 80/20 split (seed 2026, GROUP-AWARE so duplicate feature
     configurations never straddle the split); a* is fitted on the 80% and
     explained on the 20%.
  2. Performance plots: predicted-vs-actual and residuals per algorithm (from the
     saved out-of-fold predictions, all rounds pooled), HRL boxplots, HRL and
     reward over rounds, reward bar chart.
  3. Summary tables (CSV + Excel): algorithm x target with raw and normalized
     metrics mean +/- std, HRL, rank, final reward, times; plus an IRL-SPC
     summary (a*, agreement, stability).
  4. Pearson correlation heatmap of the 5 features and 4 targets.
  5. Calibration curves: 10 quantile bins of predictions, mean predicted vs mean
     observed with the identity line, all six algorithms per target; calibration
     slope, intercept and mean absolute gap (mean +/- std over rounds).
  6. SHAP on a*: TreeExplainer for XGBoost/RandomForest, LinearExplainer for
     Ridge, KernelExplainer (small background) otherwise; summary, bar and
     dependence-style plots; SHAP values saved as CSV.
  7. LIME (regression mode): 5 random test samples + best and worst predicted,
     plus mean absolute weights over 50 samples.
  8. Integrated Gradients: small PyTorch MLP SURROGATE per target trained on the
     same 80% split; fidelity reported (R2 vs the true target and vs a*'s
     predictions); IG with Captum (baseline = training mean, 100+ steps);
     global and per-sample attributions; IG vs SHAP rank comparison (Spearman).
     All IG figures are labeled "surrogate".
  9. Adversarial vulnerability on the 20% test part: eps_adv = 1%, 2%, 5%, 10%
     of each feature's TRAINING range (perturbations clipped to that range);
     attacks: (i) random noise, (ii) gradient-free worst case (50 random
     sign-corner perturbations per sample, keep the worst), (iii) FGSM/PGD on
     the surrogate (also evaluated as a transfer attack on a*). HRL, RMSE and
     R2 are plotted against eps_adv.
 10. Excel workbook + regenerated results/README.md + paste-back summary.

Config switch: XAI_ALL_MODELS (add `XAI_ALL_MODELS = True` to config.py).
Default False = SHAP, LIME and adversarial tests run on a* only.
WARNING when True: SHAP KernelExplainer and LIME run for ALL SIX algorithms on
every target - expect tens of minutes to about an hour of extra runtime.

Run:  python step4_outputs.py
"""

import json
import math
import sys
import time
import traceback
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

try:
    from scipy.stats import spearmanr
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

# build_model and compute_metrics are imported from step 2 so that the models
# explained here are EXACTLY the same objects used in the standalone evaluation.
try:
    from step2_standalone import build_model, compute_metrics
except ImportError:
    sys.exit("step2_standalone.py must be in the same folder as step4_outputs.py "
             "(build_model and compute_metrics are imported from it).")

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

SEED               = int(_cfg("SEED", "RANDOM_SEED", "GLOBAL_SEED", default=2026))
EPS                = float(_cfg("EPS", "EPS_MAPE", "MAPE_EPS", default=1e-8))
FEATURES           = list(_cfg("FEATURES", default=[
                       "PVK thickness", "ETL thickness", "HTL thickness",
                       "PVK/ETL Defect", "PVK/HTL Defect"]))
TARGETS            = list(_cfg("TARGETS", default=["Jsc", "Voc", "FF", "PCE"]))
RESULTS_DIR        = Path(_cfg("RESULTS_DIR", default="results"))

# Step-4 specific switches (all optional in config.py, defaults shown here)
XAI_ALL_MODELS     = bool(_cfg("XAI_ALL_MODELS", default=False))     # explain ALL six algorithms
SPLIT_SEED         = int(_cfg("XAI_SPLIT_SEED", "SEED", default=2026))  # fixed 80/20 split seed
TRAIN_FRAC         = float(_cfg("XAI_TRAIN_FRAC", default=0.8))
ADV_LEVELS         = tuple(float(v) for v in
                           _cfg("ADV_EPS_LEVELS", default=[0.01, 0.02, 0.05, 0.10]))
ADV_N_CORNER       = int(_cfg("ADV_N_CORNER", default=50))          # sign-corner candidates
ADV_PGD_STEPS      = int(_cfg("ADV_PGD_STEPS", default=10))
SHAP_NSAMPLES_KERNEL = int(_cfg("SHAP_NSAMPLES_KERNEL", default=100))
SHAP_KERNEL_MAX_TEST = int(_cfg("SHAP_KERNEL_MAX_TEST", default=100))
LIME_NUM_SAMPLES   = int(_cfg("LIME_NUM_SAMPLES", default=1000))
LIME_MEAN_SAMPLES  = int(_cfg("LIME_MEAN_SAMPLES", default=50))
IG_N_STEPS         = int(_cfg("IG_N_STEPS", default=100))
SURROGATE_EPOCHS   = int(_cfg("SURROGATE_EPOCHS", default=1000))
SURROGATE_BATCH    = int(_cfg("SURROGATE_BATCH", default=64))
PRED_BATCH         = int(_cfg("PRED_BATCH", default=2000))

ALGOS_ORDER = ["Ridge", "SVR", "RandomForest", "XGBoost", "kNN", "Stacking"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _save(fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _r2(y_true, y_pred):
    """Standard R^2 = 1 - SSres/SStot (guard: constant true values)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def predict_batched(model, X, batch=None):
    """model.predict in row batches (keeps memory low for the adversarial attacks)."""
    if batch is None:
        batch = PRED_BATCH
    X = np.asarray(X, dtype=float)
    if len(X) <= batch:
        return np.asarray(model.predict(X), dtype=float).ravel()
    out = []
    for i in range(0, len(X), batch):
        out.append(np.asarray(model.predict(X[i:i + batch]), dtype=float).ravel())
    return np.concatenate(out)


def group_split(groups, train_frac, rng):
    """ONE group-aware 80/20 split: shuffled groups are assigned to train until
    the train row budget is reached; the remaining groups go to test. Duplicate
    feature configurations therefore never straddle the split."""
    uniq = np.unique(groups)
    order = rng.permutation(uniq)
    sizes = {int(g): int((groups == g).sum()) for g in uniq}
    budget = int(round(train_frac * len(groups)))
    train_groups, acc = [], 0
    for g in order:
        if acc >= budget:
            break
        train_groups.append(int(g))
        acc += sizes[int(g)]
    mask = np.isin(groups, np.asarray(train_groups))
    return np.where(mask)[0], np.where(~mask)[0]


def _get_model(ctx, tg, algo):
    """Fitted model for (target, algorithm) - a* comes from section 1, the other
    algorithms (XAI_ALL_MODELS=True only) are fitted on demand and cached."""
    if algo == ctx["a_star_name"][tg]:
        return ctx["a_star_models"][tg]
    key = (tg, algo)
    if key not in ctx["extra_models"]:
        ytr = ctx["Y"][tg][ctx["train_idx"]]
        m = build_model(algo)
        m.fit(ctx["X_train"], ytr)
        ctx["extra_models"][key] = m
    return ctx["extra_models"][key]


def _clean_shap(sv):
    """Normalize whatever a shap explainer returned to a (n_samples, n_features) array."""
    if isinstance(sv, list):
        sv = sv[0]
    sv = np.asarray(sv, dtype=float)
    if sv.ndim == 3:
        sv = sv[..., 0] if sv.shape[-1] == 1 else sv.mean(axis=-1)
    if sv.ndim == 1:
        sv = sv.reshape(1, -1)
    return sv


def _require_split(ctx):
    if "train_idx" not in ctx:
        print("    SKIPPED (the fixed 80/20 split in section 1 failed - "
              "explainability sections need it).")
        return False
    return True


# ---------------------------------------------------------------------------
# Context: load everything steps 1-3 saved
# ---------------------------------------------------------------------------
def build_context():
    ctx = {"extra_models": {}, "shap_mean_abs": {}, "surrogate": {}}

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
    ctx["df"] = df
    ctx["X"] = df[FEATURES].to_numpy(dtype=float)
    ctx["Y"] = {tg: df[tg].to_numpy(dtype=float) for tg in TARGETS}
    ctx["row_ids"] = df["row_id"].to_numpy()
    key = df[FEATURES].round(10)
    ctx["groups"] = pd.factorize(key.apply(tuple, axis=1))[0]

    c_path = RESULTS_DIR / "data_check" / "C_constants.json"
    if not c_path.exists():
        sys.exit(f"Missing {c_path} - run step1_data_check.py first.")
    with open(c_path, "r", encoding="utf-8") as f:
        ctx["C"] = json.load(f)
    for tg in TARGETS:
        if float(np.min(ctx["Y"][tg])) <= 0:
            sys.exit(f"eps gate FAILED for {tg} (min <= 0) - rerun step1_data_check.py.")

    mets_path = RESULTS_DIR / "standalone" / "all_rounds_metrics.csv"
    if not mets_path.exists():
        sys.exit(f"Missing {mets_path} - run step2_standalone.py first.")
    ctx["mets"] = pd.read_csv(mets_path)
    for col in ("target", "algorithm", "round", "HRL"):
        if col not in ctx["mets"].columns:
            sys.exit(f"Column '{col}' missing in {mets_path}")

    tourn = {}
    for tg in TARGETS:
        p = RESULTS_DIR / tg / "irl_spc" / "tournament_summary.json"
        if not p.exists():
            sys.exit(f"Missing {p} - run step3_irl_spc.py first.")
        with open(p, "r", encoding="utf-8") as f:
            tourn[tg] = json.load(f)
    ctx["tourn"] = tourn
    ctx["a_star_name"] = {tg: tourn[tg]["a_star"] for tg in TARGETS}
    return ctx


# ---------------------------------------------------------------------------
# Section 1 - fixed 80/20 group split + fit a* per target
# ---------------------------------------------------------------------------
def sec1_split_fit(ctx, digest):
    X, Y, row_ids = ctx["X"], ctx["Y"], ctx["row_ids"]
    groups = ctx["groups"]
    rng = np.random.default_rng(SPLIT_SEED)
    train_idx, test_idx = group_split(groups, TRAIN_FRAC, rng)
    ctx["train_idx"], ctx["test_idx"] = train_idx, test_idx
    ctx["X_train"], ctx["X_test"] = X[train_idx], X[test_idx]

    sdir = RESULTS_DIR / "summary"
    sdir.mkdir(parents=True, exist_ok=True)
    split_rows = pd.DataFrame({
        "row_id": row_ids,
        "split": np.where(np.isin(np.arange(len(row_ids)), train_idx),
                          "train", "test")})
    split_rows.to_csv(sdir / "fixed_split_rows.csv", index=False)
    info = {
        "seed": SPLIT_SEED, "train_frac_target": TRAIN_FRAC,
        "n_rows": int(len(row_ids)), "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_groups": int(np.unique(groups).shape[0]),
        "n_groups_train": int(np.unique(groups[train_idx]).shape[0]),
        "n_groups_test": int(np.unique(groups[test_idx]).shape[0]),
        "note": "group-aware split: duplicate feature configurations never "
                "straddle the split; a* is fitted on train (80%) and explained "
                "on test (20%)",
    }
    with open(sdir / "fixed_split_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"    fixed split (seed {SPLIT_SEED}): {len(train_idx)} train rows / "
          f"{len(test_idx)} test rows "
          f"({info['n_groups_train']} / {info['n_groups_test']} feature groups)")

    models, preds = {}, {}
    for tg in TARGETS:
        a = ctx["a_star_name"][tg]
        y = Y[tg]
        ytr, yte = y[train_idx], y[test_idx]
        model = build_model(a)
        model.fit(ctx["X_train"], ytr)
        pred_te = predict_batched(model, ctx["X_test"])
        m = compute_metrics(yte, pred_te, ctx["C"][tg], EPS)
        models[tg], preds[tg] = model, pred_te
        xdir = RESULTS_DIR / tg / "xai"
        xdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"row_id": row_ids[test_idx], "y_true": yte,
                      "y_pred": pred_te}).to_csv(
            xdir / "a_star_fixed_split_predictions.csv", index=False,
            float_format="%.6f")
        with open(xdir / "a_star_fixed_split_metrics.json", "w",
                  encoding="utf-8") as f:
            json.dump({"target": tg, "a_star": a, "seed": SPLIT_SEED,
                       "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
                       **m}, f, indent=2)
        print(f"    {tg:4s}: a* = {a:13s} fitted on 80% | test MAE = {m['MAE']:.4f} "
              f"RMSE = {m['RMSE']:.4f} R2 = {m['R2']:.4f} HRL = {m['HRL']:.4f}")
        digest["targets"][tg]["a_star"] = a
        digest["targets"][tg]["fixed_split"] = {
            k: round(m[k], 4) for k in ("MAE", "RMSE", "R2", "MAPE", "HRL")}
    ctx["a_star_models"], ctx["a_star_pred"] = models, preds


# ---------------------------------------------------------------------------
# Section 2 - performance plots
# ---------------------------------------------------------------------------
def sec2_performance_plots(ctx, digest):
    mets = ctx["mets"]
    figs_dir = RESULTS_DIR / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    made = 0

    # (a) HRL boxplots per algorithm, one figure per target
    for tg in TARGETS:
        data = [mets[(mets["target"] == tg) & (mets["algorithm"] == a)]["HRL"].to_numpy()
                for a in ALGOS_ORDER]
        fig, ax = plt.subplots(figsize=(7.4, 4.4), constrained_layout=True)
        ax.boxplot(data, showmeans=True, patch_artist=True)
        ax.set_xticks(range(1, len(ALGOS_ORDER) + 1))
        ax.set_xticklabels(ALGOS_ORDER, rotation=20, ha="right")
        ax.set_ylabel("HRL (higher is better)")
        ax.set_title(f"HRL distribution over rounds - {tg}")
        ax.grid(alpha=0.3, axis="y")
        _save(fig, figs_dir / f"step4_hrl_boxplot_{tg}.png")
        made += 1

    # (b) HRL and cumulative reward over rounds
    for tg in TARGETS:
        fig, axes = plt.subplots(2, 1, figsize=(7.8, 7.2), sharex=True,
                                 constrained_layout=True)
        sub = mets[mets["target"] == tg]
        for a in ALGOS_ORDER:
            s = sub[sub["algorithm"] == a].sort_values("round")
            axes[0].plot(s["round"], s["HRL"], lw=1.2, label=a)
        axes[0].set_ylabel("HRL")
        axes[0].set_title(f"{tg}: HRL (top) and cumulative reward (bottom) over rounds")
        axes[0].grid(alpha=0.3)
        rpath = RESULTS_DIR / tg / "irl_spc" / "reward_trajectory.csv"
        if rpath.exists():
            r = pd.read_csv(rpath)
            for a in ALGOS_ORDER:
                if a in r.columns:
                    axes[1].plot(r["round"], r[a], lw=1.2, marker="o", ms=2.5, label=a)
        axes[1].set_ylabel("cumulative reward")
        axes[1].set_xlabel("round t")
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=7, ncol=2)
        _save(fig, figs_dir / f"step4_hrl_reward_{tg}.png")
        made += 1

    # (c) reward bar chart (final tournament rewards per target)
    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    x = np.arange(len(ALGOS_ORDER))
    w = 0.2
    for i, tg in enumerate(TARGETS):
        fr = ctx["tourn"][tg].get("final_rewards", {})
        vals = [float(fr.get(a, 0)) for a in ALGOS_ORDER]
        ax.bar(x + (i - 1.5) * w, vals, w, label=tg)
    ax.set_xticks(x)
    ax.set_xticklabels(ALGOS_ORDER, rotation=20, ha="right")
    ax.set_ylabel("final reward (tournaments won)")
    ax.set_title("IRL-SPC final rewards per algorithm and target")
    ax.legend(title="target")
    ax.grid(alpha=0.3, axis="y")
    _save(fig, figs_dir / "step4_reward_bars.png")
    made += 1

    # (d) predicted-vs-actual and residuals per algorithm (saved OOF predictions)
    skipped = []
    for tg in TARGETS:
        for algo in ALGOS_ORDER:
            ppath = RESULTS_DIR / tg / algo / "predictions.csv"
            if not ppath.exists():
                skipped.append(f"{tg}/{algo}")
                continue
            p = pd.read_csv(ppath)
            yt, yp = p["y_true"].to_numpy(), p["y_pred"].to_numpy()
            lims = [float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))]
            fig, ax = plt.subplots(figsize=(5.6, 5.4), constrained_layout=True)
            ax.scatter(yt, yp, s=5, alpha=0.12, color="#1f77b4", edgecolors="none")
            ax.plot(lims, lims, "k--", lw=1)
            ax.set_xlabel("actual")
            ax.set_ylabel("predicted")
            ax.set_title(f"{tg} - {algo}: predicted vs actual\n"
                         "(held-out data, all rounds pooled)", fontsize=9)
            _save(fig, RESULTS_DIR / tg / algo / "step4_pred_vs_actual.png")
            made += 1
            res = yp - yt
            fig, ax = plt.subplots(figsize=(5.6, 5.4), constrained_layout=True)
            ax.scatter(yp, res, s=5, alpha=0.12, color="#d62728", edgecolors="none")
            ax.axhline(0.0, color="k", ls="--", lw=1)
            ax.set_xlabel("predicted")
            ax.set_ylabel("residual (predicted - actual)")
            ax.set_title(f"{tg} - {algo}: residuals\n"
                         "(held-out data, all rounds pooled)", fontsize=9)
            _save(fig, RESULTS_DIR / tg / algo / "step4_residuals.png")
            made += 1
    if skipped:
        print(f"    (no predictions.csv for {len(skipped)} algorithm/target pairs - "
              "those two plots were skipped; rerun step 2 with SAVE_PREDICTIONS=True "
              "if you need them)")
    print(f"    {made} figures written")

# ---------------------------------------------------------------------------
# Section 3 - summary tables (CSV; the Excel workbook is assembled in section 10)
# ---------------------------------------------------------------------------
def sec3_summary_tables(ctx, digest):
    mets = ctx["mets"].copy()
    mets["round_rank"] = mets.groupby(["target", "round"])["HRL"].rank(
        ascending=False, method="average")

    summary = (mets.groupby(["target", "algorithm"])
               .agg(n_rounds=("HRL", "size"),
                    MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
                    RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
                    R2_mean=("R2", "mean"), R2_std=("R2", "std"),
                    MAPE_mean=("MAPE", "mean"), MAPE_std=("MAPE", "std"),
                    MAE_n_mean=("MAE_n", "mean"), RMSE_n_mean=("RMSE_n", "mean"),
                    R2_n_mean=("R2_n", "mean"), MAPE_n_mean=("MAPE_n", "mean"),
                    HRL_mean=("HRL", "mean"), HRL_std=("HRL", "std"),
                    HRL_min=("HRL", "min"), HRL_max=("HRL", "max"),
                    train_time_s_mean=("train_time_s", "mean"),
                    predict_time_s_mean=("predict_time_s", "mean"),
                    mean_round_rank=("round_rank", "mean"))
               .reset_index())
    summary = summary.sort_values(["target", "HRL_mean"],
                                  ascending=[True, False]).copy()
    summary["rank_by_mean_HRL"] = summary.groupby("target").cumcount() + 1

    rewards = []
    for _, r in summary.iterrows():
        fr = ctx["tourn"][r["target"]].get("final_rewards", {})
        rewards.append(int(fr.get(r["algorithm"], 0)))
    summary["final_reward"] = rewards

    # formatted "mean +/- std" strings for the Excel sheet
    summary["HRL_mean_pm_std"] = [f"{m:.4f} +/- {s:.4f}"
                                  for m, s in zip(summary["HRL_mean"], summary["HRL_std"])]
    for k in ("MAE", "RMSE", "R2", "MAPE"):
        summary[k + "_mean_pm_std"] = [f"{m:.4f} +/- {s:.4f}" for m, s in
                                       zip(summary[k + "_mean"], summary[k + "_std"])]

    sdir = RESULTS_DIR / "summary"
    sdir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(sdir / "step4_summary_algorithms.csv", index=False,
                   float_format="%.6f")
    ctx["summary_algorithms"] = summary

    # IRL-SPC summary: a*, agreement, stability
    cc_path = RESULTS_DIR / "irl_spc" / "consistency_check.csv"
    cc = pd.read_csv(cc_path) if cc_path.exists() else pd.DataFrame()
    rows = []
    for tg in TARGETS:
        a_star = ctx["a_star_name"][tg]
        winner_row = summary[(summary["target"] == tg) &
                             (summary["rank_by_mean_HRL"] == 1)]
        standalone_winner = (winner_row["algorithm"].iloc[0]
                             if len(winner_row) else "")
        agreement = "CONSISTENT" if a_star == standalone_winner else "DIFFERENT"
        seeded = boot = None
        for fname, key in (("replay_seeds_frequency.csv", "seeded"),
                           ("replay_bootstrap_frequency.csv", "bootstrap")):
            p = RESULTS_DIR / tg / "irl_spc" / fname
            if p.exists():
                fdf = pd.read_csv(p)
                hit = fdf[fdf["algorithm"] == a_star]
                if len(hit):
                    if key == "seeded":
                        seeded = float(hit["frequency"].iloc[0])
                    else:
                        boot = float(hit["frequency"].iloc[0])
        rho = None
        if len(cc):
            hit = cc[cc["target"] == tg]
            if len(hit) and "spearman_rho" in hit.columns:
                rho = float(hit["spearman_rho"].iloc[0])
        fresh_mean = fresh_std = None
        n_fresh = None
        fp = RESULTS_DIR / tg / "irl_spc" / "a_star_final_summary.json"
        if fp.exists():
            with open(fp, "r", encoding="utf-8") as f:
                fj = json.load(f)
            fresh_mean = fj.get("HRL_mean")
            fresh_std = fj.get("HRL_std")
            n_fresh = fj.get("n_runs")
        rows.append({
            "target": tg, "a_star": a_star,
            "standalone_winner": standalone_winner, "agreement": agreement,
            "stability_seeded_replay": seeded,
            "stability_bootstrap_replay": boot,
            "spearman_rho_rankings": rho,
            "tournament_final_rewards": " ".join(
                f"{a}={ctx['tourn'][tg].get('final_rewards', {}).get(a, 0)}"
                for a in ALGOS_ORDER),
            "a_star_fresh_HRL_mean": fresh_mean,
            "a_star_fresh_HRL_std": fresh_std,
            "n_fresh_runs": n_fresh,
        })
        digest["targets"][tg]["agreement"] = agreement
    irl = pd.DataFrame(rows)
    irl.to_csv(sdir / "step4_summary_irl_spc.csv", index=False)
    ctx["summary_irl_spc"] = irl
    print(f"    {len(summary)} algorithm x target rows -> "
          f"{sdir / 'step4_summary_algorithms.csv'}")
    print(f"    IRL-SPC summary -> {sdir / 'step4_summary_irl_spc.csv'}")


# ---------------------------------------------------------------------------
# Section 4 - Pearson correlation heatmap (5 features + 4 targets)
# ---------------------------------------------------------------------------
def sec4_pearson(ctx, digest):
    df = ctx["df"]
    cols = FEATURES + TARGETS
    corr = df[cols].corr(method="pearson")
    sdir = RESULTS_DIR / "summary"
    sdir.mkdir(parents=True, exist_ok=True)
    corr.to_csv(sdir / "pearson_correlations.csv", float_format="%.6f")

    fig, ax = plt.subplots(figsize=(8.6, 7.4), constrained_layout=True)
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}",
                    ha="center", va="center", fontsize=7,
                    color="black" if abs(corr.values[i, j]) < 0.6 else "white")
    fig.colorbar(im, ax=ax, shrink=0.85, label="Pearson r")
    ax.set_title("Pearson correlation: 5 features + 4 targets")
    _save(fig, RESULTS_DIR / "figures" / "step4_pearson_heatmap.png")
    print(f"    saved -> results/summary/pearson_correlations.csv and "
          f"results/figures/step4_pearson_heatmap.png")


# ---------------------------------------------------------------------------
# Section 5 - calibration curves (10 quantile bins, per target, 6 algorithms)
# ---------------------------------------------------------------------------
def _calibration_one(pred, y_true, n_bins=10):
    """Returns (slope, intercept, mean_abs_gap, bin_pred, bin_obs)."""
    pred = np.asarray(pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    q = pd.qcut(pred, n_bins, labels=False, duplicates="drop")
    tmp = pd.DataFrame({"p": pred, "y": y_true, "q": q})
    g = tmp.groupby("q")
    bin_pred = g["p"].mean().to_numpy()
    bin_obs = g["y"].mean().to_numpy()
    slope, intercept = np.polyfit(pred, y_true, 1)
    gap = float(np.mean(np.abs(bin_pred - bin_obs)))
    return float(slope), float(intercept), gap, bin_pred, bin_obs


def sec5_calibration(ctx, digest):
    mets = ctx["mets"]
    rows, skipped = [], []
    figs_dir = RESULTS_DIR / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    for tg in TARGETS:
        fig, ax = plt.subplots(figsize=(7.0, 6.4), constrained_layout=True)
        plotted = 0
        for algo in ALGOS_ORDER:
            ppath = RESULTS_DIR / tg / algo / "predictions.csv"
            if not ppath.exists():
                skipped.append(f"{tg}/{algo}")
                continue
            p = pd.read_csv(ppath)
            slopes, intercepts, gaps = [], [], []
            r0_bins = None
            for rnd, sub in p.groupby("round"):
                sl, ic, gp, bp, bo = _calibration_one(
                    sub["y_pred"].to_numpy(), sub["y_true"].to_numpy())
                slopes.append(sl)
                intercepts.append(ic)
                gaps.append(gp)
                if r0_bins is None:
                    r0_bins = (bp, bo)
            if r0_bins is None:
                skipped.append(f"{tg}/{algo}")
                continue
            bp, bo = r0_bins
            ax.plot(bp, bo, marker="o", ms=4, lw=1.1, label=algo)
            plotted += 1
            rows.append({"target": tg, "algorithm": algo,
                         "n_rounds": len(slopes),
                         "slope_mean": float(np.mean(slopes)),
                         "slope_std": float(np.std(slopes, ddof=1)) if len(slopes) > 1 else 0.0,
                         "intercept_mean": float(np.mean(intercepts)),
                         "intercept_std": float(np.std(intercepts, ddof=1)) if len(intercepts) > 1 else 0.0,
                         "mean_abs_gap_mean": float(np.mean(gaps)),
                         "mean_abs_gap_std": float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0,
                         "slope_round0": slopes[0], "intercept_round0": intercepts[0],
                         "mean_abs_gap_round0": gaps[0]})
            if algo in [ctx["a_star_name"][tg]]:
                digest["targets"][tg]["calibration"] = {
                    "slope_mean": round(float(np.mean(slopes)), 4),
                    "intercept_mean": round(float(np.mean(intercepts)), 4),
                    "mean_abs_gap_mean": round(float(np.mean(gaps)), 5)}
        lims = [0.0, 1.0]
        all_vals = ax.get_xlim() + ax.get_ylim()
        if plotted:
            lo = float(np.nanmin(all_vals))
            hi = float(np.nanmax(all_vals))
            lims = [lo, hi]
        ax.plot(lims, lims, "k--", lw=1, label="identity")
        ax.set_xlabel("mean predicted (per quantile bin)")
        ax.set_ylabel("mean observed (per quantile bin)")
        ax.set_title(f"Calibration, round 0 predictions - {tg}")
        if plotted:
            ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
        _save(fig, figs_dir / f"step4_calibration_{tg}.png")
    cal = pd.DataFrame(rows)
    sdir = RESULTS_DIR / "summary"
    sdir.mkdir(parents=True, exist_ok=True)
    cal.to_csv(sdir / "calibration_stats.csv", index=False, float_format="%.6f")
    print(f"    calibration stats for {len(cal)} algorithm/target pairs -> "
          f"{sdir / 'calibration_stats.csv'}")
    if skipped:
        print(f"    (skipped {len(skipped)} pairs without predictions.csv)")

# ---------------------------------------------------------------------------
# Section 6 - SHAP explainability (a*, or all six when XAI_ALL_MODELS=True)
# ---------------------------------------------------------------------------
def sec6_shap(ctx, digest):
    try:
        import shap
    except ImportError:
        print("    SKIPPED: shap is not installed. Run:  pip install shap")
        return
    if not _require_split(ctx):
        return
    np.random.seed(SPLIT_SEED)  # reproducible background sampling inside shap
    X_train, X_test = ctx["X_train"], ctx["X_test"]
    n_feat = len(FEATURES)

    for tg in TARGETS:
        ytr = ctx["Y"][tg][ctx["train_idx"]]
        a = ctx["a_star_name"][tg]
        algos = ALGOS_ORDER if XAI_ALL_MODELS else [a]
        xdir = RESULTS_DIR / tg / "xai"
        xdir.mkdir(parents=True, exist_ok=True)
        for algo in algos:
            model = _get_model(ctx, tg, algo)
            path_tag = f"{tg}_{algo}"
            print(f"    {tg} / {algo}: computing SHAP values ...")
            if algo in ("XGBoost", "RandomForest"):
                explainer = shap.TreeExplainer(model)
                X_ex = X_test
                sv = _clean_shap(_safe_shap(explainer, X_ex))
            elif algo == "Ridge":
                # Ridge lives inside a scaler pipeline; explain the linear model
                # on the standardized features (attributions map 1:1 to the
                # original features because standardization is affine).
                scaler = model.named_steps["scaler"]
                ridge = model.named_steps["model"]
                Xtr_s = scaler.transform(X_train)
                X_ex_s = scaler.transform(X_test)
                explainer = shap.LinearExplainer(ridge, Xtr_s)
                X_ex = X_test
                sv = _clean_shap(_safe_shap(explainer, X_ex_s))
            else:  # SVR, kNN, Stacking -> KernelExplainer with a small background
                k = min(25, len(X_train))
                bg = shap.kmeans(X_train, k)
                X_ex = X_test[:min(SHAP_KERNEL_MAX_TEST, len(X_test))]
                explainer = shap.KernelExplainer(
                    lambda d: predict_batched(model, np.asarray(d, dtype=float)), bg)
                print(f"      (Kernel explainer: {len(X_ex)} rows x "
                      f"nsamples={SHAP_NSAMPLES_KERNEL} model evaluations - slow path)")
                sv = _clean_shap(np.asarray(explainer.shap_values(
                    X_ex, nsamples=SHAP_NSAMPLES_KERNEL)))
            if sv.shape[1] != n_feat:
                print(f"      unexpected SHAP shape {sv.shape} - skipping {path_tag}")
                continue

            mean_abs = np.abs(sv).mean(axis=0)
            ma = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": mean_abs})
            ma = ma.sort_values("mean_abs_shap", ascending=False)
            ma.to_csv(xdir / f"shap_mean_abs_{algo}.csv", index=False,
                      float_format="%.6f")
            pd.DataFrame(sv, columns=[f"shap_{f}" for f in FEATURES]).to_csv(
                xdir / f"shap_values_{algo}.csv", index=False, float_format="%.6f")
            if X_ex.shape[0] == len(X_test):
                pd.DataFrame({"row_id": ctx["row_ids"][ctx["test_idx"]],
                              **{f: X_ex[:, j] for j, f in enumerate(FEATURES)}}) \
                    .to_csv(xdir / f"shap_rows_{algo}.csv", index=False,
                            float_format="%.6f")

            # bar plot (mean |SHAP|)
            fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
            order = np.argsort(mean_abs)
            ax.barh(np.array(FEATURES)[order], mean_abs[order], color="#1f77b4")
            ax.set_xlabel("mean |SHAP value|")
            ax.set_title(f"SHAP feature importance - {tg} / {algo}")
            _save(fig, xdir / f"shap_bar_{algo}.png")

            # summary + dependence-style plots: SHAP value vs feature value
            fig, axes = plt.subplots(1, n_feat, figsize=(13.5, 3.3),
                                     constrained_layout=True)
            for j in range(n_feat):
                axes[j].scatter(X_ex[:, j], sv[:, j], s=8, alpha=0.5,
                                color="#1f77b4", edgecolors="none")
                axes[j].set_title(FEATURES[j], fontsize=9)
                axes[j].set_xlabel("feature value", fontsize=8)
                if j == 0:
                    axes[j].set_ylabel("SHAP value")
                axes[j].tick_params(labelsize=7)
                axes[j].grid(alpha=0.25)
            fig.suptitle(f"SHAP summary / dependence - {tg} / {algo}", fontsize=10)
            _save(fig, xdir / f"shap_summary_{algo}.png")

            # official beeswarm as a bonus (guarded: plotting API may vary)
            try:
                shap.summary_plot(sv, X_ex, feature_names=FEATURES, show=False)
                plt.savefig(xdir / f"shap_beeswarm_{algo}.png", dpi=150,
                            bbox_inches="tight")
                plt.close("all")
            except Exception:
                plt.close("all")

            if algo == a:
                digest["targets"][tg]["shap_top3"] = list(ma["feature"].head(3))
                ctx["shap_mean_abs"][tg] = mean_abs
    print("    SHAP done (values, bar and summary plots per explained model)")


def _safe_shap(explainer, X):
    """shap_values() with a fallback to the newer Explanation API."""
    try:
        return explainer.shap_values(X)
    except Exception:
        return np.asarray(explainer(X).values)


# ---------------------------------------------------------------------------
# Section 7 - LIME explainability (regression mode)
# ---------------------------------------------------------------------------
def sec7_lime(ctx, digest):
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        print("    SKIPPED: lime is not installed. Run:  pip install lime")
        return
    if not _require_split(ctx):
        return
    X_train, X_test = ctx["X_train"], ctx["X_test"]
    n_feat = len(FEATURES)

    for tg in TARGETS:
        yte = ctx["Y"][tg][ctx["test_idx"]]
        a = ctx["a_star_name"][tg]
        algos = ALGOS_ORDER if XAI_ALL_MODELS else [a]
        xdir = RESULTS_DIR / tg / "xai"
        xdir.mkdir(parents=True, exist_ok=True)
        for algo in algos:
            model = _get_model(ctx, tg, algo)
            pred_te = (ctx["a_star_pred"][tg] if algo == a
                       else predict_batched(model, X_test))
            err = np.abs(yte - pred_te)
            rng = np.random.default_rng(SPLIT_SEED + 7)
            rand_idx = rng.choice(len(X_test), size=min(5, len(X_test)),
                                  replace=False)
            sample_defs = [(f"random_{k + 1}", int(i)) for k, i in enumerate(rand_idx)]
            sample_defs.append(("best_predicted", int(np.argmin(err))))
            sample_defs.append(("worst_predicted", int(np.argmax(err))))

            lime_ex = LimeTabularExplainer(
                X_train.astype(float), feature_names=FEATURES, mode="regression",
                discretize_continuous=False, random_state=SPLIT_SEED)
            print(f"    {tg} / {algo}: LIME local explanations "
                  f"({len(sample_defs)} samples x num_samples={LIME_NUM_SAMPLES}) ...")
            rows, panels = [], []
            for kind, i in sample_defs:
                exp = lime_ex.explain_instance(
                    X_test[i].astype(float), model.predict,
                    num_features=n_feat, num_samples=LIME_NUM_SAMPLES)
                amap = exp.as_map()
                key = 1 if 1 in amap else next(iter(amap))
                wmap = {int(fi): float(w) for fi, w in amap[key]}
                for j, f in enumerate(FEATURES):
                    rows.append({"sample_kind": kind,
                                 "test_row": int(i),
                                 "row_id": int(ctx["row_ids"][ctx["test_idx"][i]]),
                                 "feature": f, "weight": wmap.get(j, 0.0)})
                panels.append((kind, [wmap.get(j, 0.0) for j in range(n_feat)]))

            ldf = pd.DataFrame(rows)
            ldf.to_csv(xdir / f"lime_samples_{algo}.csv", index=False,
                       float_format="%.6f")

            # one figure with all local explanation bars
            fig, axes = plt.subplots(2, (len(panels) + 1) // 2,
                                     figsize=(3.0 * ((len(panels) + 1) // 2), 6.4),
                                     constrained_layout=True)
            axes = np.atleast_1d(axes).ravel()
            for k, (kind, ws) in enumerate(panels):
                ax = axes[k]
                order = np.argsort(np.abs(ws))
                ax.barh(np.array(FEATURES)[order], np.array(ws)[order],
                        color=np.where(np.array(ws)[order] >= 0, "#2ca02c", "#d62728"))
                ax.set_title(kind, fontsize=8)
                ax.tick_params(labelsize=6)
                ax.axvline(0.0, color="k", lw=0.8)
            for k in range(len(panels), len(axes)):
                axes[k].axis("off")
            fig.suptitle(f"LIME local weights - {tg} / {algo}", fontsize=10)
            _save(fig, xdir / f"lime_local_{algo}.png")

            # mean absolute weights over many random samples
            n_mean = min(LIME_MEAN_SAMPLES, len(X_test))
            mean_idx = rng.choice(len(X_test), size=n_mean, replace=False)
            accum = np.zeros(n_feat)
            print(f"      mean |weight| over {n_mean} samples ...")
            for k, i in enumerate(mean_idx):
                exp = lime_ex.explain_instance(
                    X_test[i].astype(float), model.predict,
                    num_features=n_feat, num_samples=LIME_NUM_SAMPLES)
                amap = exp.as_map()
                key = 1 if 1 in amap else next(iter(amap))
                wmap = {int(fi): float(w) for fi, w in amap[key]}
                accum += np.array([abs(wmap.get(j, 0.0)) for j in range(n_feat)])
                if (k + 1) % 10 == 0:
                    print(f"        {k + 1}/{n_mean}")
            mean_w = accum / n_mean
            mdf = pd.DataFrame({"feature": FEATURES, "mean_abs_lime_weight": mean_w})
            mdf = mdf.sort_values("mean_abs_lime_weight", ascending=False)
            mdf.to_csv(xdir / f"lime_mean_abs_weights_{algo}.csv", index=False,
                       float_format="%.6f")
            fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
            order = np.argsort(mean_w)
            ax.barh(np.array(FEATURES)[order], mean_w[order], color="#ff7f0e")
            ax.set_xlabel(f"mean |LIME weight| over {n_mean} samples")
            ax.set_title(f"LIME global importance - {tg} / {algo}")
            _save(fig, xdir / f"lime_mean_abs_{algo}.png")

            if algo == a:
                digest["targets"][tg]["lime_top3"] = list(mdf["feature"].head(3))
    print("    LIME done")

# ---------------------------------------------------------------------------
# Section 8 - MLP surrogate (PyTorch) + Integrated Gradients (Captum)
# ---------------------------------------------------------------------------
def sec8_surrogate_ig(ctx, digest):
    try:
        import torch
        import torch.nn as nn
        from captum.attr import IntegratedGradients
    except ImportError as e:
        print(f"    SKIPPED: torch/captum not installed ({e.__class__.__name__}). "
              "Run:  pip install torch captum")
        return
    if not _require_split(ctx):
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"    device: {device} (CPU is perfectly fine for this MLP size)")
    n_feat = len(FEATURES)
    spearman_rows = []
    X_train, X_test = ctx["X_train"], ctx["X_test"]

    for tg in TARGETS:
        ytr = ctx["Y"][tg][ctx["train_idx"]]
        yte = ctx["Y"][tg][ctx["test_idx"]]
        xdir = RESULTS_DIR / tg / "xai"
        xdir.mkdir(parents=True, exist_ok=True)

        # standardize features and target on the 80% train part only
        sx = StandardScaler().fit(X_train)
        Xtr_s = sx.transform(X_train).astype(np.float32)
        Xte_s = sx.transform(X_test).astype(np.float32)
        ym, ys = float(np.mean(ytr)), float(np.std(ytr))
        if ys == 0.0:
            ys = 1.0
        ytr_s = ((ytr - ym) / ys).astype(np.float32)

        torch.manual_seed(SPLIT_SEED)
        mlp = nn.Sequential(
            nn.Linear(n_feat, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1)).to(device)
        opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
        Xtr_t = torch.tensor(Xtr_s, device=device)
        ytr_t = torch.tensor(ytr_s, device=device).view(-1, 1)
        ntr = len(Xtr_t)
        print(f"    {tg}: training MLP surrogate "
              f"({SURROGATE_EPOCHS} epochs, batch {SURROGATE_BATCH}) ...")
        final_loss = float("nan")
        for epoch in range(SURROGATE_EPOCHS):
            perm = torch.randperm(ntr, device=device)
            for i in range(0, ntr, SURROGATE_BATCH):
                idx = perm[i:i + SURROGATE_BATCH]
                loss = torch.mean((mlp(Xtr_t[idx]) - ytr_t[idx]) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
            final_loss = float(loss.detach().cpu())
        mlp.eval()

        Xte_t = torch.tensor(Xte_s, device=device)
        with torch.no_grad():
            pred_s = mlp(Xte_t).cpu().detach().numpy().ravel()
        pred = pred_s * ys + ym
        fid_true = _r2(yte, pred)
        fid_astar = _r2(ctx["a_star_pred"][tg], pred)
        sur_err = np.abs(yte - pred)
        with open(xdir / "surrogate_fidelity.json", "w", encoding="utf-8") as f:
            json.dump({"target": tg, "device": str(device),
                       "epochs": SURROGATE_EPOCHS, "final_train_mse_scaled": final_loss,
                       "note": "MLP surrogate trained on the same fixed 80% split; "
                               "all IG figures and files are surrogate-based",
                       "R2_surrogate_vs_true_target": fid_true,
                       "R2_surrogate_vs_a_star_predictions": fid_astar}, f, indent=2)
        pd.DataFrame({"row_id": ctx["row_ids"][ctx["test_idx"]],
                      "y_true": yte, "a_star_pred": ctx["a_star_pred"][tg],
                      "surrogate_pred": pred}).to_csv(
            xdir / "surrogate_predictions.csv", index=False, float_format="%.6f")
        print(f"      fidelity: R2 vs true target = {fid_true:.4f} | "
              f"R2 vs a* ({ctx['a_star_name'][tg]}) predictions = {fid_astar:.4f}")
        digest["targets"][tg]["surrogate_R2_true"] = round(fid_true, 4)
        digest["targets"][tg]["surrogate_R2_astar"] = round(fid_astar, 4)
        ctx["surrogate"][tg] = {"mlp": mlp, "device": device, "sx": sx,
                                "x_mean": sx.mean_, "x_std": sx.scale_,
                                "y_mean": ym, "y_std": ys,
                                "Xte_s": Xte_s, "pred": pred}

        # ---- Integrated Gradients (Captum), baseline = training mean ----
        ig = IntegratedGradients(mlp)
        baseline = torch.tensor(Xtr_s.mean(axis=0), dtype=torch.float32,
                                device=device).unsqueeze(0)
        attrs = ig.attribute(Xte_t, baselines=baseline, n_steps=IG_N_STEPS)
        A = attrs.cpu().detach().numpy()
        mean_abs_ig = np.abs(A).mean(axis=0)

        ig_df = pd.DataFrame({"feature": FEATURES, "mean_abs_ig": mean_abs_ig})
        ig_df = ig_df.sort_values("mean_abs_ig", ascending=False)
        ig_df.to_csv(xdir / "ig_mean_abs.csv", index=False, float_format="%.6f")
        pd.DataFrame(A, columns=[f"ig_{f}" for f in FEATURES]).to_csv(
            xdir / "ig_per_sample.csv", index=False, float_format="%.6f")

        # global attributions (labeled surrogate)
        fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
        order = np.argsort(mean_abs_ig)
        ax.barh(np.array(FEATURES)[order], mean_abs_ig[order], color="#9467bd")
        ax.set_xlabel("mean |Integrated Gradients| (standardized inputs)")
        ax.set_title(f"IG global attributions - {tg} (MLP surrogate)")
        _save(fig, xdir / "ig_global_surrogate.png")

        # per-sample attributions heatmap (labeled surrogate)
        vmax = float(np.percentile(np.abs(A), 98)) or 1e-12
        fig, ax = plt.subplots(figsize=(7.6, 6.6), constrained_layout=True)
        im = ax.imshow(A, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(n_feat))
        ax.set_xticklabels(FEATURES, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("test sample (fixed 20% split)")
        ax.set_xlabel("feature (standardized)")
        fig.colorbar(im, ax=ax, shrink=0.85, label="IG attribution")
        ax.set_title(f"IG per-sample attributions - {tg} (MLP surrogate)")
        _save(fig, xdir / "ig_per_sample_heatmap_surrogate.png")

        # one example sample: median surrogate error (labeled surrogate)
        k = int(np.argsort(sur_err)[len(sur_err) // 2])
        fig, ax = plt.subplots(figsize=(6.2, 3.6), constrained_layout=True)
        order = np.argsort(np.abs(A[k]))
        colors = ["#2ca02c" if v >= 0 else "#d62728" for v in np.array(A[k])[order]]
        ax.barh(np.array(FEATURES)[order], np.array(A[k])[order], color=colors)
        ax.axvline(0.0, color="k", lw=0.8)
        ax.set_xlabel("IG attribution")
        ax.set_title(f"IG example test sample #{k} - {tg} (MLP surrogate)", fontsize=9)
        _save(fig, xdir / "ig_example_surrogate.png")

        # IG ranks vs SHAP ranks (Spearman, both 5-feature importance vectors)
        if tg in ctx["shap_mean_abs"] and HAVE_SCIPY:
            rho, pval = spearmanr(mean_abs_ig, ctx["shap_mean_abs"][tg])
            spearman_rows.append({"target": tg, "a_star": ctx["a_star_name"][tg],
                                  "spearman_rho_IG_vs_SHAP": float(rho),
                                  "p_value": float(pval)})
            digest["targets"][tg]["IG_vs_SHAP_spearman"] = round(float(rho), 3)
        elif not HAVE_SCIPY:
            spearman_rows.append({"target": tg,
                                  "a_star": ctx["a_star_name"][tg],
                                  "spearman_rho_IG_vs_SHAP": None,
                                  "p_value": None})
    if spearman_rows:
        sdir = RESULTS_DIR / "summary"
        sdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(spearman_rows).to_csv(sdir / "ig_shap_spearman.csv",
                                           index=False, float_format="%.6f")
    print("    Integrated Gradients done (all IG figures are surrogate-based)")


# ---------------------------------------------------------------------------
# Section 9 - adversarial robustness (eps_adv = 1/2/5/10 % of the train range)
# ---------------------------------------------------------------------------
def sec9_adversarial(ctx, digest):
    if not _require_split(ctx):
        return
    n_feat = len(FEATURES)
    X_test = ctx["X_test"]
    X_train = ctx["X_train"]
    tr_min, tr_max = X_train.min(axis=0), X_train.max(axis=0)
    span = tr_max - tr_min
    span = np.where(span <= 0, 1.0, span)
    figs_dir = RESULTS_DIR / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    for tg in TARGETS:
        yte = ctx["Y"][tg][ctx["test_idx"]]
        C = ctx["C"][tg]
        a = ctx["a_star_name"][tg]
        model = ctx["a_star_models"][tg]
        pred_clean = ctx["a_star_pred"][tg]
        adir = RESULTS_DIR / tg / "adversarial"
        adir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(SPLIT_SEED + 11)

        rows = [("clean", 0.0, a,
                 compute_metrics(yte, pred_clean, C, EPS))]
        sur = ctx["surrogate"].get(tg)
        if sur is not None:
            rows.append(("clean", 0.0, "surrogate",
                         compute_metrics(yte, sur["pred"], C, EPS)))

        algos = ALGOS_ORDER if XAI_ALL_MODELS else [a]
        for algo in algos:
            if algo == a:
                continue  # a* rows are computed above
            m_al = _get_model(ctx, tg, algo)
            pc = predict_batched(m_al, X_test)
            rows.append((f"clean_{algo}", 0.0, "a_star",
                         compute_metrics(yte, pc, C, EPS)))

        for eps in ADV_LEVELS:
            b = eps * span
            # (i) random noise within the box, clipped to the training range
            for algo in algos:
                m_al = ctx["a_star_models"][tg] if algo == a else _get_model(ctx, tg, algo)
                pc = (pred_clean if algo == a
                      else predict_batched(m_al, X_test))
                Xr = np.clip(X_test + rng.uniform(-b, b, size=X_test.shape),
                             tr_min, tr_max)
                rows.append((f"random_noise_{algo}", 100.0 * eps, algo,
                             compute_metrics(yte, predict_batched(m_al, Xr), C, EPS)))
                # (ii) gradient-free worst case: 50 random sign-corner
                #      perturbations per sample, keep the largest prediction change
                signs = rng.choice([-1.0, 1.0], size=(len(X_test), ADV_N_CORNER, n_feat))
                Xc = np.clip(
                    (X_test[:, None, :] + signs * b[None, None, :]).reshape(-1, n_feat),
                    tr_min, tr_max)
                cand = predict_batched(m_al, Xc).reshape(len(X_test), ADV_N_CORNER)
                pick = np.argmax(np.abs(cand - pc[:, None]), axis=1)
                Xadv = Xc[np.arange(len(X_test)) * ADV_N_CORNER + pick]
                rows.append((f"corner_worst_{algo}", 100.0 * eps, algo,
                             compute_metrics(yte, predict_batched(m_al, Xadv), C, EPS)))
            # (iii) gradient attack (FGSM/PGD) on the MLP surrogate; also
            #       evaluated as a transfer attack on a*
            if sur is not None:
                import torch  # sec8 succeeded, so torch is available
                mlp, device = sur["mlp"], sur["device"]
                x_mean, x_std = sur["x_mean"], sur["x_std"]
                ym, ys = sur["y_mean"], sur["y_std"]
                Xte_s = sur["Xte_s"]
                b_s = torch.tensor(eps * span / x_std, dtype=torch.float32, device=device)
                lo_s = torch.tensor((tr_min - x_mean) / x_std, dtype=torch.float32,
                                    device=device)
                hi_s = torch.tensor((tr_max - x_mean) / x_std, dtype=torch.float32,
                                    device=device)
                x0 = torch.tensor(Xte_s, dtype=torch.float32, device=device)
                y0 = torch.tensor(((yte - ym) / ys).astype(np.float32),
                                  device=device)
                for name, steps in (("fgsm", 1), ("pgd", ADV_PGD_STEPS)):
                    x = x0.clone()
                    alpha = b_s if steps == 1 else b_s / 4.0
                    for _ in range(steps):
                        x.requires_grad_(True)
                        out = mlp(x).squeeze(-1)
                        loss = torch.mean((out - y0) ** 2)  # untargeted: maximize error
                        g = torch.autograd.grad(loss, x)[0]
                        x = (x + alpha * torch.sign(g)).detach()
                        x = torch.max(torch.min(x, x0 + b_s), x0 - b_s)
                        x = torch.max(torch.min(x, hi_s), lo_s)
                    pred_sur = mlp(x).cpu().detach().numpy().ravel() * ys + ym
                    rows.append((f"{name}_surrogate", 100.0 * eps, "surrogate",
                                 compute_metrics(yte, pred_sur, C, EPS)))
                    X_orig = x.cpu().numpy() * x_std + x_mean
                    rows.append((f"{name}_transfer", 100.0 * eps, a,
                                 compute_metrics(yte, predict_batched(model, X_orig),
                                                 C, EPS)))
            print(f"    {tg}: eps_adv = {100.0 * eps:.0f}% done "
                  f"({len(rows)} metric rows so far)")

        adv = pd.DataFrame(
            [{"attack": at, "eps_adv_pct": ep, "evaluated_on": ev, **m}
             for at, ep, ev, m in rows])
        adv.to_csv(adir / "adversarial_metrics.csv", index=False, float_format="%.6f")

        # figure: HRL, RMSE, R2 vs eps_adv (a* rows solid; surrogate rows dashed)
        main_attacks = [("random_noise_" + a, "random noise"),
                        ("corner_worst_" + a, "corner worst-case"),
                        ("fgsm_transfer", "FGSM (surrogate grad) -> a*"),
                        ("pgd_transfer", "PGD (surrogate grad) -> a*")]
        sur_attacks = [("fgsm_surrogate", "FGSM on surrogate"),
                       ("pgd_surrogate", "PGD on surrogate")]
        panels = [("HRL", "HRL", True), ("RMSE", "RMSE", False), ("R2", "R2", False)]
        fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4), constrained_layout=True)
        for ax, (col, lab, higher_better) in zip(axes, panels):
            for at, lab2 in main_attacks:
                sub = adv[adv["attack"] == at].sort_values("eps_adv_pct")
                if len(sub):
                    ax.plot(sub["eps_adv_pct"], sub[col], marker="o", ms=4, lw=1.2,
                            label=lab2)
            for at, lab2 in sur_attacks:
                sub = adv[adv["attack"] == at].sort_values("eps_adv_pct")
                if len(sub):
                    ax.plot(sub["eps_adv_pct"], sub[col], marker="s", ms=4, lw=1.2,
                            ls="--", alpha=0.8, label=lab2)
            ax.set_xlabel("eps_adv (% of feature training range)")
            ax.set_ylabel(lab + (" (higher better)" if higher_better else ""))
            ax.grid(alpha=0.3)
        axes[0].set_title(f"Adversarial robustness - {tg} (a* = {a})")
        axes[2].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        _save(fig, figs_dir / f"step4_adversarial_{tg}.png")

        # per-algorithm CSVs/figures when XAI_ALL_MODELS=True
        if XAI_ALL_MODELS:
            for algo in ALGOS_ORDER:
                if algo == a:
                    continue
                sub = adv[adv["attack"].str.endswith("_" + algo) |
                          (adv["attack"] == f"clean_{algo}")]
                if not len(sub):
                    continue
                sub.to_csv(adir / f"adversarial_metrics_{algo}.csv", index=False,
                           float_format="%.6f")
                fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4),
                                         constrained_layout=True)
                for ax, (col, lab, hb) in zip(axes, panels):
                    for at, lab2 in ((f"random_noise_{algo}", "random noise"),
                                     (f"corner_worst_{algo}", "corner worst-case")):
                        s2 = sub[sub["attack"] == at].sort_values("eps_adv_pct")
                        if len(s2):
                            ax.plot(s2["eps_adv_pct"], s2[col], marker="o", ms=4,
                                    lw=1.2, label=lab2)
                    ax.set_xlabel("eps_adv (%)")
                    ax.set_ylabel(lab + (" (higher better)" if hb else ""))
                    ax.grid(alpha=0.3)
                axes[0].set_title(f"Adversarial robustness - {tg} / {algo}")
                axes[2].legend(fontsize=8)
                _save(fig, figs_dir / f"step4_adversarial_{tg}_{algo}.png")

        # digest: HRL drop at the largest eps for the main attacks
        max_eps = 100.0 * max(ADV_LEVELS)
        adv_hrl = {}
        for at, _ in main_attacks:
            sub = adv[(adv["attack"] == at) & (adv["eps_adv_pct"] == max_eps)]
            if len(sub):
                adv_hrl[at] = round(float(sub["HRL"].iloc[0]), 4)
        clean_hrl = round(float(adv[(adv["attack"] == "clean") &
                                    (adv["evaluated_on"] == a)]["HRL"].iloc[0]), 4)
        digest["targets"][tg]["adversarial_HRL"] = {"clean": clean_hrl,
                                                    "at_max_eps": adv_hrl}
    print("    adversarial robustness done "
          "(a* attacks i-ii; FGSM/PGD on the surrogate + transfer to a*)")

# ---------------------------------------------------------------------------
# Section 10 - Excel workbook + README + paste-back summary
# ---------------------------------------------------------------------------
def sec10_wrapup(ctx, digest):
    sdir = RESULTS_DIR / "summary"
    sdir.mkdir(parents=True, exist_ok=True)
    xlsx_path = sdir / "step4_summary_tables.xlsx"

    sheets = []
    if "summary_algorithms" in ctx:
        sheets.append(("Algorithm_Summary", ctx["summary_algorithms"]))
    if "summary_irl_spc" in ctx:
        sheets.append(("IRL_SPC_Summary", ctx["summary_irl_spc"]))
    p = sdir / "calibration_stats.csv"
    if p.exists():
        sheets.append(("Calibration", pd.read_csv(p)))
    adv_parts = []
    for tg in TARGETS:
        p = RESULTS_DIR / tg / "adversarial" / "adversarial_metrics.csv"
        if p.exists():
            d = pd.read_csv(p)
            d.insert(0, "target", tg)
            adv_parts.append(d)
    if adv_parts:
        sheets.append(("Adversarial_a_star", pd.concat(adv_parts, ignore_index=True)))
    p = sdir / "ig_shap_spearman.csv"
    if p.exists():
        sheets.append(("IG_vs_SHAP", pd.read_csv(p)))
    p = sdir / "pearson_correlations.csv"
    if p.exists():
        sheets.append(("Pearson", pd.read_csv(p)))

    if sheets:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            for name, d in sheets:
                d.to_excel(writer, sheet_name=name[:31], index=False)
        print(f"    Excel workbook ({len(sheets)} sheets) -> {xlsx_path}")

    if hasattr(config, "write_results_readme"):
        config.write_results_readme()
        print(f"    results/README.md regenerated (index of every result file)")

    # ---- paste-back summary ------------------------------------------------
    print("\n" + "=" * 70)
    print("PASTE-BACK SUMMARY (copy everything between the two ====== lines)")
    print("=" * 70)
    if "train_idx" in ctx:
        print(f"- Fixed 80/20 split: seed {SPLIT_SEED}, "
              f"{len(ctx['train_idx'])} train / {len(ctx['test_idx'])} test rows "
              "(group-aware)")
    print("- Section status:")
    for name, status in digest["sections"].items():
        print(f"    {name}: {status}")
    for tg in TARGETS:
        d = digest["targets"].get(tg, {})
        a = d.get("a_star", "?")
        fs = d.get("fixed_split", {})
        print(f"- {tg} (a* = {a}):")
        print(f"    fixed-split test: MAE={fs.get('MAE')}, RMSE={fs.get('RMSE')}, "
              f"R2={fs.get('R2')}, HRL={fs.get('HRL')} | agreement: "
              f"{d.get('agreement', '?')}")
        print(f"    SHAP top-3: {d.get('shap_top3', 'n/a')} | "
              f"LIME top-3: {d.get('lime_top3', 'n/a')}")
        print(f"    surrogate fidelity: R2 vs true = {d.get('surrogate_R2_true')}, "
              f"R2 vs a* = {d.get('surrogate_R2_astar')} | IG vs SHAP Spearman = "
              f"{d.get('IG_vs_SHAP_spearman', 'n/a')}")
        advh = d.get("adversarial_HRL")
        if advh:
            print(f"    adversarial HRL (a*): clean = {advh['clean']} | at "
                  f"{100.0 * max(ADV_LEVELS):.0f}% eps: {advh['at_max_eps']}")
    print(f"- XAI_ALL_MODELS: {XAI_ALL_MODELS}")
    print("- Files written: results/summary/(step4_summary_algorithms.csv, "
          "step4_summary_irl_spc.csv, step4_summary_tables.xlsx, calibration_stats.csv, "
          "pearson_correlations.csv, ig_shap_spearman.csv, fixed_split_rows.csv, "
          "fixed_split_info.json); results/figures/(step4_hrl_boxplot_*.png, "
          "step4_hrl_reward_*.png, step4_reward_bars.png, step4_calibration_*.png, "
          "step4_pearson_heatmap.png, step4_adversarial_*.png); "
          "results/<target>/<algorithm>/(step4_pred_vs_actual.png, step4_residuals.png); "
          "results/<target>/xai/(SHAP, LIME, IG surrogate files); "
          "results/<target>/adversarial/adversarial_metrics.csv; results/README.md")
    print("- NEXT: paste this block back to the assistant for the final "
          "cross-step wrap-up of the IRL-SPC project.")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
SECTIONS = [
    ("[1/10] Fixed 80/20 split + fit a*", sec1_split_fit),
    ("[2/10] Performance plots", sec2_performance_plots),
    ("[3/10] Summary tables (CSV)", sec3_summary_tables),
    ("[4/10] Pearson correlation heatmap", sec4_pearson),
    ("[5/10] Calibration curves", sec5_calibration),
    ("[6/10] SHAP explainability", sec6_shap),
    ("[7/10] LIME explainability", sec7_lime),
    ("[8/10] MLP surrogate + Integrated Gradients", sec8_surrogate_ig),
    ("[9/10] Adversarial robustness", sec9_adversarial),
    ("[10/10] Excel workbook + README + summary", sec10_wrapup),
]


def main():
    t0 = time.perf_counter()
    print("=" * 70)
    print("STEP 4 - OUTPUTS: FIGURES, TABLES, CALIBRATION, XAI, ADVERSARIAL")
    print("=" * 70)
    print(f"Seed: {SEED}   split seed: {SPLIT_SEED}   eps: {EPS}")
    print(f"Targets (4): {TARGETS}")
    print(f"Algorithms: {ALGOS_ORDER}")
    print(f"XAI_ALL_MODELS: {XAI_ALL_MODELS}   adversarial eps levels: "
          f"{[f'{100.0 * e:.0f}%' for e in ADV_LEVELS]}")
    if XAI_ALL_MODELS:
        print("\n" + "!" * 70)
        print("WARNING: XAI_ALL_MODELS=True - SHAP (KernelExplainer for SVR/kNN/")
        print("Stacking), LIME and the adversarial tests run for ALL SIX algorithms")
        print("on every target. Expect tens of minutes up to about an hour of")
        print("extra runtime. Set XAI_ALL_MODELS=False in config.py to skip.")
        print("!" * 70)
    print(f"Fixed explainability split: {TRAIN_FRAC:.0%} train / "
          f"{1 - TRAIN_FRAC:.0%} test, group-aware, seed {SPLIT_SEED}")

    ctx = build_context()
    digest = {"sections": {}, "targets": defaultdict(dict)}
    print(f"    loaded: {len(ctx['df'])} rows, {len(ctx['mets'])} metric rows, "
          f"a* = {ctx['a_star_name']}")

    for name, fn in SECTIONS:
        print("\n" + "=" * 70)
        print(name)
        print("=" * 70)
        ts = time.perf_counter()
        try:
            fn(ctx, digest)
            digest["sections"][name] = f"OK ({time.perf_counter() - ts:.1f} s)"
        except Exception as e:  # keep going; report honestly at the end
            traceback.print_exc()
            digest["sections"][name] = f"FAILED: {e}"

    print(f"\nTotal step-4 runtime: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
