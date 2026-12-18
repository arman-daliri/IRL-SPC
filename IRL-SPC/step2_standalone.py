#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
STEP 2 - Standalone evaluation of the 6 regression algorithms (fixed hyperparameters).

For each target (Jsc, Voc, FF, PCE) and each of the 6 algorithms this script runs
t = 0..Tmax independent rounds. One round = one fresh shuffle of a group-aware
5-fold CV (each fold ~80/20; duplicate feature configurations stay inside ONE fold).
All 6 algorithms (and all 4 targets) share the same folds within a round.
Per round and algorithm, the 5 held-out fold predictions are pooled into one
out-of-fold vector; MAE / RMSE / R2 / MAPE, their normalized versions (Step-1 C
constants) and the composite HRL score are computed on it. Train/predict wall
times are recorded. Everything is written to disk after EVERY round, so an
interrupted run keeps all completed rounds.

Run:  python step2_standalone.py
"""

import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    from xgboost import XGBRegressor
except ImportError:
    sys.exit("xgboost is not installed. Run:  pip install xgboost")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

SEED             = int(_cfg("SEED", "RANDOM_SEED", "GLOBAL_SEED", default=2026))
EPS              = float(_cfg("EPS", "EPS_MAPE", "MAPE_EPS", default=1e-8))
FEATURES         = list(_cfg("FEATURES", default=[
                     "PVK thickness", "ETL thickness", "HTL thickness",
                     "PVK/ETL Defect", "PVK/HTL Defect"]))
TARGETS          = list(_cfg("TARGETS", default=["Jsc", "Voc", "FF", "PCE"]))
RESULTS_DIR      = Path(_cfg("RESULTS_DIR", default="results"))
TMAX_CFG         = int(_cfg("TMAX", "Tmax", "T_MAX", default=100))   # rounds t = 0..TMAX
TMAX_FORCE       = _cfg("TMAX_FORCE", default=None)                  # e.g. 50 to force
TMAX_MAX_HOURS   = float(_cfg("TMAX_MAX_HOURS", default=3.0))        # auto-downgrade threshold
STACK_CV_SEED    = int(_cfg("STACK_CV_SEED", default=SEED))          # inner CV seed of Stacking
SAVE_PREDICTIONS = bool(_cfg("SAVE_PREDICTIONS", default=True))      # per-round OOF predictions

N_SPLITS = 5
ALGOS = ["Ridge", "SVR", "RandomForest", "XGBoost", "kNN", "Stacking"]

# ---------------------------------------------------------------------------
# Fixed hyperparameters (NO tuning - change only after we agree on it)
# ---------------------------------------------------------------------------
HYPERPARAMS = {
    "Ridge": {"alpha": 1.0, "feature_scaling": "StandardScaler"},
    "SVR": {"kernel": "rbf", "C": 10.0, "gamma": "scale", "epsilon": 0.1,
            "feature_scaling": "StandardScaler",
            "target_scaling": "StandardScaler (TransformedTargetRegressor)"},
    "RandomForest": {"n_estimators": 500, "max_features": 1.0, "max_depth": None,
                     "min_samples_leaf": 1, "bootstrap": True,
                     "random_state": SEED, "n_jobs": -1},
    "XGBoost": {"objective": "reg:squarederror", "n_estimators": 500,
                "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
                "colsample_bytree": 0.8, "reg_lambda": 1.0,
                "tree_method": "hist", "random_state": SEED, "n_jobs": -1},
    "kNN": {"n_neighbors": 10, "weights": "distance", "p": 2,
            "feature_scaling": "StandardScaler", "n_jobs": -1},
    "Stacking": {"base_estimators": "Ridge + SVR + RandomForest + XGBoost (same hyperparameters)",
                 "meta_estimator": "Ridge(alpha=1.0)",
                 "meta_features": "out-of-fold predictions of the 4 base models",
                 "inner_cv": f"KFold(5, shuffle=True, random_state={STACK_CV_SEED})",
                 "passthrough": False},
}


def build_model(name):
    """Fresh, unfitted model/pipeline for the given algorithm name."""
    if name == "Ridge":
        return Pipeline([("scaler", StandardScaler()),
                         ("model", Ridge(alpha=1.0))])
    if name == "SVR":
        inner = Pipeline([("scaler", StandardScaler()),
                          ("model", SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.1))])
        return TransformedTargetRegressor(regressor=inner, transformer=StandardScaler())
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=500, max_features=1.0, max_depth=None,
                                     min_samples_leaf=1, bootstrap=True,
                                     random_state=SEED, n_jobs=-1)
    if name == "XGBoost":
        return XGBRegressor(objective="reg:squarederror", n_estimators=500,
                            learning_rate=0.05, max_depth=6, subsample=0.8,
                            colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                            random_state=SEED, n_jobs=-1, verbosity=0)
    if name == "kNN":
        return Pipeline([("scaler", StandardScaler()),
                         ("model", KNeighborsRegressor(n_neighbors=10,
                                                       weights="distance", n_jobs=-1))])
    if name == "Stacking":
        return StackingRegressor(
            estimators=[("ridge", build_model("Ridge")),
                        ("svr", build_model("SVR")),
                        ("rf", build_model("RandomForest")),
                        ("xgb", build_model("XGBoost"))],
            final_estimator=Ridge(alpha=1.0),
            cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=STACK_CV_SEED))
    raise ValueError(f"Unknown algorithm: {name}")


def compute_metrics(y_true, y_pred, consts, eps):
    """Raw metrics + normalized versions + HRL on pooled out-of-fold predictions."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    n = y.shape[0]
    mae = float(np.mean(np.abs(y - p)))
    rmse = float(math.sqrt(np.mean((y - p) ** 2)))
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    mape = float(100.0 / n * np.sum(np.abs(y - p) / (np.abs(y) + eps)))
    mae_n = float(math.exp(-mae / consts["C_MAE"]))
    rmse_n = float(math.exp(-rmse / consts["C_RMSE"]))
    r2_n = float(min(1.0, max(0.0, (r2 + 1.0) / 2.0)))
    mape_n = float(math.exp(-mape / consts["C_MAPE"]))
    hrl = (mae_n + rmse_n + r2_n + mape_n) / 4.0
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape,
            "MAE_n": mae_n, "RMSE_n": rmse_n, "R2_n": r2_n, "MAPE_n": mape_n,
            "HRL": hrl}


def make_group_folds(groups, n_splits, rng):
    """Shuffled, row-count-balanced GROUP assignment: every duplicate feature
    configuration stays inside ONE fold; folds get ~equal row counts."""
    uniq, counts = np.unique(groups, return_counts=True)
    order = rng.permutation(uniq.shape[0])
    fold_of_group = np.empty(uniq.shape[0], dtype=int)
    sizes = np.zeros(n_splits, dtype=np.int64)
    for gi in order:
        f = int(np.argmin(sizes))
        fold_of_group[gi] = f
        sizes[f] += counts[gi]
    row_fold = fold_of_group[groups]
    return [np.where(row_fold == f)[0] for f in range(n_splits)]


def _jsonable(v):
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def main():
    t_start = time.perf_counter()
    print("=" * 70)
    print("STEP 2 - STANDALONE EVALUATION OF THE 6 REGRESSION ALGORITHMS")
    print("=" * 70)
    print(f"Seed: {SEED}   eps: {EPS}   folds: {N_SPLITS}   rounds planned: t = 0..{TMAX_CFG}")
    print(f"Tmax force: {TMAX_FORCE}   downgrade threshold: {TMAX_MAX_HOURS} h   "
          f"save predictions: {SAVE_PREDICTIONS}")
    print(f"Features (5): {FEATURES}")
    print(f"Targets  (4): {TARGETS}")
    print(f"Algorithms  : {ALGOS}")

    # [1/8] modeling dataset produced by Step 1 -----------------------------
    print("\n[1/8] Loading the Step-1 modeling dataset ...")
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
    n = len(df)
    X = df[FEATURES].to_numpy(dtype=float)
    Y = {tg: df[tg].to_numpy(dtype=float) for tg in TARGETS}
    row_ids = df["row_id"].to_numpy()
    material_note = "(from step 1)"
    mc_path = RESULTS_DIR / "data_check" / "material_choice.json"
    if mc_path.exists():
        with open(mc_path, "r", encoding="utf-8") as f:
            material_note = f"material {json.load(f).get('chosen_material', '?')} (chosen in step 1)"
    print(f"    {data_path}")
    print(f"    rows: {n}   features: {len(FEATURES)}   targets: {len(TARGETS)}   {material_note}")
    print(f"    row_id range: {int(np.min(row_ids))}..{int(np.max(row_ids))}")

    # [2/8] groups + eps gate ------------------------------------------------
    print("\n[2/8] Group ids (duplicate feature rows) and eps gate ...")
    key = df[FEATURES].round(10)
    group_codes = pd.factorize(key.apply(tuple, axis=1))[0]
    n_groups = int(np.unique(group_codes).shape[0])
    dup_groups = int(pd.Series(group_codes).value_counts().gt(1).sum())
    print(f"    distinct feature configurations (groups): {n_groups} "
          f"(step 1 reported 850); groups containing duplicates: {dup_groups}")
    for tg in TARGETS:
        ymin = float(np.min(Y[tg]))
        if ymin <= 0:
            sys.exit(f"    eps gate FAILED for {tg}: min = {ymin}. Step-1 rule: STOP and report.")
    print("    eps gate PASSED: every target minimum is > 0 (same data as step 1).")

    # [3/8] C constants -------------------------------------------------------
    print("\n[3/8] Loading the Step-1 C constants (fixed for ALL algorithms/rounds) ...")
    c_path = RESULTS_DIR / "data_check" / "C_constants.json"
    if not c_path.exists():
        sys.exit(f"Missing {c_path} - run step1_data_check.py first.")
    with open(c_path, "r", encoding="utf-8") as f:
        CONSTS = json.load(f)
    for tg in TARGETS:
        for k in ("C_MAE", "C_RMSE", "C_MAPE"):
            if k not in CONSTS.get(tg, {}):
                sys.exit(f"C constant {k} missing for target {tg} in {c_path}")
        c = CONSTS[tg]
        print(f"    {tg:4s}: C_MAE={c['C_MAE']:.6g}  C_RMSE={c['C_RMSE']:.6g}  "
              f"C_MAPE={c['C_MAPE']:.6g}")

    # [4/8] hyperparameters ---------------------------------------------------
    standalone_dir = RESULTS_DIR / "standalone"
    standalone_dir.mkdir(parents=True, exist_ok=True)
    print("\n[4/8] Fixed hyperparameters (no tuning):")
    for a in ALGOS:
        pretty = "; ".join(f"{k}={v}" for k, v in HYPERPARAMS[a].items())
        print(f"    {a:13s}: {pretty}")
    hp_rows = [{"algorithm": a, "parameter": k, "value": str(v)}
               for a in ALGOS for k, v in HYPERPARAMS[a].items()]
    pd.DataFrame(hp_rows).to_csv(standalone_dir / "hyperparameters.csv", index=False)
    print(f"    saved -> {standalone_dir / 'hyperparameters.csv'}")

    # [5/8] output plumbing ----------------------------------------------------
    print("\n[5/8] Preparing output files (incremental saving after every round) ...")
    figures_dir = RESULTS_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for tg in TARGETS:
        for a in ALGOS:
            (RESULTS_DIR / tg / a).mkdir(parents=True, exist_ok=True)
    metrics_path = standalone_dir / "all_rounds_metrics.csv"
    pred_paths = {(tg, a): RESULTS_DIR / tg / a / "predictions.csv"
                  for tg in TARGETS for a in ALGOS}
    planned_rounds = int(TMAX_FORCE) + 1 if TMAX_FORCE is not None else TMAX_CFG + 1
    rounds_used = planned_rounds
    downgraded = False
    interrupted = False
    round_wall = []
    print(f"    per round: 6 algorithms x 4 targets x 5 folds = 120 outer fits "
          f"(Stacking additionally runs its inner 5-fold OOF CV)")
    print(f"    rounds planned: {planned_rounds} (t = 0..{planned_rounds - 1})")

    # [6/8] evaluation rounds ---------------------------------------------------
    print("\n[6/8] Running the evaluation rounds ...")
    t_round = 0
    try:
        while t_round < rounds_used:
            rnd_t0 = time.perf_counter()
            rng = np.random.default_rng(SEED + t_round)
            folds = make_group_folds(group_codes, N_SPLITS, rng)
            rows_this_round = []
            for algo in ALGOS:
                for tg in TARGETS:
                    model = build_model(algo)
                    y = Y[tg]
                    oof = np.empty(n, dtype=float)
                    fit_s = 0.0
                    pred_s = 0.0
                    for te in folds:
                        tr = np.setdiff1d(np.arange(n), te)
                        t0 = time.perf_counter()
                        model.fit(X[tr], y[tr])
                        fit_s += time.perf_counter() - t0
                        t0 = time.perf_counter()
                        oof[te] = model.predict(X[te])
                        pred_s += time.perf_counter() - t0
                    m = compute_metrics(y, oof, CONSTS[tg], EPS)
                    rows_this_round.append({"target": tg, "algorithm": algo,
                                            "round": t_round, **m,
                                            "train_time_s": fit_s,
                                            "predict_time_s": pred_s})
                    if SAVE_PREDICTIONS:
                        out = pd.DataFrame({"round": t_round, "row_id": row_ids,
                                            "y_true": y, "y_pred": oof})
                        out.to_csv(pred_paths[(tg, algo)], mode="a",
                                   header=(t_round == 0), index=False,
                                   float_format="%.6f")
            pd.DataFrame(rows_this_round).to_csv(metrics_path, mode="a",
                                                 header=(t_round == 0), index=False,
                                                 float_format="%.6f")
            wall = time.perf_counter() - rnd_t0
            round_wall.append(wall)

            if t_round == 0:
                print(f"    fold sizes (group-aware, balanced): {[len(f) for f in folds]}")
                est_total_s = wall * planned_rounds
                est_h = est_total_s / 3600.0
                print(f"    round 0 wall time: {wall:.1f} s  ->  estimated total for "
                      f"{planned_rounds} rounds: {est_h:.2f} h")
                if TMAX_FORCE is None and est_h > TMAX_MAX_HOURS and planned_rounds > 51:
                    rounds_used = 51  # t = 0..50
                    downgraded = True
                    print(f"    [!] Estimate exceeds {TMAX_MAX_HOURS} h -> Tmax downgraded "
                          f"from {TMAX_CFG} to 50 (total {rounds_used} rounds). "
                          f"Set TMAX_FORCE in config.py to override.")
                decision = {"round0_wall_s": wall, "planned_rounds": planned_rounds,
                            "estimated_total_h": est_h, "rounds_used": rounds_used,
                            "downgraded": downgraded, "TMAX_CFG": TMAX_CFG,
                            "TMAX_FORCE": TMAX_FORCE, "TMAX_MAX_HOURS": TMAX_MAX_HOURS}
                with open(standalone_dir / "runtime_decision.json", "w",
                          encoding="utf-8") as f:
                    json.dump(decision, f, indent=2)

            done = t_round + 1
            mean_s = float(np.mean(round_wall))
            eta_min = mean_s * (rounds_used - done) / 60.0
            print(f"    [round {t_round:3d}/{rounds_used - 1:3d}] done in {wall:6.1f} s | "
                  f"mean {mean_s:6.1f} s | ETA {eta_min:6.1f} min")
            t_round += 1
    except KeyboardInterrupt:
        interrupted = True
        print("\n    [!] Interrupted by user - keeping all completed rounds; "
              "writing summaries ...")

    if not round_wall:
        sys.exit("No completed rounds - nothing to summarize. Re-run step2_standalone.py.")
    total_wall_s = time.perf_counter() - t_start

    # [7/8] summaries and figures ----------------------------------------------
    print("\n[7/8] Writing summaries and figures ...")
    try:
        mets = pd.read_csv(metrics_path)
    except Exception:
        mets = pd.read_csv(metrics_path, engine="python", on_bad_lines="skip")
    n_rounds_done = int(mets["round"].nunique())

    # per-round rank of each algorithm (1 = best HRL in that round)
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
                    predict_time_s_mean=("predict_time_s", "mean"))
               .reset_index())
    mean_rank = (mets.groupby(["target", "algorithm"])["round_rank"].mean()
                 .rename("mean_round_rank").reset_index())
    summary = summary.merge(mean_rank, on=["target", "algorithm"])
    summary.to_csv(standalone_dir / "summary_mean_std.csv", index=False,
                   float_format="%.6f")

    mrt = summary.sort_values(["target", "HRL_mean"], ascending=[True, False]).copy()
    mrt["rank_by_mean_HRL"] = mrt.groupby("target").cumcount() + 1
    mrt_out = mrt[["target", "rank_by_mean_HRL", "algorithm", "HRL_mean", "HRL_std",
                   "mean_round_rank", "MAE_mean", "RMSE_mean", "R2_mean", "MAPE_mean"]]
    mrt_out.to_csv(standalone_dir / "mean_rank_table.csv", index=False,
                   float_format="%.6f")

    # per target x algorithm folder files
    for _, row in summary.iterrows():
        folder = RESULTS_DIR / row["target"] / row["algorithm"]
        with open(folder / "summary.json", "w", encoding="utf-8") as f:
            json.dump({k: _jsonable(v) for k, v in row.items()}, f, indent=2)
    for tg in TARGETS:
        for a in ALGOS:
            sub = mets[(mets["target"] == tg) & (mets["algorithm"] == a)].sort_values("round")
            sub.to_csv(RESULTS_DIR / tg / a / "per_round_metrics.csv", index=False,
                       float_format="%.6f")
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            ax.plot(sub["round"], sub["HRL"], lw=1.0)
            ax.set_xlabel("round t")
            ax.set_ylabel("HRL")
            ax.set_title(f"{tg} - {a}: HRL per round (standalone)")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(RESULTS_DIR / tg / a / "hrl_vs_round.png", dpi=150)
            plt.close(fig)

    # HRL boxplots per target (all 6 algorithms together)
    for tg in TARGETS:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        data = [mets[(mets["target"] == tg) & (mets["algorithm"] == a)]["HRL"].to_numpy()
                for a in ALGOS]
        ax.boxplot(data, showmeans=True)
        ax.set_xticks(range(1, len(ALGOS) + 1))
        ax.set_xticklabels(ALGOS, rotation=20, ha="right")
        ax.set_ylabel("HRL (higher is better)")
        ax.set_title(f"Standalone HRL distribution over rounds - {tg}")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(figures_dir / f"step2_hrl_boxplot_{tg}.png", dpi=150)
        plt.close(fig)

    pd.DataFrame({"round": np.arange(len(round_wall)), "wall_s": round_wall}) \
        .to_csv(standalone_dir / "round_wall_times.csv", index=False, float_format="%.3f")

    decision = {"round0_wall_s": round_wall[0],
                "mean_round_wall_s": float(np.mean(round_wall)),
                "total_wall_s": total_wall_s, "planned_rounds": planned_rounds,
                "rounds_completed": n_rounds_done, "rounds_used": rounds_used,
                "downgraded": downgraded, "interrupted": interrupted,
                "TMAX_CFG": TMAX_CFG, "TMAX_FORCE": TMAX_FORCE,
                "TMAX_MAX_HOURS": TMAX_MAX_HOURS}
    with open(standalone_dir / "runtime_decision.json", "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2)

    winners = {tg: mrt[mrt["target"] == tg].iloc[0]["algorithm"] for tg in TARGETS}

    # [8/8] report + README -------------------------------------------------------
    rep = []
    rep.append("=" * 70)
    rep.append("STEP 2 REPORT - STANDALONE EVALUATION (fixed hyperparameters)")
    rep.append("=" * 70)
    rep.append(f"Modeling dataset : {n} rows, {material_note}, {n_groups} feature groups "
               f"({dup_groups} with duplicates)")
    rep.append(f"Rounds           : {n_rounds_done} completed (t = 0..{n_rounds_done - 1}); "
               f"planned {planned_rounds}; downgraded={downgraded}; interrupted={interrupted}")
    rep.append(f"Runtime          : round 0 = {round_wall[0]:.1f} s; "
               f"mean = {np.mean(round_wall):.1f} s; total = {total_wall_s / 60:.1f} min")
    rep.append(f"Metrics          : pooled out-of-fold predictions per round; "
               f"C constants from step 1; eps = {EPS}")
    rep.append("")
    rep.append("Fixed hyperparameters (no tuning):")
    for a in ALGOS:
        rep.append(f"  {a:13s}: " + "; ".join(f"{k}={v}" for k, v in HYPERPARAMS[a].items()))
    rep.append("")
    for tg in TARGETS:
        rep.append("-" * 70)
        rep.append(f"Target {tg} - standalone ranking by mean HRL over {n_rounds_done} rounds")
        rep.append(f"{'rank':>4}  {'algorithm':13}  {'HRL mean':>9}  {'HRL std':>8}  "
                   f"{'mean rank':>9}  {'MAE':>9}  {'RMSE':>9}  {'R2':>7}  {'MAPE%':>8}")
        for _, r in mrt[mrt["target"] == tg].iterrows():
            rep.append(f"{int(r['rank_by_mean_HRL']):>4}  {r['algorithm']:13}  "
                       f"{r['HRL_mean']:>9.4f}  {r['HRL_std']:>8.4f}  "
                       f"{r['mean_round_rank']:>9.2f}  {r['MAE_mean']:>9.4f}  "
                       f"{r['RMSE_mean']:>9.4f}  {r['R2_mean']:>7.4f}  "
                       f"{r['MAPE_mean']:>8.3f}")
    rep.append("-" * 70)
    rep.append("Standalone winners (highest mean HRL): " +
               ", ".join(f"{tg} -> {winners[tg]}" for tg in TARGETS))
    rep.append("NOTE: agreement between the IRL-SPC winner a* and this standalone ranking "
               "is checked formally in Step 3.")
    rep.append("")
    rep.append("Files written by step 2:")
    rep.append("  results/standalone/all_rounds_metrics.csv   (target x algorithm x round table)")
    rep.append("  results/standalone/summary_mean_std.csv    (mean/std per target x algorithm)")
    rep.append("  results/standalone/mean_rank_table.csv     (per-target ranking by mean HRL)")
    rep.append("  results/standalone/hyperparameters.csv     (fixed hyperparameter table)")
    rep.append("  results/standalone/runtime_decision.json   (timing pre-check + Tmax decision)")
    rep.append("  results/standalone/round_wall_times.csv    (wall time per round)")
    rep.append("  results/standalone/step2_report.txt        (this report)")
    rep.append("  results/<target>/<algorithm>/per_round_metrics.csv")
    if SAVE_PREDICTIONS:
        rep.append("  results/<target>/<algorithm>/predictions.csv   (OOF predictions, every round)")
    rep.append("  results/<target>/<algorithm>/summary.json, hrl_vs_round.png")
    rep.append("  results/figures/step2_hrl_boxplot_<target>.png")
    with open(standalone_dir / "step2_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")

    readme_lines = [
        "", "## Step 2 - standalone evaluation (added by step2_standalone.py)", "",
        "- results/standalone/all_rounds_metrics.csv : per target x algorithm x round "
        "raw/normalized metrics, HRL, train/predict times",
        "- results/standalone/summary_mean_std.csv   : mean/std of all metrics per "
        "target x algorithm + mean round rank",
        "- results/standalone/mean_rank_table.csv    : per-target standalone ranking by mean HRL",
        "- results/standalone/hyperparameters.csv    : fixed hyperparameter table",
        "- results/standalone/runtime_decision.json  : timing pre-check and Tmax decision",
        "- results/standalone/round_wall_times.csv   : wall time of each round",
        "- results/standalone/step2_report.txt       : human-readable step 2 report",
        "- results/<target>/<algorithm>/ : per_round_metrics.csv, predictions.csv, "
        "summary.json, hrl_vs_round.png",
        "- results/figures/step2_hrl_boxplot_<target>.png",
    ]
    with open(RESULTS_DIR / "README.md", "a", encoding="utf-8") as f:
        f.write("\n".join(readme_lines) + "\n")

    print("\n[8/8] Done.")
    print("\n" + "=" * 70)
    print("PASTE-BACK SUMMARY (copy everything between the two ====== lines)")
    print("=" * 70)
    print(f"- Dataset: {n} rows, {material_note}, {n_groups} feature groups, eps gate PASSED")
    print(f"- Rounds completed: {n_rounds_done} (planned {planned_rounds}, "
          f"downgraded={downgraded}, interrupted={interrupted})")
    print(f"- Runtime: round 0 = {round_wall[0]:.1f} s | mean = {np.mean(round_wall):.1f} s | "
          f"total = {total_wall_s / 60:.1f} min")
    for tg in TARGETS:
        parts = []
        for _, r in mrt[mrt["target"] == tg].iterrows():
            parts.append(f"{int(r['rank_by_mean_HRL'])}) {r['algorithm']} "
                         f"HRL={r['HRL_mean']:.4f}+/-{r['HRL_std']:.4f} "
                         f"(mean rank {r['mean_round_rank']:.2f})")
        print(f"- {tg} standalone ranking: " + " | ".join(parts))
    print("- Standalone winners: " + ", ".join(f"{tg} -> {winners[tg]}" for tg in TARGETS))
    print("- Files written: results/standalone/(all_rounds_metrics.csv, summary_mean_std.csv, "
          "mean_rank_table.csv, hyperparameters.csv, runtime_decision.json, "
          "round_wall_times.csv, step2_report.txt); "
          "results/<target>/<algorithm>/(per_round_metrics.csv, summary.json, "
          "predictions.csv, hrl_vs_round.png); results/figures/step2_hrl_boxplot_*.png")
    print("- NEXT: paste this block back to the assistant to receive Step 3 "
          "(IRL-SPC tournament + 200-seed replay + a* final evaluation).")
    print("=" * 70)


if __name__ == "__main__":
    main()