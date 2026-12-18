#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
STEP 3 - IRL-SPC tournament (Algorithm 1), robustness replays, consistency check
and the final evaluation of the selected algorithm a*.

Inputs (produced by Steps 1-2; the tournament itself needs NO refitting):
  results/standalone/all_rounds_metrics.csv    HRL per target x algorithm x round
  results/data_check/modeling_dataset.csv      for the 20 fresh a* runs
  results/data_check/C_constants.json          fixed normalization constants

Per target (Jsc, Voc, FF, PCE):
  1. Algorithm 1, exactly as specified:
       - round 0: rank by HRL_0 (L0), first tournament over ALL K=6 algorithms,
         winner gets reward 1 (others 0) and tops the reward list;
       - rounds t = 1..Tmax: rank by HRL_t; if the reward leader is in the top 3
         the candidate set is the top 3, else top 2 + reward leader; k=2 knockout
         tournament on the candidate set (winner = higher HRL; ties -> fixed
         algorithm order); winner's reward +1;
       - a* = highest final reward (ties -> higher final HRL, then fixed order).
       A per-round log and the cumulative reward trajectory are saved.
  2. Robustness on the saved HRL table (no refitting):
       - faithful replay: 200 seeded tournaments (seed shuffles the bracket);
       - SUPPLEMENTARY: 200 bootstrap resamples over the saved rounds.
  3. Consistency check vs the standalone ranking (mean HRL over rounds),
     including the Spearman rank correlation of the two orderings.
  4. Final evaluation of a*: 20 brand-new group-aware 5-fold CV rounds with
     seeds never used in Step 2; mean +/- std of all metrics and HRL.

Run:  python step3_irl_spc.py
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

try:
    from scipy.stats import spearmanr
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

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

SEED           = int(_cfg("SEED", "RANDOM_SEED", "GLOBAL_SEED", default=2026))
EPS            = float(_cfg("EPS", "EPS_MAPE", "MAPE_EPS", default=1e-8))
FEATURES       = list(_cfg("FEATURES", default=[
                   "PVK thickness", "ETL thickness", "HTL thickness",
                   "PVK/ETL Defect", "PVK/HTL Defect"]))
TARGETS        = list(_cfg("TARGETS", default=["Jsc", "Voc", "FF", "PCE"]))
RESULTS_DIR    = Path(_cfg("RESULTS_DIR", default="results"))
N_REPLAY_SEEDS = int(_cfg("N_REPLAY_SEEDS", default=200))
N_FINAL_RUNS   = int(_cfg("N_FINAL_RUNS", default=20))
STACK_CV_SEED  = int(_cfg("STACK_CV_SEED", default=SEED))

N_SPLITS = 5
ALGOS_ORDER = ["Ridge", "SVR", "RandomForest", "XGBoost", "kNN", "Stacking"]  # fixed tie-break order

# ---------------------------------------------------------------------------
# Fixed hyperparameters - IDENTICAL to step 2 (no tuning)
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
    """Fresh, unfitted model/pipeline for the given algorithm name (same as step 2)."""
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
    """Shuffled, row-count-balanced GROUP assignment (identical to step 2):
    every duplicate feature configuration stays inside ONE fold."""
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


# ---------------------------------------------------------------------------
# Algorithm 1 (IRL-SPC tournament)
# ---------------------------------------------------------------------------
def match_winner(a, b, hrl_map):
    """Higher HRL wins; exact tie -> earlier position in the fixed order."""
    if hrl_map[a] > hrl_map[b]:
        return a
    if hrl_map[b] > hrl_map[a]:
        return b
    return a if ALGOS_ORDER.index(a) < ALGOS_ORDER.index(b) else b


def knockout(cands, hrl_map, rng=None):
    """k=2 knockout tournament over the candidate set. If rng is given the
    bracket is shuffled first (seeded replays). Because every match is won by
    the higher-HRL candidate, the tournament winner always equals the
    highest-HRL member of the candidate set."""
    cands = list(cands)
    if rng is not None:
        cands = [cands[i] for i in rng.permutation(len(cands))]
    while len(cands) > 1:
        nxt = []
        for i in range(0, len(cands) - 1, 2):
            nxt.append(match_winner(cands[i], cands[i + 1], hrl_map))
        if len(cands) % 2 == 1:
            nxt.append(cands[-1])  # bye to the next stage
        cands = nxt
    return cands[0]


def run_algorithm1(hrl_table, bracket_rng=None):
    """Exact Algorithm 1 on a saved HRL table.
    hrl_table: DataFrame, index = round t (sorted), columns = ALGOS_ORDER.
    Returns dict with per-round log, reward history, final rewards, a*,
    final ranking and final-round HRL."""
    algos = list(hrl_table.columns)
    rewards = {a: 0 for a in algos}
    log, hist = [], []
    final_hrl = {a: float(hrl_table.iloc[-1][a]) for a in algos}
    for i, (t, row) in enumerate(hrl_table.iterrows()):
        hrl_t = {a: float(row[a]) for a in algos}
        ranking = sorted(algos, key=lambda a: (-hrl_t[a], algos.index(a)))
        if i == 0:
            cand_label, cands = "ALL_6", list(ranking)
            winner = knockout(cands, hrl_t, bracket_rng)
            rewards = {a: 0 for a in algos}
            rewards[winner] = 1
        else:
            leader = max(algos, key=lambda a: (rewards[a], hrl_t[a]))
            top3 = ranking[:3]
            if leader in top3:
                cand_label, cands = "top3", top3
            else:
                cand_label, cands = "top2+leader", ranking[:2] + [leader]
            winner = knockout(cands, hrl_t, bracket_rng)
            rewards[winner] += 1
        leader_after = max(algos, key=lambda a: (rewards[a], hrl_t[a]))
        log.append({"round": int(t), "ranking_t": " > ".join(ranking),
                    "candidate_mode": cand_label,
                    "candidate_set": " | ".join(cands),
                    "winner": winner, "winner_HRL_t": hrl_t[winner],
                    "reward_leader_after": leader_after,
                    "rewards_after": " ".join(f"{a}={rewards[a]}" for a in algos)})
        hist.append({"round": int(t), **{a: rewards[a] for a in algos}})
    a_star = max(algos, key=lambda a: (rewards[a], final_hrl[a]))
    final_ranking = sorted(algos, key=lambda a: (-rewards[a], -final_hrl[a], algos.index(a)))
    return {"log": log, "history": hist, "rewards": rewards, "a_star": a_star,
            "final_ranking": final_ranking, "final_hrl": final_hrl}


def main():
    t_start = time.perf_counter()
    print("=" * 70)
    print("STEP 3 - IRL-SPC TOURNAMENT (ALGORITHM 1), REPLAYS, CONSISTENCY, a* EVALUATION")
    print("=" * 70)
    print(f"Seed: {SEED}   eps: {EPS}   replay seeds: {N_REPLAY_SEEDS}   "
          f"final runs per target: {N_FINAL_RUNS}")
    print(f"Targets (4): {TARGETS}")
    print(f"Fixed tie-break order: {' > '.join(ALGOS_ORDER)}")

    # [1/7] load inputs ---------------------------------------------------------
    print("\n[1/7] Loading inputs from steps 1-2 ...")
    mets_path = RESULTS_DIR / "standalone" / "all_rounds_metrics.csv"
    if not mets_path.exists():
        sys.exit(f"Missing {mets_path} - run step2_standalone.py first.")
    mets = pd.read_csv(mets_path)
    for col in ("target", "algorithm", "round", "HRL"):
        if col not in mets.columns:
            sys.exit(f"Column '{col}' missing in {mets_path}")
    if set(mets["algorithm"].unique()) != set(ALGOS_ORDER):
        sys.exit(f"Algorithm names in {mets_path} do not match {ALGOS_ORDER}")
    tmax_saved = int(mets["round"].max())
    n_rounds = tmax_saved + 1
    print(f"    {mets_path}")
    print(f"    saved rounds: t = 0..{tmax_saved} ({n_rounds} rounds) -> Tmax = {tmax_saved}")

    data_path = RESULTS_DIR / "data_check" / "modeling_dataset.csv"
    if not data_path.exists():
        sys.exit(f"Missing {data_path} - run step1_data_check.py first.")
    df = pd.read_csv(data_path)
    missing_cols = [c for c in FEATURES + TARGETS if c not in df.columns]
    if missing_cols:
        sys.exit(f"Columns missing in modeling_dataset.csv: {missing_cols}")
    n = len(df)
    X = df[FEATURES].to_numpy(dtype=float)
    Y = {tg: df[tg].to_numpy(dtype=float) for tg in TARGETS}
    key = df[FEATURES].round(10)
    groups = pd.factorize(key.apply(tuple, axis=1))[0]
    for tg in TARGETS:
        if float(np.min(Y[tg])) <= 0:
            sys.exit(f"eps gate FAILED for {tg} - rerun step1_data_check.py.")
    c_path = RESULTS_DIR / "data_check" / "C_constants.json"
    if not c_path.exists():
        sys.exit(f"Missing {c_path} - run step1_data_check.py first.")
    with open(c_path, "r", encoding="utf-8") as f:
        CONSTS = json.load(f)
    print(f"    modeling dataset: {n} rows; groups: {int(np.unique(groups).shape[0])}; "
          f"eps gate PASSED")

    irl_dir = RESULTS_DIR / "irl_spc"
    irl_dir.mkdir(parents=True, exist_ok=True)

    # [2/7] Algorithm 1 per target -------------------------------------------------
    print("\n[2/7] Running Algorithm 1 (IRL-SPC tournament) on the saved HRL table ...")
    tour = {}
    for tg in TARGETS:
        piv = mets[mets["target"] == tg].pivot(index="round", columns="algorithm",
                                               values="HRL")
        miss = [a for a in ALGOS_ORDER if a not in piv.columns]
        if miss:
            sys.exit(f"Target {tg}: algorithms missing from the table: {miss}")
        piv = piv[ALGOS_ORDER].sort_index()
        if piv.isna().any().any():
            sys.exit(f"Target {tg}: missing HRL values in the saved table.")
        res = run_algorithm1(piv)
        tour[tg] = res
        out_dir = RESULTS_DIR / tg / "irl_spc"
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(res["log"]).to_csv(out_dir / "tournament_log.csv", index=False,
                                        float_format="%.6f")
        pd.DataFrame(res["history"]).to_csv(out_dir / "reward_trajectory.csv", index=False)
        summary_json = {"target": tg, "rounds_used": n_rounds, "tmax": tmax_saved,
                        "a_star": res["a_star"],
                        "final_rewards": {a: int(res["rewards"][a]) for a in ALGOS_ORDER},
                        "final_HRL": {a: float(res["final_hrl"][a]) for a in ALGOS_ORDER},
                        "final_ranking_by_reward": res["final_ranking"]}
        with open(out_dir / "tournament_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_json, f, indent=2)
        lg = res["log"]
        print(f"    --- {tg} ---")
        for j, entry in enumerate(lg):
            is_last = (j == len(lg) - 1)
            if j <= 1 or is_last or (entry["round"] % 10 == 0 and not is_last):
                print(f"      t={entry['round']:3d} [{entry['candidate_mode']:11s}] "
                      f"cands: {entry['candidate_set']} -> winner {entry['winner']} "
                      f"| rewards: {entry['rewards_after']}")
        print(f"      >>> {tg}: a* = {res['a_star']} | final rewards: "
              + ", ".join(f"{a}={res['rewards'][a]}" for a in ALGOS_ORDER))

    # [3/7] robustness replays on the saved HRL table -------------------------------
    print(f"\n[3/7] Robustness replays on the saved HRL table ({N_REPLAY_SEEDS} each) ...")
    print("    NOTE: every tournament match is won by the higher-HRL candidate, so the")
    print("    faithful seeded replay is deterministic by construction - it certifies")
    print("    that the selection is 100% reproducible. The SUPPLEMENTARY bootstrap")
    print("    replay resamples the saved rounds with replacement and re-runs")
    print("    Algorithm 1 on each resampled table (stability under evaluation noise).")
    replay_freq, boot_freq = {}, {}
    for tg in TARGETS:
        piv = mets[mets["target"] == tg].pivot(index="round", columns="algorithm",
                                               values="HRL")[ALGOS_ORDER].sort_index()
        out_dir = RESULTS_DIR / tg / "irl_spc"

        freq = {a: 0 for a in ALGOS_ORDER}
        rows = []
        for s in range(N_REPLAY_SEEDS):
            rng = np.random.default_rng(SEED + 500000 + s)
            res = run_algorithm1(piv, bracket_rng=rng)
            freq[res["a_star"]] += 1
            rows.append({"replay_id": s, "rng_seed": SEED + 500000 + s,
                         "a_star": res["a_star"]})
        pd.DataFrame(rows).to_csv(out_dir / "replay_seeds.csv", index=False)
        freq_df = pd.DataFrame({"algorithm": ALGOS_ORDER,
                                "count": [freq[a] for a in ALGOS_ORDER]})
        freq_df["frequency"] = freq_df["count"] / N_REPLAY_SEEDS
        freq_df.to_csv(out_dir / "replay_seeds_frequency.csv", index=False)

        bfreq = {a: 0 for a in ALGOS_ORDER}
        brows = []
        for b in range(N_REPLAY_SEEDS):
            rng = np.random.default_rng(SEED + 900000 + b)
            idx = rng.integers(0, len(piv), size=len(piv))
            boot = piv.iloc[idx].reset_index(drop=True)
            res = run_algorithm1(boot)
            bfreq[res["a_star"]] += 1
            brows.append({"boot_id": b, "a_star": res["a_star"]})
        pd.DataFrame(brows).to_csv(out_dir / "replay_bootstrap.csv", index=False)
        bfreq_df = pd.DataFrame({"algorithm": ALGOS_ORDER,
                                 "count": [bfreq[a] for a in ALGOS_ORDER]})
        bfreq_df["frequency"] = bfreq_df["count"] / N_REPLAY_SEEDS
        bfreq_df.to_csv(out_dir / "replay_bootstrap_frequency.csv", index=False)

        replay_freq[tg] = freq
        boot_freq[tg] = bfreq
        top_s = max(ALGOS_ORDER, key=lambda a: freq[a])
        top_b = max(ALGOS_ORDER, key=lambda a: bfreq[a])
        print(f"    {tg}: seeded replay -> {top_s} {freq[top_s]}/{N_REPLAY_SEEDS} "
              f"| bootstrap -> {top_b} {bfreq[top_b]}/{N_REPLAY_SEEDS}")

    # [4/7] consistency check vs standalone ranking ----------------------------------
    print("\n[4/7] Consistency check: IRL-SPC a* vs standalone mean-HRL ranking ...")
    mean_hrl = mets.groupby(["target", "algorithm"])["HRL"].mean()
    cons_rows = []
    for tg in TARGETS:
        res = tour[tg]
        a_star = res["a_star"]
        standalone_ranking = sorted(
            ALGOS_ORDER, key=lambda a: (-float(mean_hrl[(tg, a)]), ALGOS_ORDER.index(a)))
        standalone_winner = standalone_ranking[0]
        consistent = (a_star == standalone_winner)
        rank_t = {a: i + 1 for i, a in enumerate(res["final_ranking"])}
        rank_s = {a: i + 1 for i, a in enumerate(standalone_ranking)}
        v_t = [rank_t[a] for a in ALGOS_ORDER]
        v_s = [rank_s[a] for a in ALGOS_ORDER]
        if HAVE_SCIPY:
            rho, pval = spearmanr(v_t, v_s)
            rho, pval = float(rho), float(pval)
        else:
            rho, pval = float(np.corrcoef(v_t, v_s)[0, 1]), None
        cons_rows.append({"target": tg, "a_star": a_star,
                          "standalone_winner": standalone_winner,
                          "consistent": bool(consistent),
                          "spearman_rho": rho, "spearman_p": pval,
                          "tournament_final_ranking": " > ".join(res["final_ranking"]),
                          "standalone_ranking": " > ".join(standalone_ranking)})
        verdict = "CONSISTENT" if consistent else "DIFFERENT"
        print(f"    {tg}: a* = {a_star} | standalone winner = {standalone_winner} "
              f"-> {verdict} | Spearman rho = {rho:.3f}")
    cons_df = pd.DataFrame(cons_rows)
    cons_df.to_csv(irl_dir / "consistency_check.csv", index=False)
    n_consistent = int(cons_df["consistent"].sum())
    print(f"    Overall: {n_consistent}/{len(TARGETS)} targets CONSISTENT")

    # [5/7] final evaluation of a* with brand-new seeds -------------------------------
    print(f"\n[5/7] Final evaluation of a*: {N_FINAL_RUNS} fresh group-aware 5-fold runs "
          f"per target (seeds {SEED + 10000}..{SEED + 10000 + N_FINAL_RUNS - 1}, "
          f"never used in step 2) ...")
    final_summary = {}
    for tg in TARGETS:
        a_star = tour[tg]["a_star"]
        y = Y[tg]
        rows = []
        for i in range(N_FINAL_RUNS):
            seed = SEED + 10000 + i
            rng = np.random.default_rng(seed)
            folds = make_group_folds(groups, N_SPLITS, rng)
            model = build_model(a_star)
            oof = np.empty(n, dtype=float)
            fit_s = pred_s = 0.0
            for te in folds:
                tr = np.setdiff1d(np.arange(n), te)
                t0 = time.perf_counter()
                model.fit(X[tr], y[tr])
                fit_s += time.perf_counter() - t0
                t0 = time.perf_counter()
                oof[te] = model.predict(X[te])
                pred_s += time.perf_counter() - t0
            m = compute_metrics(y, oof, CONSTS[tg], EPS)
            rows.append({"target": tg, "run": i, "seed": seed, **m,
                         "train_time_s": fit_s, "predict_time_s": pred_s})
            print(f"      {tg} | run {i + 1:2d}/{N_FINAL_RUNS} | HRL = {m['HRL']:.4f} "
                  f"| MAE = {m['MAE']:.4f} | R2 = {m['R2']:.4f}")
        fdf = pd.DataFrame(rows)
        out_dir = RESULTS_DIR / tg / "irl_spc"
        fdf.to_csv(out_dir / "a_star_final_evaluation.csv", index=False,
                   float_format="%.6f")
        agg = fdf[["MAE", "RMSE", "R2", "MAPE", "MAE_n", "RMSE_n", "R2_n", "MAPE_n", "HRL"]]
        mean, std = agg.mean(), agg.std(ddof=1)
        summary_json = {"target": tg, "a_star": a_star, "n_runs": N_FINAL_RUNS,
                        "seeds": f"{SEED + 10000}..{SEED + 10000 + N_FINAL_RUNS - 1}"}
        for k in agg.columns:
            summary_json[k + "_mean"] = float(mean[k])
            summary_json[k + "_std"] = float(std[k])
        with open(out_dir / "a_star_final_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_json, f, indent=2)
        final_summary[tg] = summary_json
        print(f"      >>> {tg} / {a_star} over {N_FINAL_RUNS} fresh runs: "
              f"HRL = {mean['HRL']:.4f} +/- {std['HRL']:.4f} | "
              f"MAE = {mean['MAE']:.4f} +/- {std['MAE']:.4f} | "
              f"RMSE = {mean['RMSE']:.4f} | R2 = {mean['R2']:.4f} | "
              f"MAPE% = {mean['MAPE']:.3f}")

    # [6/7] report + README --------------------------------------------------------------
    rep = []
    rep.append("=" * 70)
    rep.append("STEP 3 REPORT - IRL-SPC (ALGORITHM 1), ROBUSTNESS, CONSISTENCY, a*")
    rep.append("=" * 70)
    rep.append(f"Tournament input : HRL table saved by step 2 "
               f"({n_rounds} rounds, t = 0..{tmax_saved}); no refitting")
    rep.append(f"Tie-break rules  : HRL tie -> fixed order {' > '.join(ALGOS_ORDER)}; "
               f"reward tie -> higher current HRL")
    rep.append("Interpretation    : final reward of an algorithm = number of tournaments "
               "it won (round 0 over all 6 algorithms + one per round t=1..Tmax)")
    rep.append("")
    for tg in TARGETS:
        res = tour[tg]
        cs = cons_df[cons_df["target"] == tg].iloc[0]
        fj = final_summary[tg]
        p = cs["spearman_p"]
        p_str = "" if p is None or (isinstance(p, float) and math.isnan(p)) \
            else f" (p = {p:.2e})"
        rep.append("-" * 70)
        rep.append(f"Target {tg}")
        rep.append(f"  a* (IRL-SPC)                 : {res['a_star']}")
        rep.append(f"  final rewards (wins)         : "
                   + ", ".join(f"{a}={res['rewards'][a]}" for a in ALGOS_ORDER))
        rep.append(f"  final ranking (by reward)    : " + " > ".join(res["final_ranking"]))
        rep.append(f"  standalone winner (mean HRL) : {cs['standalone_winner']}")
        rep.append(f"  consistency                  : "
                   f"{'CONSISTENT' if cs['consistent'] else 'DIFFERENT'}")
        rep.append(f"  Spearman rho (rankings)      : {cs['spearman_rho']:.4f}{p_str}")
        rep.append(f"  seeded replay a* frequency   : "
                   + ", ".join(f"{a}={replay_freq[tg][a]}/{N_REPLAY_SEEDS}"
                               for a in ALGOS_ORDER if replay_freq[tg][a] > 0))
        rep.append(f"  bootstrap a* frequency (suppl): "
                   + ", ".join(f"{a}={boot_freq[tg][a]}/{N_REPLAY_SEEDS}"
                               for a in ALGOS_ORDER if boot_freq[tg][a] > 0))
        rep.append(f"  a* final evaluation          : {N_FINAL_RUNS} fresh 5-fold runs "
                   f"(seeds {SEED + 10000}..{SEED + 10000 + N_FINAL_RUNS - 1})")
        rep.append(f"      HRL  = {fj['HRL_mean']:.4f} +/- {fj['HRL_std']:.4f}")
        rep.append(f"      MAE  = {fj['MAE_mean']:.4f} +/- {fj['MAE_std']:.4f}")
        rep.append(f"      RMSE = {fj['RMSE_mean']:.4f} +/- {fj['RMSE_std']:.4f}")
        rep.append(f"      R2   = {fj['R2_mean']:.4f} +/- {fj['R2_std']:.4f}")
        rep.append(f"      MAPE = {fj['MAPE_mean']:.3f}% +/- {fj['MAPE_std']:.3f}%")
    rep.append("-" * 70)
    rep.append(f"Overall consistency: {n_consistent}/{len(TARGETS)} targets CONSISTENT")
    rep.append("")
    rep.append("Notes:")
    rep.append("  - The faithful seeded replay is deterministic by construction (each match")
    rep.append("    is won by the higher-HRL candidate); it certifies reproducibility.")
    rep.append("  - The bootstrap replay (rounds resampled with replacement) is a")
    rep.append("    supplementary stability check under evaluation noise.")
    rep.append("  - Fresh-run seeds (12026-12045) were never used in step 2 (2026-2076).")
    rep.append("")
    rep.append("Files written by step 3:")
    rep.append("  results/irl_spc/consistency_check.csv, step3_report.txt")
    rep.append("  results/<target>/irl_spc/tournament_log.csv, reward_trajectory.csv,")
    rep.append("      tournament_summary.json, replay_seeds.csv, replay_seeds_frequency.csv,")
    rep.append("      replay_bootstrap.csv, replay_bootstrap_frequency.csv,")
    rep.append("      a_star_final_evaluation.csv, a_star_final_summary.json")
    with open(irl_dir / "step3_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")

    readme_lines = [
        "", "## Step 3 - IRL-SPC tournament (added by step3_irl_spc.py)", "",
        "- results/<target>/irl_spc/tournament_log.csv        : per-round Algorithm 1 log "
        "(ranking, candidate set, winner, rewards)",
        "- results/<target>/irl_spc/reward_trajectory.csv     : cumulative rewards per round "
        "(input for the step-4 reward curves)",
        "- results/<target>/irl_spc/tournament_summary.json   : a*, final rewards, final ranking",
        "- results/<target>/irl_spc/replay_seeds*.csv         : 200-seed faithful replay + frequency",
        "- results/<target>/irl_spc/replay_bootstrap*.csv     : 200 bootstrap replays + frequency (supplementary)",
        "- results/<target>/irl_spc/a_star_final_evaluation.csv / _summary.json : "
        "20 fresh-seed runs of a*",
        "- results/irl_spc/consistency_check.csv              : a* vs standalone winner + Spearman",
        "- results/irl_spc/step3_report.txt                   : human-readable step 3 report",
    ]
    with open(RESULTS_DIR / "README.md", "a", encoding="utf-8") as f:
        f.write("\n".join(readme_lines) + "\n")

    # [7/7] paste-back summary -------------------------------------------------------------
    print("\n[7/7] Done.")
    print("\n" + "=" * 70)
    print("PASTE-BACK SUMMARY (copy everything between the two ====== lines)")
    print("=" * 70)
    print(f"- Tournament input: HRL table from step 2, rounds t = 0..{tmax_saved} "
          f"({n_rounds} rounds); no refitting")
    for tg in TARGETS:
        res = tour[tg]
        cs = cons_df[cons_df["target"] == tg].iloc[0]
        verdict = "CONSISTENT" if bool(cs["consistent"]) else "DIFFERENT"
        nonzero = ", ".join(f"{a}={res['rewards'][a]}" for a in ALGOS_ORDER
                            if res["rewards"][a] > 0) or "none"
        print(f"- {tg}: a* = {res['a_star']} (final rewards: {nonzero}) "
              f"| standalone winner = {cs['standalone_winner']} -> {verdict} "
              f"| Spearman rho = {cs['spearman_rho']:.3f}")
    for tg in TARGETS:
        fr, fb = replay_freq[tg], boot_freq[tg]
        top_s = max(ALGOS_ORDER, key=lambda a: fr[a])
        top_b = max(ALGOS_ORDER, key=lambda a: fb[a])
        print(f"- {tg} replays: seeded a* = {top_s} {fr[top_s]}/{N_REPLAY_SEEDS} "
              f"| bootstrap a* = {top_b} {fb[top_b]}/{N_REPLAY_SEEDS} (supplementary)")
    for tg in TARGETS:
        fj = final_summary[tg]
        print(f"- {tg} a* = {fj['a_star']} over {N_FINAL_RUNS} fresh runs: "
              f"HRL = {fj['HRL_mean']:.4f}+/-{fj['HRL_std']:.4f} | "
              f"MAE = {fj['MAE_mean']:.4f}+/-{fj['MAE_std']:.4f} | "
              f"RMSE = {fj['RMSE_mean']:.4f}+/-{fj['RMSE_std']:.4f} | "
              f"R2 = {fj['R2_mean']:.4f}+/-{fj['R2_std']:.4f} | "
              f"MAPE% = {fj['MAPE_mean']:.3f}+/-{fj['MAPE_std']:.3f}")
    print(f"- Overall consistency: {n_consistent}/{len(TARGETS)} targets CONSISTENT")
    print(f"- Total runtime: {(time.perf_counter() - t_start) / 60:.1f} min")
    print("- Files written: results/irl_spc/(consistency_check.csv, step3_report.txt); "
          "results/<target>/irl_spc/(tournament_log.csv, reward_trajectory.csv, "
          "tournament_summary.json, replay_seeds.csv, replay_seeds_frequency.csv, "
          "replay_bootstrap.csv, replay_bootstrap_frequency.csv, "
          "a_star_final_evaluation.csv, a_star_final_summary.json)")
    print("- NEXT: paste this block back to the assistant to receive Step 4 "
          "(figures, summary tables, SHAP, LIME, IG surrogate, adversarial robustness).")
    print("=" * 70)


if __name__ == "__main__":
    main()