from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd

from quantbot import evaluate as ev
from quantbot.config import FIG_DIR, MARKET_TICKER, MODEL_DIR, REPORT_DIR, SETTINGS, UNIVERSE
from quantbot.data import load_bars, resolve_source
from quantbot.features import FEATURES, build_features, labelled_rows
from quantbot.models import (GRID, SeedEnsemble, chrono_split, clf_metrics, refit_full, reg_metrics, run_baselines,
                             strip_es, tune_classifier, tune_regressor, tune_threshold, walk_forward_folds)

log = logging.getLogger("train")


def fmt_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                        for v in r.values) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["auto", "alpaca", "yfinance"], default=None)
    ap.add_argument("--horizon", type=int, default=SETTINGS.horizon)
    ap.add_argument("--target", choices=["excess", "raw"], default=SETTINGS.target)
    ap.add_argument("--quick", action="store_true", help="tiny grid for a smoke test")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    t0 = time.time()
    h = args.horizon
    source = resolve_source(args.source)

    bars = load_bars(UNIVERSE + [MARKET_TICKER], source=source, use_cache=not args.no_cache)
    market = bars[bars["symbol"] == MARKET_TICKER]
    stocks = bars[bars["symbol"] != MARKET_TICKER]
    log.info("Bars: %s rows, %d symbols, %s -> %s (source=%s)", f"{len(stocks):,}", stocks["symbol"].nunique(),
             stocks["date"].min().date(), stocks["date"].max().date(), source)

    feat = build_features(stocks, market, horizon=h, up_threshold=SETTINGS.up_threshold, target=args.target)
    df = labelled_rows(feat)
    log.info("Labelled rows: %s  |  up-rate %.3f", f"{len(df):,}", df["label_up"].mean())
    mkt = market.set_index("date")["close"]
    market_fwd = mkt.shift(-h) / mkt - 1

    split = chrono_split(df, SETTINGS.train_frac, SETTINGS.val_frac, gap=h)
    log.info("Split:\n%s", split.describe())

    log.info("Training baselines ...")
    base = run_baselines(split, seed=SETTINGS.seed)

    grid = GRID if not args.quick else {**GRID, "max_depth": [2, 4], "reg_lambda": [20.0], "reg_alpha": [0.0],
                                        "learning_rate": [0.05]}
    log.info("Tuning XGB classifier ...")
    clf, clf_best, clf_grid, spw = tune_classifier(split, grid, SETTINGS.seed)
    log.info("Tuning XGB regressor ...")
    reg, reg_best, reg_grid = tune_regressor(split, grid, SETTINGS.seed)
    clf_single, reg_single = clf, reg
    cp, rp = strip_es(clf_best), strip_es(reg_best)
    n_clf, n_reg = clf_best["best_iteration"] + 1, reg_best["best_iteration"] + 1

    log.info("Training %d-seed ensembles ...", SETTINGS.n_seeds)
    clf = SeedEnsemble.fit("clf", cp, n_clf, split.train[FEATURES], split.train["label_up"], SETTINGS.n_seeds, spw)
    reg = SeedEnsemble.fit("reg", rp, n_reg, split.train[FEATURES], split.train["target_ret"], SETTINGS.n_seeds)

    p_val = clf.predict_proba(split.val[FEATURES])[:, 1]
    thr, curve = tune_threshold(split.val["label_up"].values, p_val, SETTINGS.signal_coverage)
    log.info("Chosen P(up) threshold: %.4f", thr)

    test = split.test.copy()
    test["prob_up"] = clf.predict_proba(test[FEATURES])[:, 1]
    test["pred_ret"] = reg.predict(test[FEATURES])
    val = split.val.copy()
    val["prob_up"], val["pred_ret"] = p_val, reg.predict(val[FEATURES])

    xgb_rows = []
    for name, d in (("val", val), ("test", test)):
        xgb_rows.append({"model": "XGBoost classifier", "task": "classification", "set": name,
                         **clf_metrics(d["label_up"].values, d["prob_up"].values, 0.5)})
        xgb_rows.append({"model": f"XGBoost classifier @thr={thr:.4f}", "task": "classification", "set": name,
                         **clf_metrics(d["label_up"].values, d["prob_up"].values, thr)})
        xgb_rows.append({"model": "XGBoost regressor", "task": "regression", "set": name,
                         **reg_metrics(d["target_ret"].values, d["pred_ret"].values)})
    allm = pd.concat([base, pd.DataFrame(xgb_rows)], ignore_index=True)
    allm.to_csv(REPORT_DIR / "metrics_all_models.csv", index=False)

    both = ev.decide(test["prob_up"].values, test["pred_ret"].values, thr, SETTINGS.min_pred_return)
    combined = {
        "signals": int(both.sum()), "share_of_rows": float(both.mean()),
        "precision_up": float(test.loc[both, "label_up"].mean()) if both.any() else np.nan,
        "mean_target_ret_signals": float(test.loc[both, "target_ret"].mean()) if both.any() else np.nan,
        "mean_target_ret_all": float(test["target_ret"].mean()),
        "mean_fwd_ret_signals": float(test.loc[both, "fwd_ret"].mean()) if both.any() else np.nan,
        "mean_fwd_ret_all": float(test["fwd_ret"].mean()),
        "base_rate_up": float(test["label_up"].mean()),
    }

    bt, bt_stats = ev.backtest(test, h, thr, SETTINGS.min_pred_return, SETTINGS.top_k, SETTINGS.cost_bps, market_fwd)
    bt.to_csv(REPORT_DIR / "backtest_test_period.csv")

    log.info("Walk-forward CV ...")
    from scipy.stats import spearmanr
    wf_rows = []
    for k, (tr, te) in enumerate(walk_forward_folds(df, n_folds=5, gap=h)):
        c = SeedEnsemble.fit("clf", cp, n_clf, tr[FEATURES], tr["label_up"], SETTINGS.n_seeds, spw)
        r = SeedEnsemble.fit("reg", rp, n_reg, tr[FEATURES], tr["target_ret"], SETTINGS.n_seeds)
        pc, pr = c.predict_proba(te[FEATURES])[:, 1], r.predict(te[FEATURES])
        m = clf_metrics(te["label_up"].values, pc)
        sig = ev.decide(pc, pr, thr, SETTINGS.min_pred_return)
        wf_rows.append({"fold": k + 1,
                        "test_period": f"{te['date'].min():%Y-%m}..{te['date'].max():%Y-%m}",
                        "train_rows": len(tr), "test_rows": len(te),
                        "accuracy": m["accuracy"], "auc": m["auc"], "f1": m["f1"],
                        "base_rate": m["base_rate"],
                        "reg_ic": float(spearmanr(te["target_ret"], pr).correlation),
                        "combo_signals": int(sig.sum()),
                        "combo_precision": float(te.loc[sig, "label_up"].mean()) if sig.any() else np.nan,
                        "combo_mean_target": float(te.loc[sig, "target_ret"].mean()) if sig.any() else np.nan,
                        "all_mean_target": float(te["target_ret"].mean())})
    wf = pd.DataFrame(wf_rows)
    wf.to_csv(REPORT_DIR / "walk_forward_cv.csv", index=False)

    ev.plot_learning_curves(clf_single, reg_single, FIG_DIR / "learning_curves.png")
    ev.plot_confusion(test["label_up"], (test["prob_up"] >= 0.5).astype(int), FIG_DIR / "confusion_test_050.png",
                      "Test set, threshold 0.50")
    ev.plot_confusion(test["label_up"], (test["prob_up"] >= thr).astype(int), FIG_DIR / "confusion_test_tuned.png",
                      f"Test set, tuned threshold {thr:.4f}")
    ev.plot_threshold_curve(curve, thr, FIG_DIR / "threshold_tuning_val.png")
    ev.plot_importance(clf_single, FEATURES, FIG_DIR / "importance_classifier.png", "XGB classifier - feature importance")
    ev.plot_importance(reg_single, FEATURES, FIG_DIR / "importance_regressor.png", "XGB regressor - feature importance")
    ev.plot_deciles(test["pred_ret"].values, test["target_ret"].values, FIG_DIR / "regressor_deciles_test.png",
                    f"Test set: actual {h}-day {args.target} return by predicted decile")
    ev.plot_equity(bt, FIG_DIR / "backtest_equity_test.png",
                   f"Held-out test period back-test ({h}-day rebalance, {SETTINGS.cost_bps:.0f} bps cost)")
    ev.plot_capacity(clf_grid, FIG_DIR / "capacity_vs_depth.png")
    ev.plot_walk_forward(wf, FIG_DIR / "walk_forward_cv.png")
    clf_grid.to_csv(REPORT_DIR / "grid_classifier.csv", index=False)
    reg_grid.to_csv(REPORT_DIR / "grid_regressor.csv", index=False)

    log.info("Refitting production models on all data ...")
    for old in MODEL_DIR.glob("xgb_*.json"):
        old.unlink()
    pclf, preg = refit_full(df, cp, rp, n_clf, n_reg, spw, SETTINGS.n_seeds)
    pclf.save(MODEL_DIR / "xgb_classifier")
    preg.save(MODEL_DIR / "xgb_regressor")
    meta = {"features": FEATURES, "n_seeds": SETTINGS.n_seeds, "horizon": h, "prob_threshold": thr, "min_pred_return": SETTINGS.min_pred_return,
            "clf_params": cp, "reg_params": rp, "scale_pos_weight": spw, "data_source": source,
            "trained_through": str(df["date"].max().date()), "target": args.target, "universe": sorted(stocks["symbol"].unique())}
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=2))

    show = ["model", "set", "accuracy", "precision", "recall", "f1", "auc", "logloss"]
    clf_tab = allm[allm["task"] == "classification"][show]
    reg_tab = allm[allm["task"] == "regression"][["model", "set", "rmse", "rmse_zero", "ic_spearman", "dir_acc"]]
    bt_tab = pd.DataFrame(bt_stats).T.reset_index().rename(columns={"index": "portfolio"})
    report = f"""# QuantBot - results

Generated by `train.py` in {time.time() - t0:.0f}s. Data source: **{source}**. Horizon: **{h} trading days**.
Target: **{args.target}** ({"stock return minus SPY return" if args.target == "excess" else "absolute stock return"} over the horizon).
Universe: {stocks['symbol'].nunique()} large-cap stocks, {len(df):,} labelled stock-days.

## Data split (chronological, {h}-day embargo between sets)
```
{split.describe()}
```
Up-rate (base rate) - train {split.train['label_up'].mean():.3f}, val {split.val['label_up'].mean():.3f}, test {split.test['label_up'].mean():.3f}.
`scale_pos_weight` = {spw:.3f}.

## Selected XGBoost hyper-parameters (grid search on validation)
Classifier (best val AUC {clf_best['val_auc']:.4f}, {clf_best['best_iteration'] + 1} trees):
`{json.dumps(cp)}`

Regressor (best val IC {reg_best['val_ic']:.4f}, {reg_best['best_iteration'] + 1} trees):
`{json.dumps(rp)}`

Final models are {SETTINGS.n_seeds}-seed ensembles (averaged predictions) with these hyper-parameters.

P(up) threshold set on validation (flags the top {SETTINGS.signal_coverage:.0%} most confident rows): **{thr:.4f}**

## Classification (label: {h}-day {args.target} return > {SETTINGS.up_threshold})
{fmt_table(clf_tab)}

## Regression (target: {h}-day {args.target} return)
`rmse_zero` = RMSE of always predicting 0. `ic_spearman` = rank correlation of prediction vs. outcome.
{fmt_table(reg_tab)}

## Combined decision rule on the test set
Buy signal = P(up) >= {thr:.4f} AND predicted return >= {SETTINGS.min_pred_return:.3%}.
```
{json.dumps(combined, indent=2)}
```

## Back-test on the held-out test period
Top-{SETTINGS.top_k} picks each {h}-day period, equal weight, {SETTINGS.cost_bps:.0f} bps cost per position.
P&L uses raw (absolute) returns. Compare against the equal-weight universe, not only SPY: a strategy that simply
holds high-beta stocks will beat SPY in a rising market without any skill (`beta_vs_spy` shows this).
{fmt_table(bt_tab)}

## Walk-forward cross-validation (expanding window)
Each fold retrains with the selected hyper-parameters on all data before the fold and tests on the next block.
`combo_*` = the combined buy rule (classifier AND regressor) applied in that fold.
{fmt_table(wf)}

## Figures
![learning curves](figures/learning_curves.png)
![capacity](figures/capacity_vs_depth.png)
![threshold](figures/threshold_tuning_val.png)
![confusion 0.5](figures/confusion_test_050.png) ![confusion tuned](figures/confusion_test_tuned.png)
![importance clf](figures/importance_classifier.png) ![importance reg](figures/importance_regressor.png)
![deciles](figures/regressor_deciles_test.png)
![equity](figures/backtest_equity_test.png)
![walk-forward](figures/walk_forward_cv.png)
"""
    (REPORT_DIR / "results.md").write_text(report)
    log.info("Done in %.0fs. Report: %s", time.time() - t0, REPORT_DIR / "results.md")
    print(report.split("## Figures")[0])


if __name__ == "__main__":
    main()
