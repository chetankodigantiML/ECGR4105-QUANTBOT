from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "lines.linewidth": 2,
    "font.size": 10,
})


def decide(prob: np.ndarray, pred: np.ndarray, thr: float, min_ret: float) -> np.ndarray:
    return (prob >= thr) & (pred >= min_ret)


def backtest(test: pd.DataFrame, horizon: int, thr: float, min_ret: float, top_k: int,
             cost_bps: float, market_fwd: pd.Series) -> tuple[pd.DataFrame, dict]:
    dates = np.sort(test["date"].unique())[::horizon]
    rows = []
    for d in dates:
        day = test[test["date"] == d]
        pick = day[decide(day["prob_up"].values, day["pred_ret"].values, thr, min_ret)]
        pick = pick.nlargest(top_k, "pred_ret")
        n = len(pick)
        strat = (pick["fwd_ret"].mean() * n / top_k - cost_bps / 1e4 * n / top_k) if n else 0.0
        rows.append({"date": d, "n_picks": n, "strategy": strat,
                     "equal_weight": day["fwd_ret"].mean(),
                     "spy": market_fwd.get(pd.Timestamp(d), np.nan),
                     "hit_rate": (pick["fwd_ret"] > 0).mean() if n else np.nan})
    bt = pd.DataFrame(rows).set_index("date")
    ppy = 252 / horizon
    stats = {}
    for col in ("strategy", "equal_weight", "spy"):
        r = bt[col].fillna(0)
        eq = (1 + r).cumprod()
        years = len(r) / ppy
        stats[col] = {
            "total_return": eq.iloc[-1] - 1,
            "cagr": eq.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan,
            "sharpe": r.mean() / r.std() * np.sqrt(ppy) if r.std() > 0 else np.nan,
            "max_drawdown": (eq / eq.cummax() - 1).min(),
        }
        bt[f"{col}_equity"] = eq
    stats["strategy"]["avg_positions"] = bt["n_picks"].mean()
    stats["strategy"]["pick_hit_rate"] = bt["hit_rate"].mean()
    stats["strategy"]["periods_invested"] = float((bt["n_picks"] > 0).mean())
    s, m = bt["strategy"].fillna(0), bt["spy"].fillna(0)
    stats["strategy"]["beta_vs_spy"] = float(np.cov(s, m)[0, 1] / np.var(m, ddof=1)) if m.var() > 0 else np.nan
    return bt, stats


def plot_learning_curves(clf, reg, path):
    ec, er = clf.evals_result(), reg.evals_result()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, ev, metric, title, best in (
        (axes[0], ec, "logloss", "Classifier: binary cross-entropy", clf.best_iteration),
        (axes[1], er, "rmse", "Regressor: RMSE", reg.best_iteration),
    ):
        ax.plot(ev["validation_0"][metric], color=C1, label="training")
        ax.plot(ev["validation_1"][metric], color=C2, label="validation")
        ax.axvline(best, color=INK2, lw=1, ls="--")
        ax.annotate("early-stopping point", (best, ax.get_ylim()[1]), xytext=(4, -12),
                    textcoords="offset points", color=INK2, fontsize=8)
        ax.set(title=title, xlabel="boosting round (trees)", ylabel=metric)
        ax.legend()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(y, yhat, path, title):
    cm = confusion_matrix(y, yhat)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}\n({v / cm.sum():.1%})", ha="center", va="center",
                color="white" if v > cm.max() * 0.6 else INK, fontsize=9)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["down", "up"], yticklabels=["down", "up"],
           xlabel="predicted", ylabel="actual", title=title)
    fig.savefig(path)
    plt.close(fig)


def plot_threshold_curve(curve, thr, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for col, c in (("precision", C1), ("recall", C2), ("coverage", C3)):
        ax.plot(curve["threshold"], curve[col], color=c, label=col)
    ax.axvline(thr, color=INK2, lw=1, ls="--")
    ax.annotate(f"chosen = {thr:.3f}", (thr, 0.95), xytext=(4, 0), textcoords="offset points", color=INK2, fontsize=8)
    ax.set(title="Validation set: precision / recall vs. P(up) threshold", xlabel="threshold", ylim=(0, 1),
           xlim=(curve["threshold"].min(), curve["threshold"].max()))
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.85))
    fig.savefig(path)
    plt.close(fig)


def plot_importance(model, features, path, title, top=20):
    imp = pd.Series(model.get_booster().get_score(importance_type="gain")).reindex(features).fillna(0)
    imp = (imp / imp.sum()).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.barh(imp.index, imp.values, color=C1, height=0.7)
    ax.set(title=title, xlabel="share of total gain")
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def plot_deciles(pred, actual, path, title):
    q = pd.qcut(pd.Series(pred).rank(method="first"), 10, labels=range(1, 11))
    m = pd.Series(actual).groupby(q, observed=True).mean() * 100
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(m.index.astype(int), m.values, color=[C2 if v < 0 else C1 for v in m.values], width=0.7)
    ax.axhline(0, color=INK2, lw=1)
    ax.set(title=title, xlabel="predicted-return decile (1 = lowest, 10 = highest)",
           ylabel="mean actual forward return (%)", xticks=range(1, 11))
    fig.savefig(path)
    plt.close(fig)


def plot_equity(bt, path, title):
    fig, ax = plt.subplots(figsize=(9, 4))
    for col, c, lab in (("strategy_equity", C1, "QuantBot (XGB clf + reg)"),
                        ("equal_weight_equity", C3, "Equal-weight universe"),
                        ("spy_equity", C2, "SPY")):
        ax.plot(bt.index, bt[col], color=c, label=lab)
        ax.annotate(f"{bt[col].iloc[-1]:.2f}x", (bt.index[-1], bt[col].iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", color=INK, fontsize=8, va="center")
    ax.set(title=title, ylabel="growth of $1")
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def plot_capacity(grid_df, path):
    g = grid_df.groupby("max_depth")[["train_auc", "val_auc"]].mean()
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(g.index, g["train_auc"], marker="o", ms=8, color=C1, label="training AUC")
    ax.plot(g.index, g["val_auc"], marker="o", ms=8, color=C2, label="validation AUC")
    ax.set(title="Generalization gap vs. tree depth", xlabel="max_depth", ylabel="AUC (mean over grid)",
           xticks=list(g.index))
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


def plot_walk_forward(wf, path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(wf))
    ax.bar(x - 0.18, wf["auc"], width=0.36, color=C1, label="classifier AUC")
    ax.bar(x + 0.18, wf["accuracy"], width=0.36, color=C3, label="classifier accuracy")
    ax.axhline(0.5, color=INK2, lw=1, ls="--")
    ax.set(xticks=x, xticklabels=wf["test_period"], title="Walk-forward cross-validation (expanding window)",
           ylim=(0.4, 0.65))
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)
