from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, log_loss, mean_squared_error,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, LinearSVR

from .features import FEATURES

log = logging.getLogger(__name__)


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def describe(self) -> str:
        def d(x):
            return f"{x['date'].min().date()} -> {x['date'].max().date()} ({len(x):,} rows)"
        return f"train {d(self.train)}\nval   {d(self.val)}\ntest  {d(self.test)}"


def chrono_split(df: pd.DataFrame, train_frac: float, val_frac: float, gap: int) -> Split:
    dates = np.sort(df["date"].unique())
    n = len(dates)
    t_end = int(n * train_frac)
    v_end = int(n * (train_frac + val_frac))
    train_d = dates[:t_end - gap]
    val_d = dates[t_end:v_end - gap]
    test_d = dates[v_end:]
    return Split(df[df["date"].isin(train_d)], df[df["date"].isin(val_d)], df[df["date"].isin(test_d)])


def walk_forward_folds(df: pd.DataFrame, n_folds: int, gap: int, min_train_frac: float = 0.4):
    dates = np.sort(df["date"].unique())
    n = len(dates)
    start = int(n * min_train_frac)
    edges = np.linspace(start, n, n_folds + 1).astype(int)
    for k in range(n_folds):
        tr = dates[:edges[k] - gap]
        te = dates[edges[k]:edges[k + 1]]
        yield df[df["date"].isin(tr)], df[df["date"].isin(te)]


def clf_metrics(y, p, thr: float = 0.5) -> dict:
    yhat = (p >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "logloss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "pos_rate_pred": float(yhat.mean()),
        "base_rate": float(np.mean(y)),
    }


def reg_metrics(y, yhat) -> dict:
    y, yhat = np.asarray(y), np.asarray(yhat)
    rmse = float(np.sqrt(mean_squared_error(y, yhat)))
    rmse0 = float(np.sqrt(np.mean(y ** 2)))
    return {
        "rmse": rmse,
        "rmse_zero": rmse0,
        "r2_vs_zero": 1 - rmse ** 2 / rmse0 ** 2,
        "ic_spearman": float(spearmanr(y, yhat).correlation),
        "dir_acc": float(np.mean(np.sign(y) == np.sign(yhat))),
    }


def run_baselines(split: Split, seed: int = 42) -> pd.DataFrame:
    Xtr, Xva, Xte = (s[FEATURES].values for s in (split.train, split.val, split.test))
    ytr_c, yva_c, yte_c = (s["label_up"].values for s in (split.train, split.val, split.test))
    ytr_r, yva_r, yte_r = (s["target_ret"].values for s in (split.train, split.val, split.test))
    rows = []

    logreg = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    logreg.fit(Xtr, ytr_c)
    for name, X, y in (("val", Xva, yva_c), ("test", Xte, yte_c)):
        rows.append({"model": "Logistic regression (L2)", "task": "classification", "set": name,
                     **clf_metrics(y, logreg.predict_proba(X)[:, 1])})

    svm = make_pipeline(StandardScaler(), LinearSVC(C=0.01, max_iter=5000, random_state=seed))
    svm.fit(Xtr, ytr_c)
    for name, X, y in (("val", Xva, yva_c), ("test", Xte, yte_c)):
        score = svm.decision_function(X)
        p = 1 / (1 + np.exp(-score))
        m = clf_metrics(y, p)
        m["logloss"] = np.nan
        rows.append({"model": "Linear SVM", "task": "classification", "set": name, **m})

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(Xtr, ytr_r)
    for name, X, y in (("val", Xva, yva_r), ("test", Xte, yte_r)):
        rows.append({"model": "Ridge regression (L2)", "task": "regression", "set": name,
                     **reg_metrics(y, ridge.predict(X))})

    svr = make_pipeline(StandardScaler(), LinearSVR(C=0.01, epsilon=0.0, max_iter=5000, random_state=seed))
    svr.fit(Xtr, ytr_r)
    for name, X, y in (("val", Xva, yva_r), ("test", Xte, yte_r)):
        rows.append({"model": "Linear SVR", "task": "regression", "set": name,
                     **reg_metrics(y, svr.predict(X))})
    return pd.DataFrame(rows)


BASE_CLF = dict(objective="binary:logistic", eval_metric=["auc", "logloss"], tree_method="hist",
                n_estimators=1500, early_stopping_rounds=75, n_jobs=-1)
BASE_REG = dict(objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
                n_estimators=1500, early_stopping_rounds=75, n_jobs=-1)

GRID = {
    "max_depth": [2, 4, 6],
    "learning_rate": [0.02, 0.05],
    "reg_lambda": [1.0, 20.0],
    "reg_alpha": [0.0, 1.0],
    "min_child_weight": [50],
    "subsample": [0.7],
    "colsample_bytree": [0.7],
}


def _grid(grid: dict):
    keys = list(grid)
    for vals in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, vals))


def tune_classifier(split: Split, grid: dict = GRID, seed: int = 42):
    Xtr, ytr = split.train[FEATURES], split.train["label_up"]
    Xva, yva = split.val[FEATURES], split.val["label_up"]
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    results, best = [], None
    for params in _grid(grid):
        m = xgb.XGBClassifier(**BASE_CLF, **params, scale_pos_weight=spw, random_state=seed)
        m.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
        p_tr, p_va = m.predict_proba(Xtr)[:, 1], m.predict_proba(Xva)[:, 1]
        row = {**params, "best_iteration": m.best_iteration,
               "train_auc": roc_auc_score(ytr, p_tr), "val_auc": roc_auc_score(yva, p_va),
               "train_logloss": log_loss(ytr, p_tr), "val_logloss": log_loss(yva, p_va)}
        results.append(row)
        log.info("clf %s -> val_auc=%.4f iters=%d", params, row["val_auc"], m.best_iteration)
        if best is None or row["val_auc"] > best[0]["val_auc"]:
            best = (row, m)
    return best[1], best[0], pd.DataFrame(results), spw


def tune_regressor(split: Split, grid: dict = GRID, seed: int = 42):
    Xtr, ytr = split.train[FEATURES], split.train["target_ret"]
    Xva, yva = split.val[FEATURES], split.val["target_ret"]
    results, best = [], None
    for params in _grid(grid):
        m = xgb.XGBRegressor(**BASE_REG, **params, random_state=seed)
        m.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
        pv = m.predict(Xva)
        row = {**params, "best_iteration": m.best_iteration,
               "train_rmse": float(np.sqrt(mean_squared_error(ytr, m.predict(Xtr)))),
               "val_rmse": float(np.sqrt(mean_squared_error(yva, pv))),
               "val_ic": float(spearmanr(yva, pv).correlation)}
        results.append(row)
        log.info("reg %s -> val_ic=%.4f iters=%d", params, row["val_ic"], m.best_iteration)
        if best is None or row["val_ic"] > best[0]["val_ic"]:
            best = (row, m)
    return best[1], best[0], pd.DataFrame(results)


def tune_threshold(y, p, coverage: float = 0.20) -> tuple[float, pd.DataFrame]:
    rows = []
    for thr in np.round(np.arange(0.45, 0.6001, 0.005), 3):
        yhat = (p >= thr).astype(int)
        rows.append({"threshold": thr,
                     "precision": precision_score(y, yhat, zero_division=0) if yhat.any() else np.nan,
                     "recall": recall_score(y, yhat, zero_division=0),
                     "f1": f1_score(y, yhat, zero_division=0), "coverage": yhat.mean()})
    curve = pd.DataFrame(rows)
    thr = float(np.quantile(p, 1 - coverage))
    return thr, curve


class SeedEnsemble:

    def __init__(self, models: list):
        self.models = models

    @classmethod
    def fit(cls, kind: str, params: dict, n_estimators: int, X, y, n_seeds: int, spw: float = 1.0):
        base = BASE_CLF if kind == "clf" else BASE_REG
        base = {k: v for k, v in base.items() if k not in ("n_estimators", "early_stopping_rounds")}
        models = []
        for seed in range(n_seeds):
            if kind == "clf":
                m = xgb.XGBClassifier(**base, **params, n_estimators=n_estimators, scale_pos_weight=spw, random_state=seed)
            else:
                m = xgb.XGBRegressor(**base, **params, n_estimators=n_estimators, random_state=seed)
            models.append(m.fit(X, y))
        return cls(models)

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)

    def save(self, prefix):
        for i, m in enumerate(self.models):
            m.save_model(f"{prefix}_{i}.json")

    @classmethod
    def load(cls, prefix, kind: str, n: int):
        models = []
        for i in range(n):
            m = xgb.XGBClassifier() if kind == "clf" else xgb.XGBRegressor()
            m.load_model(f"{prefix}_{i}.json")
            models.append(m)
        return cls(models)


def strip_es(params: dict) -> dict:
    return {k: v for k, v in params.items() if k not in ("best_iteration",) and not k.startswith(("train_", "val_"))}


def refit_full(df: pd.DataFrame, clf_params: dict, reg_params: dict, n_clf: int, n_reg: int,
               spw: float, n_seeds: int):
    clf = SeedEnsemble.fit("clf", clf_params, int(n_clf * 1.15) + 1, df[FEATURES], df["label_up"], n_seeds, spw)
    reg = SeedEnsemble.fit("reg", reg_params, int(n_reg * 1.15) + 1, df[FEATURES], df["target_ret"], n_seeds)
    return clf, reg
