"""Stage 5: explicit cross-validation grid search and training-only early stopping.
Run from repository root: python stage5_boosting.py
Does not read/write submission.csv or use leaderboard feedback.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split, ParameterGrid
from sklearn.metrics import r2_score, roc_auc_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import AdaBoostRegressor, AdaBoostClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from xgboost import XGBRegressor, XGBClassifier
from carecost import prep, TARGETS

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
PLOTS = ROOT / "plots"
SEED = 42

def load_data():
    path = ROOT / "data" / "carecost_train.csv"
    if not path.exists():
        path = ROOT / "data" / "train.csv"
    train = pd.read_csv(path)
    assert len(train) == 4000 and train.id.is_unique
    return train.drop(columns=["id", *TARGETS]), train[TARGETS[0]], train[TARGETS[1]]

def score(task, y, p):
    return r2_score(y, p) if task == "reg" else roc_auc_score(y, p)

def predict(task, m, x):
    return np.maximum(m.predict(x), 0) if task == "reg" else m.predict_proba(x)[:, 1]

def fit_boost(family, task, X, y, params):
    """Inner validation selects boosting rounds; outer fold is never seen.
    AdaBoost has no native validation callback: use staged predictions and
    patience-based selection, then refit with the selected count.
    """
    a, b = train_test_split(np.arange(len(y)), test_size=.15, random_state=SEED,
                            stratify=y if task == "clf" else None)
    inner = prep().fit(X.iloc[a])
    za, zb = inner.transform(X.iloc[a]), inner.transform(X.iloc[b])
    if family == "AdaBoost":
        cls = AdaBoostRegressor if task == "reg" else AdaBoostClassifier
        tree = DecisionTreeRegressor if task == "reg" else DecisionTreeClassifier
        def make(n):
            return cls(estimator=tree(max_depth=params["max_depth"], min_samples_leaf=12,
                                      random_state=SEED), learning_rate=params["learning_rate"],
                       n_estimators=n, random_state=SEED)
        model = make(150).fit(za, y.iloc[a])
        stages = model.staged_predict(zb) if task == "reg" else (
            p[:, 1] for p in model.staged_predict_proba(zb))
        history, best, best_round = [], -np.inf, 1
        for i, p in enumerate(stages, 1):
            value = score(task, y.iloc[b], np.maximum(p, 0) if task == "reg" else p)
            history.append(float(value))
            if value > best + 1e-6:
                best, best_round = value, i
            if i - best_round >= 20:
                break
        metric = "R²" if task == "reg" else "ROC-AUC"
    else:
        cls = XGBRegressor if task == "reg" else XGBClassifier
        options = dict(**params, min_child_weight=5, reg_lambda=10, subsample=.85,
                       colsample_bytree=.85, random_state=SEED, n_jobs=2,
                       eval_metric="rmse" if task == "reg" else "logloss")
        def make(n):
            return cls(**options, n_estimators=n)
        model = cls(**options, n_estimators=600, early_stopping_rounds=25)
        model.fit(za, y.iloc[a], eval_set=[(zb, y.iloc[b])], verbose=False)
        best_round = int(model.best_iteration + 1)
        history = list(next(iter(model.evals_result()["validation_0"].values())))
        metric = options["eval_metric"]
    outer_prep = prep().fit(X)
    refit = make(best_round).fit(outer_prep.transform(X), y)
    return outer_prep, refit, best_round, history, metric

def main():
    REPORTS.mkdir(exist_ok=True); PLOTS.mkdir(exist_ok=True)
    X, yr, yc = load_data()
    dev, hold = train_test_split(np.arange(len(X)), test_size=.2, random_state=SEED, stratify=yc)
    Xd, Xh = X.iloc[dev], X.iloc[hold]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, yc.iloc[dev]))
    rows, fold_rows, results = [], [], []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, (task, y) in enumerate([("reg", yr), ("clf", yc)]):
        yd, yh = y.iloc[dev], y.iloc[hold]
        for col, family in enumerate(["AdaBoost", "XGBoost"]):
            grid = list(ParameterGrid({"max_depth": [1,2] if family == "AdaBoost" else [2,3],
                                       "learning_rate": [.05,.3] if family == "AdaBoost" else [.05,.1]}))
            trials = []
            for params in grid:
                scores, counts = [], []
                for k, (a,b) in enumerate(folds,1):
                    pp, m, rounds, history, metric = fit_boost(family, task, Xd.iloc[a], yd.iloc[a], params)
                    value = score(task, yd.iloc[b], predict(task,m,pp.transform(Xd.iloc[b])))
                    scores.append(value); counts.append(rounds)
                    fold_rows.append(dict(task=task, family=family, **params, fold=k,
                                          score=value, selected_rounds=rounds, monitored_rounds=len(history)))
                rec = dict(task=task,family=family,**params,cv_mean=np.mean(scores),
                           cv_std=np.std(scores),mean_selected_rounds=np.mean(counts))
                rows.append(rec); trials.append((params,rec))
                print(rec,flush=True)
            params, best = max(trials,key=lambda t:t[1]["cv_mean"])
            pp,m,rounds,history,metric = fit_boost(family,task,Xd,yd,params)
            p = predict(task,m,pp.transform(Xh))
            result = dict(**best, selected_rounds=rounds, holdout_score=score(task,yh,p),
                          monitored_rounds=len(history), stopping_metric=metric)
            if task=="reg":
                result.update(holdout_rmse=mean_squared_error(yh,p)**.5,holdout_mae=mean_absolute_error(yh,p))
            results.append(result)
            ax=axes[row,col]; ax.plot(range(1,len(history)+1),history,color="#087e8b")
            ax.axvline(rounds,color="#e06b35",ls="--",label=f"Selected: {rounds}")
            ax.set(title=f"{family} — {'claim' if task=='reg' else 'hospitalisation'}",
                   xlabel="Boosting round",ylabel=metric); ax.legend()
            print("BEST",result,flush=True)
    fig.tight_layout(); fig.savefig(PLOTS/"stage5_early_stopping.png",dpi=160); plt.close(fig)
    pd.DataFrame(rows).to_csv(REPORTS/"stage5_cv_grid.csv",index=False)
    pd.DataFrame(fold_rows).to_csv(REPORTS/"stage5_fold_results.csv",index=False)
    pd.DataFrame(results).to_csv(REPORTS/"stage5_best_models.csv",index=False)
    print("Completed all four model searches; no leaderboard files changed.")

if __name__ == "__main__":
    main()
