# Stage 5 — AdaBoost & XGBoost (both targets)

## Actual executed evidence
- [Standalone Python source](stage5_boosting.py) — explicit ParameterGrid, held-out folds, inner early stopping and refit.
- [Full execution log](reports/stage5_execution.log)
- [All 16 candidate configurations](reports/stage5_cv_grid.csv)
- [All 80 fold-level results](reports/stage5_fold_results.csv)
- [Selected configurations and holdout metrics](reports/stage5_best_models.csv)
- [Original notebook](CareCost_Complete.ipynb), section 5; [original implementation](study.py) and [preprocessing](carecost.py).

| Family | Target | Best depth | Learning rate | 5-fold mean ± SD | Selected rounds on development | Historical holdout |
|---|---|---:|---:|---:|---:|---:|
| AdaBoost | Claim (R²) | 2 | 0.30 | 0.3649 ± 0.1391 | 16 | 0.4245 |
| XGBoost | Claim (R²) | 3 | 0.05 | 0.6257 ± 0.1215 | 99 | 0.6506 |
| AdaBoost | Hospitalisation (AUC) | 1 | 0.30 | 0.7310 ± 0.0169 | 48 | 0.7263 |
| XGBoost | Hospitalisation (AUC) | 3 | 0.05 | 0.7414 ± 0.0134 | 89 | 0.7311 |

These are results of the new explicit staged-stopping experiment. The original AdaBoost notebook used an estimator-count grid instead, so its results differ. The original XGBoost results are reproduced. None of these experiments replaces the submitted final ensemble.

![Early-stopping curves](plots/stage5_early_stopping.png)

## Method and visible code
- 4,000 organizer training rows. 3,200 development rows; historical 800-row holdout. Five stratified development folds shared by both targets.
- Four candidates per family/target (two depths × two learning rates). CV selection uses mean outer-fold R² for regression and ROC-AUC for classification.
- The stopping split is 15% of the current outer training fold; classification is stratified. Imputation, feature engineering and encoding are fitted only on the inner training split during stopping.
- AdaBoost: scikit-learn lacks a native validation early-stopping callback. Fit a capped sequence (150 estimators); monitor staged predictions, stop scanning after 20 rounds without improvement, select the best round and refit with that count. This is post-fit validation-based early iteration selection, not a claim of interrupting estimator fitting.
- XGBoost: native early stopping (25-round patience, 600 rounds cap), RMSE or log loss. Refit on the outer training rows with the best round count.
- No hidden test labels or public leaderboard scores are used. These diagnostics use an already studied holdout, not an untouched final test. CV best-candidate scores are subject to selection optimism.

### Exact code patterns, from stage5_boosting.py
```python
# CV grid
for params in grid:
    for k, (a,b) in enumerate(folds,1):
        pp, m, rounds, history, metric = fit_boost(
            family, task, Xd.iloc[a], yd.iloc[a], params)
        value = score(task, yd.iloc[b],
                      predict(task, m, pp.transform(Xd.iloc[b])))
```

```python
# AdaBoost: select iteration from staged validation scores
stages = model.staged_predict(zb) if task == "reg" else (
    p[:, 1] for p in model.staged_predict_proba(zb))
for i, p in enumerate(stages, 1):
    value = score(task, y.iloc[b], np.maximum(p, 0) if task == "reg" else p)
    history.append(float(value))
    if value > best + 1e-6:
        best, best_round = value, i
    if i - best_round >= 20:
        break
```

```python
# XGBoost native early stopping
model = cls(**options, n_estimators=600, early_stopping_rounds=25)
model.fit(za, y.iloc[a], eval_set=[(zb, y.iloc[b])], verbose=False)
best_round = int(model.best_iteration + 1)
# Common refit on the training portion only
outer_prep = prep().fit(X)
refit = make(best_round).fit(outer_prep.transform(X), y)
```

## Copy-paste Stage 5 proof (after pushing the files)
Executed AdaBoostRegressor, AdaBoostClassifier, XGBRegressor and XGBClassifier for both CareCost targets. The dedicated stage5_boosting.py script runs 16 grid candidates and 80 five-fold validation fits; preprocessing and inner stopping splits are training-only. AdaBoost uses staged validation scores with patience 20 and refits the selected iteration; XGBoost uses native early_stopping_rounds=25 and refits selected rounds. Selected CV mean ± SD: AdaBoost claim R² 0.3649±0.1391, XGBoost claim R² 0.6257±0.1215, AdaBoost hospitalisation AUC 0.7310±0.0169, XGBoost hospitalisation AUC 0.7414±0.0134. See STAGE5_BOOSTING_PROOF.md, stage5_boosting.py, reports/stage5_cv_grid.csv, reports/stage5_fold_results.csv, reports/stage5_best_models.csv, reports/stage5_execution.log and plots/stage5_early_stopping.png. The original models and leaderboard submission remain unchanged.
