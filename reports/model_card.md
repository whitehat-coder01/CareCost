# CareCost Model Card | Team 4

## Purpose and data
Educational prototype for predicting yearly claim amount (₹ thousands) and probability of hospitalisation. Intended for demonstration, exploration and voluntary human-led wellness outreach; not for automated pricing, eligibility, care denial or clinical decisions.
Only the organizer train (4,000 labeled rows; 15 predictors), test (1,500 unlabeled rows), and sample submission schema were used. ID and both target columns are excluded as inputs. No duplicate IDs or training rows. BMI missing in 175 training rows (4.375%); 479 positives (11.975%). Claims right-skewed (skewness 6.18). Extreme claims retained.

## Model and validation
Regression: equal-weight average of Lasso and ElasticNet on log1p claims with fold-local smearing correction.
Classification: equal-weight average of early-stopped XGBoost, engineered logistic regression and plain logistic regression. Probability outputs, not class labels, feed leaderboard.
Preprocessing: deterministic feature engineering + learned median/mode imputers, one-hot encoding with unknown categories ignored, z-score scaling. Preprocessors fit on each training fold separately; XGBoost internal validation preprocessing fits only inner training. Development: 3,200 rows, five stratified folds; holdout: 800 rows, fixed seed 42. Hyperparameter and ensemble selection uses development OOF data. Final trained models refit all 4,000 rows. Model selection can make CV estimates optimistic; holdout is separate although descriptive EDA used full labeled training. Independent external validation is still needed.

| Holdout metric | Value |
|---|---:|
| RMSE (₹k) | 48.644 |
| MAE (₹k) | 21.637 |
| R² | 0.6870 |
| ROC-AUC | 0.7406 |
| Gini | 0.4813 |
| Combined score | 58.41 |
| OOF combined score | 59.31 |
| Brier score | 0.0952 |

Final fold mean ± std: regression 0.678 ± 0.115; classification 0.746 ± 0.020. OOF aggregate R² differs from fold-average R² due to pooled versus per-fold variance. Neither local score is an official leaderboard score.

## Outreach threshold
Chosen on development OOF probabilities to maximize precision subject to ≥70% recall. Threshold 0.1080; development recall 70.8%; holdout recall 62.5%, precision 23.3%, accuracy 70.8%, F1 0.339. Confusion matrix [[506, 198], [36, 60]]. Prioritize voluntary support rather than alerting or denying services; false negatives and false positives remain material. Default 0.5 model comparison metrics are separate from selected-threshold metrics.

## Fairness, robustness and limitations
Holdout subgroup analysis is in subgroup_metrics.csv. Sex F (n=415, 49 positive) recall 69.4%, M (n=385, 47 positive) recall 55.3%; age ≤30 (14 positive) recall 7.1% vs age >50 (48 positive) 81.2%. These differences signal monitoring needs, not a finding of causality or a completed fairness certification. Regional sample sizes vary; small group estimates are noisy.
Age, sex, location, occupation, income and other factors may act as protected characteristics or proxies. Do not use this prototype to make real eligibility, coverage or pricing decisions; investigate subgroup calibration, compare feature-exclusion models and seek authorized actuarial, legal and ethics review for deployment. Claim catastrophes are hard to predict; group-level estimates cannot reliably estimate individual outcomes. Dataset provenance, population shift, temporal coverage and real-world calibration are unknown. Predictions are statistical estimates rather than clinical advice.

## Stretch goal and demo
Illustrative markup premium = predicted annual claims × (1 + 20%). For fixed demo profile (52 years, BMI 33, two chronic conditions; other defaults are in app), smoker claim ₹644.1k, risk 64.4%; same-profile non-smoker claim ₹168.5k, risk 32.4%. Changing the feature is a model-based scenario, not a causal smoking-cessation intervention estimate. The margin is chosen for illustration only.

## Artifacts
CareCost_Complete.ipynb (executed), carecost.py, study.py, requirements.txt, streamlit_app.py, models/carecost_models.joblib, model_comparison.csv, tuning_results.csv, subgroup_metrics.csv, metrics.json, plots, and submission.csv. Reproduction instructions in README.md.
