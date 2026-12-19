# CareCost — judge-ready error analysis and feature interpretation

## Protocol
The original V1 model specification was reconstructed from study.py and reports/metrics.json, then fitted solely on the 3,200 development records (seed 42, stratified by hospitalisation). Diagnostics use the 800 historically used holdout records, not organizer test labels. This is a reproduction of a previously studied holdout, not a fresh blind test. The same threshold (0.108021, originally selected from development OOF predictions) is retained. The regression holdout metrics reproduce the original report; the classifier metrics reproduce it to numerical precision. No new leaderboard model was selected.

## Reproduced holdout metrics
- Claim: R² 0.6870, RMSE ₹48.64k, MAE ₹21.64k.
- Hospitalisation: AUC 0.7406, Gini 0.4813, AP 0.3225 vs baseline prevalence 0.1200, Brier score 0.09515.
- Combined local score 58.41; not an official competition score.
- Mean predicted risk 11.17%, observed 12.00%. Calibration plot uses 8 equal-count bins; it is descriptive, not proof of reliable individual risk.
- At threshold 0.1080: 506 TN, 198 FP, 36 FN, 60 TP. Recall 62.5%, precision 23.26%, F1 0.339. AUC evaluates probabilities; threshold is only for illustrative outreach.

## Error analysis
![Holdout error analysis](../plots/judge_error_analysis.png)

The 28 claims above ₹250k account for 74.72% of squared error, with mean actual-minus-predicted bias ₹128.27k. The largest eight claims alone contribute 49.38% of squared error. This explains why R² can fluctuate substantially over a smaller leaderboard split, but does not establish the cause of a specific public-score change. The typical lower-claim bands have much smaller MAE (₹9.06k to ₹16.17k for claims up to ₹100k); large claims are generally underpredicted. Retain legitimate high-cost observations, document uncertainty, and investigate them without discarding or altering hidden labels.

## Model explanations
![Permutation importance](../plots/judge_feature_importance.png)

Each original input is permuted five times on the historical holdout; engineered interactions are recalculated by the trained pipeline. The chart shows the mean change in validation R²/AUC with one standard deviation across permutations. This is not a confidence interval.

- Claim prediction is most dependent on smoking status (R² drop 0.557), BMI (0.462), age (0.325), and chronic conditions (0.126).
- Hospitalisation ranking is most dependent on exercise days (AUC drop 0.049), chronic conditions (0.048), smoking (0.040), and age (0.026).
- Correlated predictors and interactions can share or inflate apparent importance; these results are model reliance, not causal or medical effects. A smoking-status what-if is only a model scenario, not a treatment effect.

## Fairness and error disparities
At the fixed threshold, male and female subgroup recalls are 55.3% (47 positives) and 69.4% (49 positives). The age ≤30 subgroup has recall 7.1% (14 positives), versus 81.3% for age >50 (48 positives). These are small, uncertain subgroup estimates; disparities merit further evaluation and prevent treating this prototype as a validated clinical or insurance decision system. No subgroup-specific threshold was tuned on this holdout. The model is educational, not a medical diagnosis or an underwriting tool.

## Reproduce
Run from the repo root: `python judge_error_analysis.py`. See judge_metrics.json, judge_claim_error_bands.csv, judge_permutation_importance.csv, and judge_subgroup_diagnostics.csv for aggregate outputs. No individual-level predictions or data are included in this update.
