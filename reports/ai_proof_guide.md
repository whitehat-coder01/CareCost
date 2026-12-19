# AI proof guide: CareCost — Team 4

The checker instructions are not available beyond the displayed rubric. Each block below is accurate evidence from the executed notebook. Do not assert that an AI check has passed until the dashboard confirms it. If proof asks for text, paste the relevant block and add the actual GitHub notebook/file URL once uploaded. If it asks for a link only, supply the notebook or section/plot link. If it provides no input field, check how the organizer expects proof to be attached (or share a screenshot with the team/help desk). Do not paste these into the leaderboard CSV uploader.

## 1. EDA & data quality (10%)
Evidence: CareCost_Complete.ipynb section 1; reports/eda_insights.md; plots/01 through 06.
Paste:
We completed and executed EDA using the 4,000 organizer training rows. We plotted missingness, target histograms (raw and log1p), feature distributions, category frequencies, outlier box plots, smoker × BMI groups and a Pearson correlation heatmap. Written insights: (1) BMI has 175 missing values (4.375%); (2) annual_claim_k skewness is 6.18, max ₹1775.9k, mean ₹78.0k, so preserve legitimate catastrophic claims and compare log vs raw; (3) 479/4000 (11.975%) hospitalised, so use stratified CV and AUC/recall; (4) smokers average ₹126.5k vs ₹65.2k for non-smokers; (5) obese smokers average ₹325.8k vs ₹84.9k for obese non-smokers; (6) age correlates 0.416 and chronic conditions 0.377 with claims; (7) no duplicate IDs/rows and exclude ID. See the notebook outputs and plots.

## 2. Features & leak-free pipeline (10%)
Evidence: section 2; carecost.py; section 7.
Paste:
We implement a sklearn Pipeline containing a fold-fitted Features transformer and ColumnTransformer. BMI missing flag, BMI bands, age bands, smoker × obese, age/chronic and smoking interactions are built inside the transformer. Median numeric and mode categorical imputation, StandardScaler, OneHotEncoder(handle_unknown='ignore') fit on training folds only. Drop id, annual_claim_k and hospitalised from X. Hold out 800 records; use the remaining 3200 with five stratified folds, seed 42. Class weights are tested and a wellness threshold selected on OOF probabilities, not test labels. XGBoost uses an inner training-only early-stop split. The sample file is format only.

## 3. Regression family (12%)
Evidence: section 3; reports/model_comparison.csv.
Paste:
Trained plain and engineered linear regression, unregularized degree-2 polynomial regression, polynomial Ridge, Ridge, Lasso and ElasticNet. Compared raw and log1p targets with fold-local smearing correction; all metrics computed back in ₹k. Five-fold R²: plain linear 0.393 ± 0.057, polynomial 0.453 ± 0.119, Ridge raw 0.627 ± 0.116 and log 0.673 ± 0.108, Lasso raw 0.620 ± 0.111 and log 0.677 ± 0.115, ElasticNet raw 0.600 ± 0.090 and log 0.678 ± 0.115. Read standardized Ridge and logistic coefficients (obese_bmi +36.76 on claim scale; alcohol_Regular +0.321 and exercise_days_wk −0.406 on logistic log-odds scale); correlated features and observational associations limit causal interpretation. Plain, engineered and class-weighted logistic regressions were fitted; engineered logistic AUC 0.741 ± 0.025. See executed coefficient tables and all metrics.

## 4. Decision tree, bagging, RF (12%)
Evidence: section 4; plots/07_tree_*, 08_rf_importance_* and 08_bag_importance_*.
Paste:
Trained both DecisionTreeRegressor and Classifier, BaggingRegressor and Classifier, and RandomForestRegressor and Classifier. Depth tuned through 5-fold CV over 3,5,7,unlimited; best regression depth 7, classification depth 3. Top tree splits plotted. Bagging/RF regression OOB R² = 0.556/0.584; classification OOB accuracy = 0.883/0.881 and OOB AUC = 0.719/0.718. Both tasks include feature importance plots, model comparisons and OOB scores.

## 5. Boosting (12%)
Evidence: section 5; reports/tuning_results.csv; plots/09 and 10.
Paste:
AdaBoost and XGBoost trained for both targets. Explicit 5-fold hyperparameter grids selected learning rates and estimator counts/depth. AdaBoost best 30 regression rounds and 80 classification rounds at 0.05 learning rate; standard AdaBoost has no native early stopping, so iteration counts were selected by CV and staged validation performance plotted. XGBoost used internal holdout early stopping (patience 25) within each training fold, refitting with best round count; selected holdout-development fit 99 regression / 89 classification rounds. XGB CV R² 0.626 ± 0.122, AUC 0.741 ± 0.013; learning curves and tuning results attached in repository.

## 6. ANN (10%)
Evidence: section 6; plots/11_mlp_learning_reg.png and 11_mlp_learning_clf.png.
Paste:
Built sklearn MLPRegressor (48,24 ReLU units, standardized regression target) and MLPClassifier (32,16 ReLU units); inputs scaled inside preprocessing, internal validation_fraction=.15, early_stopping=True, patience 15, max_iter=300. Plotted training loss and internal validation score per epoch for each target, five-fold R² 0.635 ± 0.113, AUC 0.689 ± 0.038. RF R² 0.580 ± 0.117, AUC 0.718 ± 0.019; XGB R² 0.626 ± 0.122, AUC 0.741 ± 0.013. ANN was compared, not chosen solely for complexity.

## 7. Model evaluation and selection (12%)
Evidence: section 7; reports/model_comparison.csv, metrics.json, subgroup_metrics.csv; plots/12 and 13.
Paste:
A single table compares each model's CV mean ± std and independent holdout regression RMSE, MAE, R² or classification accuracy, precision, recall, F1, ROC-AUC. Selection uses OOF: equal log ElasticNet/Lasso ensemble and equal XGBoost/engineered logistic/plain logistic ensemble. Local holdout RMSE 48.64k, MAE 21.64k, R² 0.6870, AUC 0.7406, Gini 0.4813, combined 58.41. Threshold 0.1080 picked on OOF for ≥70% recall; holdout recall 62.5%, precision 23.3%, F1 .339. Confusion matrix [[506,198],[36,60]], ROC and residual plots. Final models refit on all 4000 train rows. Test predictions are probabilities and claims, not thresholded labels. Official score still unknown.

## 8. Final model card and prediction app (6%)
Evidence: reports/model_card.md, streamlit_app.py, models/carecost_models.joblib, README.
Paste:
Model card documents organizer data, model choices, independent metrics, limitations, subgroup fairness, intended use and human review. Streamlit loads saved pipelines and returns both target predictions for a profile, wellness threshold, and illustrative premium markup. Tested default profile and smoker toggle. The 52-year-old smoker with BMI 33 and 2 chronic conditions has modeled claim ₹644.1k and risk 64.4%; non-smoker scenario ₹168.5k and 32.4%. Premium comparison uses a 20% markup and states limitations; no causal claim or real pricing.

## Leaderboard checkpoints (16%)
Go to Leaderboard, Choose submission.csv, select the generated submission.csv, click Score it. It has exactly 1500 unique original test IDs and 3 columns; hospitalised is a continuous probability. Record the actual public score. Checkpoint 1 requires a valid submission; checkpoint 2 requires >50; checkpoint 3 requires ≥57.8. Local score is not official. Don't submit the sample template or model comparison file.

## Final submission checklist
- GitHub repository URL: create your Team 4 repo, upload extracted project, and ensure judge/checker can access as allowed by the data-sharing rules.
- Demo video: record the 2–3 minute screen-share using reports/demo_video_script.md and submit its accessible URL.
- 5-slide pitch: use CareCost_Pitch.pptx.
- Model card: paste/link reports/model_card.md.
- Notes for judges: “Organizer data only; 5-fold development CV and 800-row holdout; both target pipelines refitted on 4,000 rows; holdout local combined 58.41; official score from leaderboard. Educational scenario and subgroup limitations documented.”
- Mark stretch goal only after you verify the app's premium comparison.
- Click final submit when repository and all links work. The last version is judged.
