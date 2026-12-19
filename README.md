# CareCost — Team 4
Health insurance claim prediction (₹ thousands) and hospitalisation probability, built for the ML Case Study Hackathon from the three organizer-supplied files only.

## Quick start (Python 3.12 recommended)
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```
Already-trained models are in `models/carecost_models.joblib`. Start from the project directory so custom classes can be imported; load only trusted joblib artifacts.

## Reproduce training
Open `CareCost_Complete.ipynb` in Jupyter/VS Code with the same Python environment. Run all cells from this directory. It has executed outputs, EDA plots, leak-free preprocessing, common 5-fold validation, every required model family, and final selection. `study.py` is the matching source. Running `python study.py` in a noninteractive environment may require setting MPLBACKEND=Agg. `run_notebook.py` is a local execution helper that captures genuine cell outputs without a notebook server.

## Outputs
- `submission.csv` — upload this file to the leaderboard. Contains 1,500 IDs, claim values and probabilities.
- `reports/model_comparison.csv` — metrics on the 800-member holdout plus development five-fold mean/std (R² or AUC).
- `reports/tuning_results.csv` — CV grid search results.
- `reports/model_card.md` — chosen models and limitations.
- `reports/ai_proof_guide.md` — rubric-specific evidence and upload/paste guidance.
- `reports/demo_video_script.md` — 2–3 minute recording script.
- `reports/metrics.json`, `reports/subgroup_metrics.csv`, `plots/` — genuine evaluation artifacts.
- `streamlit_app.py` — two predictions, wellness flag, and illustrative premium comparison.

## Rubric evidence index
| Stage | Code | Outputs |
|---|---|---|
| EDA | [Executed notebook](CareCost_Complete.ipynb) section 1 | [Written insights](reports/eda_insights.md), plots 01–06 |
| Pipeline | [carecost.py](carecost.py), notebook section 2 | fold-local preprocessing |
| Regression family | [study.py](study.py), notebook section 3 | [Model comparison](reports/model_comparison.csv) |
| Trees & bagging | study.py, notebook section 4 | tree and feature importance plots 07–08 |
| AdaBoost and XGBoost | [Dedicated boosting script](stage5_boosting.py), original notebook section 5 | [Stage 5 proof](STAGE5_BOOSTING_PROOF.md), [CV grid](reports/stage5_cv_grid.csv), [fold results](reports/stage5_fold_results.csv), [best models](reports/stage5_best_models.csv), [execution log](reports/stage5_execution.log) |
| ANN | study.py, notebook section 6 | learning curves 11 |
| Model evaluation | [judge_error_analysis.py](judge_error_analysis.py), notebook section 7 | [Judge error report](reports/JUDGE_ERROR_ANALYSIS.md), [metrics](reports/judge_metrics.json), plots 12–13 |
| Model card and app | [streamlit_app.py](streamlit_app.py) | [Model card](reports/model_card.md) |

### Stage 5: reproducible CV grid and early stopping
Run `python stage5_boosting.py` from this root. It runs both AdaBoost and XGBoost on both targets, with four hyperparameter candidates per model/target and five stratified outer folds on 3,200 development rows. The inner 15% stopping split is drawn from each training fold; preprocessing is fitted only on the relevant training rows. AdaBoost uses staged predictions and patience 20 for iteration selection (not native early stopping); XGBoost uses native early_stopping_rounds=25. Both refit with selected rounds. The 800 historically used holdout rows are evaluated only after CV selection. Results are educational evidence, not new submission candidates.

![Four early-stopping curves](plots/stage5_early_stopping.png)

### Additional judge evidence
Run `python judge_error_analysis.py` for a reproduction of V1 on the historical 800-row holdout, with residuals, error by claim range, precision–recall, calibration, subgroup diagnostics and raw-feature permutation importance. No new model selection or leaderboard prediction writes.

![Error analysis](plots/judge_error_analysis.png)

![Feature explanation](plots/judge_feature_importance.png)

## Submission
The repository is intended for judge review. Use the public root repository URL if permitted by competition rules. Keep raw organizer files local if redistribution is restricted; follow the organizer's authorized data access instructions. The added scripts use only the labeled organizer training data; neither reads hidden labels nor modifies existing submissions. The locally reproduced metrics are distinct from official leaderboard scores. Preserve the best official CSV separately. The AI checker status and final judges' marks must be verified in the hackathon portal.

## Responsible use
This is an educational hackathon prototype. No individual clinical advice, real premium pricing, eligibility decisions, underwriting, or denial of care. Use a human-led wellness workflow, check subgroup disparities, and independently validate before considering real use.
