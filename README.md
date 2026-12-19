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

## Submission
Create your own GitHub repository and upload the contents of this folder. Review the organizer's data-sharing/license rules first, and keep the repo private if CSV redistribution is prohibited. If permitted, include organizer files as supplied; otherwise document where authorized participants should obtain the files. Submit the repository URL, your own 2–3 minute demo video link, five-slide pitch, and model card in the final submission form. This package is a prototype; no automated checker approval or official leaderboard score has been obtained.

## Responsible use
This is an educational hackathon prototype. No individual clinical advice, real premium pricing, eligibility decisions, underwriting, or denial of care. Use a human-led wellness workflow, check subgroup disparities, and independently validate before considering real use.
