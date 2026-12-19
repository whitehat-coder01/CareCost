# Apply the judge evidence update

This is an additive patch for the existing public CareCost repo, not a new submission. It does not contain organizer data, a leaderboard CSV, saved models or secrets.

1. Extract this ZIP into your existing CareCost Git repository root. Merge folders; do not delete current notebooks or models. Replace README.md with this enhanced edition after reviewing changes. carecost.py is the original local version copied for reproducibility; your existing copy need not be replaced if it matches.
2. Keep the CSV that achieved your best official score unchanged. Do not upload these reports on the leaderboard.
3. Check the organizer rules on publishing data. Do not add raw data if redistribution is not allowed. The scripts expect authorized local data/carecost_train.csv (or data/train.csv).
4. Run `python stage5_boosting.py` and `python judge_error_analysis.py` in the existing project's Python environment if you want to reproduce the saved outputs. They never write submission.csv.
5. Review changes: `git status --short`. Stage only the new evidence and README using the commands below.
6. Push the update using your normal authenticated Git workflow.

```bash
git add README.md stage5_boosting.py judge_error_analysis.py STAGE5_BOOSTING_PROOF.md APPLY_UPDATE.md
git add reports/stage5* reports/judge* reports/JUDGE_ERROR_ANALYSIS.md plots/stage5* plots/judge*
git commit -m "Add reproducible boosting tuning and judge error analysis"
git push origin main
```

If your existing carecost.py differs from the original included in this ZIP, review the differences before replacing it. Do not commit raw organizer CSVs, credentials, or any submission changes by accident.

After GitHub shows the commit, submit this exact repository root URL to the AI checker:

https://github.com/whitehat-coder01/CareCost

The AI checker needs the root file list and README, not a Google Drive or Colab-only URL. The public browser confirmed the repo was readable without sign-in; the checker may still experience its own network error. If it says GitHub could not read your repo and the quota was not used, retry after a minute or ask the mentor.

Use the short proof text at the end of STAGE5_BOOSTING_PROOF.md if the dashboard accepts a text field.
