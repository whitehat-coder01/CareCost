# 2–3 minute demo script
**0:00–0:20** — Introduce Team 4 and CareCost: annual claims (₹k) plus hospitalisation probability.
**0:20–0:50** — Show notebook section 1 and the missingness, skew, class balance and smoker × BMI chart. Explain 175 missing BMIs, 479 positives, 6.18 claim skew and obese smoker average claim ₹325.8k.
**0:50–1:15** — Show pipeline, five-fold validation, model comparison and tree/MLP learning curves. Explain the independent holdout R² 0.687 and AUC 0.741, local score 58.41, not official leaderboard.
**1:15–2:05** — Run the Streamlit app. Default profile: 52 years, BMI 33, two chronic conditions, smoker yes. Show claim ₹644.1k, risk 64.4%, illustrative annual premium ₹772.9k. Toggle smoker to no and submit. Show claim ₹168.5k, risk 32.4%, premium ₹202.2k. Explain scenario is association, not causal and not real pricing.
**2:05–2:30** — Show model card, threshold and fairness caveats, then leaderboard submission file. State actual score only if uploaded. Close by describing assistance for voluntary outreach, not automatic decisions.
