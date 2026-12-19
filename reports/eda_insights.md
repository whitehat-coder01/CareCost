# EDA insights
1. Only BMI has missing data: 175 of 4000 (4.38%); learn imputation inside each training fold.
2. Claim skew is 6.18; median ₹55.3k versus mean ₹78.0k, max ₹1775.9k. Compare log/raw models; keep legitimate catastrophic claims.
3. Hospitalisation positives = 479 (11.97%); accuracy alone is misleading; use stratification, AUC and recall.
4. Smokers have mean claims ₹126.5k vs ₹65.2k for non-smokers; examine interaction.
5. Observed obese smokers average ₹321.4k and hospitalisation rate 40.0%; engineer smoker × obese.
6. Age and chronic conditions correlate with claims (0.42, 0.38); associations are not causal.
7. No duplicate IDs or full rows were found; ID is excluded as an administrative identifier; the two outcome columns are never supplied as predictors.