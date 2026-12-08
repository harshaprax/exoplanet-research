I am a high school student doing an AP Research project. Write a well-commented Python
script (or Jupyter notebook) that builds and compares two Random Forest classifiers.
Explain each step in comments so I understand it and can describe it in my methods
section. Use pandas, numpy, scikit-learn, scipy, and matplotlib.

RESEARCH QUESTION
To what extent does adding host-star properties to a Random Forest classifier improve
its ability to classify confirmed transiting exoplanets as potentially rocky or
non-rocky, compared to a model using orbital period alone?

1. DATA
- Source: NASA Exoplanet Archive, Planetary Systems Composite Parameters table
  (pscomppars). Either load a CSV I downloaded, or query the TAP service:
  https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=...&format=csv
- Columns: pl_name, hostname, pl_rade, pl_orbper, st_teff, st_mass, st_rad,
  st_met, st_metratio, st_age, disc_facility, tran_flag
- Keep only transiting planets (tran_flag == 1) with a measured radius (pl_rade).
- Keep only metallicity values reported as [Fe/H] (st_metratio == '[Fe/H]') so
  metallicity is on one consistent scale. Print how many rows this removes.
- Drop any row missing any feature used by EITHER model, so Model A and Model B are
  trained and tested on exactly the same planets.
- Drop any rows that included limits instead of exact values
- Print the final number of planets, the number of unique host stars, and the class
  balance. Save the cleaned dataset to a CSV, with the download date in the filename.

2. LABEL
- rocky = 1 if pl_rade < 1.6 Earth radii, otherwise 0 (cutoff from Rogers, 2015).

3. FEATURES
- Model A (baseline): pl_orbper only.
- Model B: pl_orbper + st_teff + st_mass + st_rad + st_met + st_age.
- NEVER use as inputs: planet radius, planet mass, density, transit depth,
  radius ratio, semi-major axis, insolation, equilibrium temperature,
  eccentricity, discovery facility/method/year, magnitudes, or distance.
  (These either define the label or reveal which survey found the planet.)

4. MODEL SETTINGS (identical for both models)
- RandomForestClassifier(n_estimators=500, class_weight='balanced', random_state=seed)
- No oversampling or synthetic data. No hyperparameter tuning, so the only
  difference between the two models is the feature set.

5. VALIDATION
- StratifiedGroupKFold with n_splits=5, groups = hostname, so all planets of the
  same star stay in the same fold (Roberts et al., 2017).
- Repeat with 5 different random seeds (shuffle=True, random_state=seed) for 25
  folds total.
- In each fold, train BOTH models on the same training planets and test BOTH on the
  same test planets, so their scores are paired.
- If any preprocessing is needed, fit it on the training fold only.

6. METRICS (per fold, for each model)
- F1 score for the rocky class. This is the PRIMARY metric and the only one tested.
- ROC-AUC (from predicted probabilities of the rocky class). SECONDARY metric:
  report mean ± SD only, no significance test. It checks whether the F1 result
  holds without depending on the 0.5 decision threshold.
- Reference point: the F1 of "always predict rocky", calculated from the class
  balance of the data (no model needed).
- Save all 25 paired fold scores (F1 and ROC-AUC for Model A and Model B, plus the
  F1 difference) to a CSV.

7. STATISTICAL TEST
- Compute the paired difference (Model B minus Model A) for each fold.
- Use the corrected repeated k-fold t-test based on Nadeau & Bengio (2003):
    t = mean(d) / sqrt( (1/(k*r) + n_test/n_train) * var(d, ddof=1) )
  with k = 5 folds, r = 5 repeats, and degrees of freedom = k*r - 1.
  Use the average n_test and n_train across folds. Report t, the p-value, and the
  mean difference with its standard deviation. Do NOT use a plain paired t-test or
  Wilcoxon test, since overlapping training sets make those too likely to find a
  "significant" difference.
- Also report a 95% confidence interval for the mean F1 difference, using the same
  corrected standard error:
    mean(d) ± t_crit * sqrt( (1/(k*r) + n_test/n_train) * var(d, ddof=1) )
  where t_crit is the 97.5th percentile of the t distribution with k*r - 1 df.

8. FEATURE IMPORTANCE (Model B only; optional, keep if possible)
- Use sklearn.inspection.permutation_importance on each TEST fold, scoring by F1,
  with n_repeats=10. Average across all 25 folds and report mean ± SD.
- Note in a comment that correlated features (stellar mass, radius, temperature)
  can share importance, so each one's score may look lower (Genuer et al., 2010).

9. OUTPUTS
- F1 for Model A and Model B, each as mean ± SD across the 25 folds.
- Mean difference in F1 (Model B minus Model A) ± SD, with its 95% confidence
  interval. This answers "to what extent".
- Corrected t-test result: t and p-value. This answers whether the difference is real.
- ROC-AUC for Model A and Model B, each as mean ± SD (secondary, not tested).
- The "always predict rocky" reference F1.
- Optional: bar chart of permutation importance for Model B features, with error bars.
- Print the test result in one plain-English sentence.

10. OPTIONAL CHECKS (put in separate functions I can turn on later)
- Model B without st_rad.
- Kepler-only planets (disc_facility contains 'Kepler').

Write clean, beginner-friendly code with clear section headers. Do not invent or
hard-code any numbers; everything must be calculated from the data.