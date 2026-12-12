# Methodology

## Hypotheses
H1 corruption types differ in impact, and the impact depends on the model family (tested by two-way ANOVA interaction and paired degradation tests).
H2 (primary research direction) remediation choice can be predicted from dataset descriptors + model, beating any fixed strategy, net of cost.
H3 aggressive cleaning is not uniformly beneficial (tested by paired gains and ablations).

## Design
* **Clean reference:** (dataset, model, seed) with no corruption and the baseline pipeline (median imputation, standard scaling, one-hot).
* **Degradation** = metric(clean) - metric(corrupted, baseline). **Gain** = metric(strategy) - metric(baseline) at identical (dataset, scenario, model, seed).
* **Leakage control:** splits first; corruption on train only; preprocessing statistics (imputer values, clip bounds, scalers, SMOTE neighbours) are learned inside an imblearn Pipeline on training rows only; dedup / label cleaning / leak-column detection use training rows only. Tests in `tests/test_core.py` assert these properties.
* **Leakage corruption:** a feature agreeing with the label with probability `strength` is added to train; at test it is filled by draws from its training marginal (a post-hoc proxy that is unavailable at deployment).
* **Label cleaning:** out-of-sample probabilities (5-fold logistic regression); per-class thresholds = mean self-confidence; an example is suspect if confidently predicted as another class and argmax disagrees (confident-learning idea; compact re-implementation, not the cleanlab package). Capped at dropping 30% of rows.
* **Profiler label-noise estimate:** same rule with 3-fold HistGradientBoosting on <=3000 rows; includes Bayes error.
* **Leakage detector:** 3-fold CV ROC-AUC of a depth-4 tree on one feature; >=0.99 critical, >=0.97 warning (so a leak partly masked by missing values is downgraded to a warning, by design).
* **Statistics:** paired over seeds; 5000-resample percentile bootstrap CI of the mean paired difference; paired t-test and Wilcoxon (with n=3 the minimum Wilcoxon p is 0.25, so it is uninformative); Cohen's dz; Holm within dataset x scenario (gains) or dataset (degradation). Sensitivity = OLS slope of metric on corruption level. ANOVA on degradation: model x scenario.
* **Recommender (H2):** RandomForestRegressor predicts per-seed gain from meta-features (size, categorical fraction, missing rate, duplicate rate, extreme-outlier rate, max |z|, max |corr with target|, categorical inconsistency, minority ratio, label-noise estimate) + model + strategy one-hots; utility = predicted gain - lambda x extra train time. Evaluated by **leave-group-out CV** (group = dataset|scenario, never split across folds) against: oracle, best fixed strategy, random, and a rule-based chooser whose thresholds were set a priori (not tuned on results).
* Failed fits are recorded in `status`, never silently dropped (an early NaN-key bug that caused spurious failures was found this way and is covered by a regression test).

## Threats to validity
Synthetic corruption; few datasets; small seed counts in the shipped run; default (untuned) hyper-parameters (deliberate, to isolate data effects, but tuned models may respond differently); decisions in the recommender evaluation share scenarios and are not independent, so its p-values are optimistic.
