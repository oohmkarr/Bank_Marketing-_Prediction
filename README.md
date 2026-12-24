Bank Term-Deposit Subscription Prediction (Pre-Call)

An end-to-end machine learning project that predicts whether a retail banking customer will subscribe to a term deposit using strictly pre-call information. Built to help call-center teams prioritize high-propensity leads under severe class imbalance (11.27% positive rate) while guarding against data leakage and temporal drift.

Business Objective
Instead of dialing the entire customer base indiscriminately, this model estimates each customer's probability of subscribing before the call is placed. This allows sales and outreach teams to rank leads, focus call capacity on likely subscribers, and improve conversion efficiency.

Dataset
Source: UCI Bank Marketing Dataset
Size: 41,176 unique customer records (after deduplication) across 21 raw variables
Target Variable: Binary term-deposit subscription (yes is 11.27%, no is 88.73%)

Methodology and Pipeline
Strict Pre-Call Boundary (Leakage Prevention): Removed post-call features (such as duration, which is only known after a call ends) to ensure zero hindsight bias.
Data Cleaning and Feature Handling: Deduplicated records, grouped high-missingness nulls into an unknown category, and filtered multicollinear features using Variance Inflation Factor (VIF) before feature engineering, encoding, and scaling.
Evaluation Strategy: Evaluated models on both a random split and a chronological (temporal) split using cross-validation-selected decision thresholds to test real-world generalization.
Metrics Focus: Prioritized Precision-Recall AUC (PR-AUC), Recall, Precision, F1-score, and Brier score alongside ROC-AUC, since ROC-AUC can look overly optimistic under heavy class imbalance.
Models Compared: Baseline Logistic Regression, Tuned Logistic Regression, and Optuna-tuned XGBoost Classifier.

Model Performance

Random Test Split

Baseline Logistic Regression: 0.7962 ROC-AUC, 0.4621 PR-AUC (default baseline)

Tuned Logistic Regression: 0.7961 ROC-AUC, 0.4622 PR-AUC (hyperparameter-tuned)

Optuna-tuned XGBoost: 0.8116 ROC-AUC, 0.4902 PR-AUC, 0.0758 Brier score (best random-split performance; 0.438 PR-AUC reported in the presentation walkthrough)

Threshold-Tuned XGBoost: At a cross-validated decision threshold of 0.0870, the model achieved 70.16% recall, 32.47% precision, and a 0.4439 F1-score.

Chronological (Temporal) Split

Tuned Logistic Regression: 0.6735 ROC-AUC, 0.5245 PR-AUC

Optuna-tuned XGBoost: 0.5752 ROC-AUC, 0.4091 PR-AUC

Key Takeaways

Strong Random-Split Ranking: Optuna-tuned XGBoost delivered the best overall discrimination and calibration on the random split, capturing over 70% of true subscribers at an optimized threshold.

Temporal Drift Matters: On the chronological split, tuned Logistic Regression outperformed XGBoost by 0.1154 PR-AUC. Simpler regularized linear models can generalize more stably across shifting macroeconomic or campaign conditions.

Production Readiness: Real-world deployment requires periodic retraining, adaptive threshold tuning, and continuous monitoring for data and concept drift rather than relying solely on random-split metrics.

Tech Stack
Language: Python
Data Processing and Stats: Pandas, NumPy, Statsmodels (VIF)
Modeling and Tuning: Scikit-learn, XGBoost, Optuna
Evaluation: PR-AUC, ROC-AUC, Brier Score, F1-Score, Cross-Validation Threshold Tuning
