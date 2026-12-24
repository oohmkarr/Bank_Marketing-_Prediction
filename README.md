# Bank_Marketing-_Prediction
Built a pre-call bank term-deposit predictor on 41,176 records (11.27% positive) with leakage/VIF fixes. On random splits, Optuna-tuned XGBoost hit 0.8116 ROC-AUC &amp; 0.4902 PR-AUC (70.2% recall). On chronological splits, tuned Logistic Regression beat it (0.5245 PR-AUC), exposing temporal drift.
