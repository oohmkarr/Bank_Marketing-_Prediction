# 🏦 Bank Term-Deposit Subscription Prediction

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-green)
![Optuna](https://img.shields.io/badge/Tuning-Optuna-blueviolet)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-red)
![Calibration](https://img.shields.io/badge/Evaluation-Calibration%20%7C%20Lift%20%26%20Gain-teal)

An end-to-end machine learning classification pipeline built to predict whether a bank client will subscribe to a **term deposit** based on marketing campaign data. Designed for real-world deployment on a heavily imbalanced **~41,000-row dataset (89:11 split)**, this project prioritizes **data leakage prevention**, **multicollinearity filtering**, **cost-sensitive imbalance handling**, **probability calibration**, and **business-aligned targeting via decile lift and gain analysis**.

---

## 📌 Problem Statement

Marketing teams incur significant operational costs calling customers who are unlikely to subscribe to term deposits. Because only **~11%** of contacted clients convert, standard accuracy is misleading—a naive model predicting "No" for everyone achieves 89% accuracy while capturing zero subscribers.

This project builds an interpretable, high-recall-tuned **XGBoost** classifier optimized with **Optuna** to rank and identify likely subscribers **before** a call takes place.

---

## 🔄 End-to-End Pipeline

```mermaid
flowchart TD
    A["Raw Banking Dataset (~41,000 Rows)"] --> B["Data Cleaning & Deduplication"]
    B --> C["Leakage Removal: Drop Call Duration"]
    C --> D["Imputation: Group High-Missingness into 'Unknown'"]
    D --> E["Feature Selection: Drop High VIF Features"]
    E --> F["Imbalance Strategy: Class Weights & Threshold Tuning"]
    F --> G1["Baseline: Logistic Regression"]
    F --> G2["Tuned Model: XGBoost + Optuna"]
    G1 --> H["Evaluation: PR-AUC, ROC-AUC, KS, F1"]
    G2 --> H
    H --> I["Probability Reliability: Calibration Curve"]
    I --> J["Business Targeting: Decile Lift & Gain"]
    J --> K["Explainability: SHAP Feature Impact"]
```

---

## 🧹 Key Data Engineering Decisions

* **Preventing Data Leakage (`duration` Removed):** The `duration` feature (length of the last contact call) is only known *after* a call ends and heavily signals subscription interest. Dropping it ensures the model makes realistic **pre-call predictions**.
* **Handling Missingness & Duplicates:** Duplicate records were removed, and high-missingness columns were grouped into an explicit **`"unknown"`** category to preserve behavioral signal instead of distorting distributions via forced imputation.
* **Multicollinearity Filtering (VIF):** Features exhibiting severe multicollinearity were identified using the **Variance Inflation Factor (VIF)** and dropped to stabilize coefficients and improve generalization.
* **Class Imbalance Without SMOTE:** Rather than generating synthetic minority samples (which risks synthetic data leakage), the **89:11 class imbalance** was handled directly via **class weight adjustments (`scale_pos_weight`)** and **probability threshold tuning**.

---

## 🛠️ Models Implemented

| Model | Role | Highlights |
| :--- | :--- | :--- |
| **Logistic Regression** | Baseline | Fast, interpretable linear benchmark |
| **XGBoost (Optuna-Tuned)** | Final Model | Captures non-linear interactions with hyperparameter optimization and `scale_pos_weight` |

---

## 📊 Model Evaluation & Business Targeting Framework

Because **accuracy is misleading** on an 89:11 split, models are evaluated on ranking power, probability reliability, and outreach ROI:

| Metric / Curve | Why It Matters |
| :--- | :--- |
| **PR-AUC (Precision-Recall Curve)** | Focuses strictly on the minority class (11% subscribers) |
| **ROC-AUC** | Measures overall class separability across thresholds |
| **KS Statistic** | Quantifies maximum separation between subscriber and non-subscriber distributions |
| **Precision / Recall / F1-Score** | Balances missed subscribers vs. wasted outreach calls after threshold tuning |
| **Calibration Curve** | Verifies that predicted probabilities reflect true observed subscription rates (especially after `scale_pos_weight`) |
| **Decile Lift & Gain Analysis** | Ranks clients into 10 equal deciles to show how many subscribers are captured in the top-targeted segments vs. random calling |

## 📊 Model Evaluation & Results

Models were evaluated across **two validation strategies** (`n = 8,220` test rows each) to contrast standard performance against real-world deployment robustness:

1. **Random Split (11.25% positive rate):** Measures in-distribution performance when future campaigns resemble past data.
2. **Temporal Split (30.80% positive rate):** Stress-tests the models against **temporal/concept drift**—where macro conditions and subscription rates shift sharply over time.

### Complete Results Table

| Split | Model | Threshold | Accuracy | Precision | Recall | F1 | Specificity | Balanced Acc | ROC-AUC | PR-AUC | PR-AUC / Prev | Brier | Called | TP | FN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | **XGBoost (Optuna)** | 0.0870 | 0.8022 | **0.3247** | **0.7016** | **0.4439** | **0.8149** | **0.7583** | **0.8116** | **0.4902** | **4.36×** | **0.0758** | **1,999** | 649 | 276 |
| **Random** | Logistic (tuned) | 0.0906 | 0.7738 | 0.2904 | 0.6995 | 0.4104 | 0.7833 | 0.7414 | 0.7961 | 0.4622 | 4.11× | 0.0774 | 2,228 | 647 | 278 |
| **Random** | Logistic (default) | 0.0910 | 0.7746 | 0.2912 | 0.6995 | 0.4112 | 0.7841 | 0.7418 | 0.7962 | 0.4621 | 4.11× | 0.0774 | 2,222 | 647 | 278 |
| **Temporal** | **Logistic (tuned)** | 0.0367 | 0.3125 | **0.3088** | 0.9949 | **0.4713** | 0.0088 | **0.5018** | **0.6735** | **0.5245** | **1.70×** | **0.2161** | 8,157 | 2,519 | 13 |
| **Temporal** | XGBoost (Optuna) | 0.4354 | 0.3080 | 0.3080 | 1.0000 | 0.4710 | 0.0000 | 0.5000 | 0.5752 | 0.4091 | 1.33× | 0.2491 | 8,220 | 2,532 | 0 |
| **Temporal** | Logistic (default) | 0.0004 | 0.3080 | 0.3080 | 1.0000 | 0.4710 | 0.0000 | 0.5000 | 0.5397 | 0.3895 | 1.26× | 0.2624 | 8,220 | 2,532 | 0 |

### 🔍 Key Quantitative Insights

* **Random Split Winner — XGBoost (Optuna):** Achieves **4.36× lift over random** (`PR-AUC = 0.4902`, `ROC-AUC = 0.8116`, `Brier = 0.0758`). By calling only **24.3%** of the test set (**1,999 out of 8,220 clients**), it captures **70.2% of all subscribers (649 TP)**—saving **229 wasted calls (10.3% fewer)** compared to tuned Logistic Regression while finding 2 more subscribers.
* **Calibration Reliability:** The low **Brier score (0.0758)** on the random split confirms XGBoost produces well-calibrated probabilities suitable for threshold-based targeting and **Decile Lift & Gain** ranking.
* **Temporal Drift Discovery (Real-World Lesson):** Under the **temporal split**, the subscription rate nearly tripled (**11.25% → 30.80%**), causing severe threshold collapse—every model called nearly 100% of clients (`Specificity ≈ 0`). Here, **tuned Logistic Regression** generalized far better in ranking power (`ROC-AUC = 0.6735`, `PR-AUC = 0.5245`, `Brier = 0.2161`) than XGBoost (`ROC-AUC = 0.5752`), proving that simpler regularized linear models are often more resilient to distribution shifts than deeper tree ensembles.

---

## 🔑 Key Takeaways

* **Leakage Prevention First:** Removing post-call `duration` transforms the model from an academic exercise into a usable pre-call targeting tool.
* **Class Weights > Synthetic Sampling:** Using `scale_pos_weight` and threshold tuning preserves true data distributions without introducing synthetic leakage from SMOTE.
* **Trustworthy Probabilities (Calibration Curve):** Plotting the calibration curve validates whether predicted subscription probabilities align with real-world conversion rates after class-weight adjustments.
* **Actionable Campaign ROI (Decile Lift & Gain):** Grouping customers by predicted probability deciles allows the bank to focus calling budgets on the top deciles—capturing a disproportionately high share of subscribers with far fewer calls.
* **Transparent Decisions (SHAP):** **SHAP** reveals both the direction and magnitude of each feature's contribution, making predictions clear and actionable for marketing teams.

---

## 📂 Repository Structure

```text
bank-term-deposit-prediction/
├── data/                  # Raw / processed dataset reference
├── notebooks/             # EDA, VIF filtering, Optuna tuning, and evaluation notebooks
├── images/                # PR/ROC curves, KS plot, calibration curve, decile lift/gain & SHAP plots
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

---

## 🚀 Getting Started

```bash
# 1. Clone the repository
git clone [https://github.com/your-username/bank-term-deposit-prediction.git](https://github.com/your-username/bank-term-deposit-prediction.git)
cd bank-term-deposit-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter Notebook
jupyter notebook
```

---

## 🧰 Tech Stack

* **Language:** Python 3.10+
* **Data Manipulation:** Pandas, NumPy
* **Modelling & Tuning:** Scikit-learn, XGBoost, Optuna
* **Calibration & Business Metrics:** Scikit-learn (`calibration_curve`), Decile Lift & Gain
* **Explainability:** SHAP
* **Visualisation:** Matplotlib, Seaborn

---

## 👤 Author

**Omkar Shirsat**  
M.Sc. Big Data Analytics | St. Xavier's College, Mumbai  
[LinkedIn](https://linkedin.com/in/your-profile) • [GitHub](https://github.com/your-username)
