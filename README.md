# 🏦 Bank Term-Deposit Subscription Prediction

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-green)
![Optuna](https://img.shields.io/badge/Tuning-Optuna-blueviolet)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-red)

An end-to-end machine learning classification pipeline built to predict whether a bank client will subscribe to a **term deposit** based on marketing campaign data. Designed for real-world deployment on a heavily imbalanced **~41,000-row dataset (89:11 split)**, this project prioritizes **data leakage prevention**, **multicollinearity filtering**, **cost-sensitive imbalance handling**, and **business-aligned evaluation**.

---

## 📌 Problem Statement

Marketing teams incur significant operational costs calling customers who are unlikely to subscribe to term deposits. Because only **~11%** of contacted clients convert, standard accuracy is misleading—a naive model predicting "No" for everyone achieves 89% accuracy while capturing zero subscribers.

This project builds an interpretable, high-recall-tuned **XGBoost** classifier optimized with **Optuna** to identify likely subscribers **before** a call takes place.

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
    G1 --> H["Evaluation: PR-AUC, ROC-AUC, KS, F1, Lift"]
    G2 --> H
    H --> I["Explainability: SHAP Feature Impact"]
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

## 📊 Model Evaluation Framework

Because **accuracy is misleading** on an 89:11 split, models are evaluated on ranking power, minority-class recall, and business lift:

| Metric | Why It Matters |
| :--- | :--- |
| **PR-AUC (Precision-Recall Curve)** | Focuses strictly on the minority class (11% subscribers) |
| **ROC-AUC** | Measures overall class separability across thresholds |
| **KS Statistic** | Quantifies maximum separation between subscriber and non-subscriber distributions |
| **Precision / Recall / F1-Score** | Balances missed subscribers vs. wasted outreach calls after threshold tuning |
| **Decile Lift & Gain** | Shows how many subscribers are captured in the top-ranked outreach segments |

*(Optional: Insert your exact test-set scores from your notebook here.)*

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | KS Statistic |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | — | — | — | — | — | — |
| **XGBoost (Optuna)** | — | — | — | — | — | — |

---

## 🔑 Key Takeaways

* **Leakage Prevention First:** Removing post-call `duration` transforms the model from an academic exercise into a usable pre-call targeting tool.
* **Class Weights > Synthetic Sampling:** Using `scale_pos_weight` and threshold tuning preserves true data distributions without introducing synthetic leakage from SMOTE.
* **Threshold Tuning Drives Business Value:** Adjusting the decision threshold lets the bank dial in the exact trade-off between **recall** (capturing more term-deposit sign-ups) and **precision** (limiting wasted agent calls).
* **Transparent Decisions with SHAP:** Using **SHAP** reveals both the direction and magnitude of each feature's contribution, making predictions actionable for marketing teams.

---

## 📂 Repository Structure

```text
bank-term-deposit-prediction/
├── data/                  # Raw / processed dataset reference
├── notebooks/             # EDA, VIF filtering, Optuna tuning, and evaluation notebooks
├── images/                # PR/ROC curves, KS plot, and SHAP summary plots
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
* **Explainability:** SHAP
* **Visualisation:** Matplotlib, Seaborn

---

## 👤 Author

**Omkar Shirsat**  
M.Sc. Big Data Analytics | St. Xavier's College, Mumbai  
[LinkedIn](https://linkedin.com/in/your-profile) • [GitHub](https://github.com/your-username)
