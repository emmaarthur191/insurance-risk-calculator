# Insurance Risk Decision-Support Platform — Independent Actuarial Analytics Project

An interactive **actuarial analytics and predictive underwriting platform** combining classical Generalized Linear Models (**Poisson GLM** for claim frequency and **Gamma GLM** for claim severity), **Monte Carlo solvency simulation**, **4-class XGBoost risk classification** with SMOTE class balancing, and **Isolation Forest anomaly detection** in a multi-page Streamlit application.

> **Independent Project & Synthetic Data Notice:** This platform is an **independent portfolio project** designed around an illustrative Ghanaian retail and corporate life/group insurance use case. It was **not** commissioned, endorsed, or deployed by any insurance company. All datasets included in this repository (`Insurance_cleaned.csv` and `Copy of Companies Ins.Data.xlsx`) are **100% synthetic/simulated data** containing no real policyholder, claimant, or corporate records.

---

## System Architecture

```mermaid
flowchart LR
    Data[(Synthetic Portfolio Data<br/>Insurance_cleaned.csv &amp;<br/>Copy of Companies Ins.Data.xlsx)] --> Loader[Data Pipeline &amp; Deduplication<br/>utils.py — 51,974 Unique Policies]
    Loader --> GLM[Actuarial GLMs<br/>Poisson Frequency &amp; Gamma Severity]
    Loader --> ML[4-Class XGBoost + Train-Only SMOTE<br/>Renewals Underwriting]
    Loader --> Fraud[Isolation Forest + Rule Engine<br/>Anomaly &amp; Leakage Audit]
    GLM --> MC[Monte Carlo Solvency Engine<br/>1,000 Trials, 99% VaR Loadings]
    GLM --> UI[Streamlit Multi-Page App<br/>app.py + pages/]
    MC --> UI
    ML --> UI
    Fraud --> UI
    Loader --> Eval[Reproducible Audit Script<br/>evaluate_portfolio.py]
```

---

## Key Capabilities

* **Executive Solvency Overview (`pages/1_Executive_Overview.py`):** Segment-level (`Retail`, `Corporate`, `Combined`) premium-vs.-claims waterfall, loss-ratio diagnostics, regional analytics, and Monte Carlo solvency reserve analysis.
* **Statistical Inference & Diagnostics (`pages/2_Statistical_Inference.py`):** Multicollinearity checks (VIF), Pearson/Spearman correlation matrices, and formal Poisson/Gamma GLM summaries.
* **Hybrid Predictive Underwriting (`pages/3_Predictive_Modeling.py`):**
  * **New Enrollees (no claims history):** Priced using a GLM-calibrated demographic actuarial scorecard.
  * **Renewing Policyholders (claims history available):** Scored with the 4-class XGBoost classifier (`Low`, `Medium`, `High`, `Critical`) + batch CSV/Excel portfolio scoring portal.
* **Fraud & Anomaly Audit (`pages/4_Fraud_Audit.py`):** Combines unsupervised Isolation Forest (`1%` contamination) with underwriting abuse rules (high-frequency severe claims, early-churn claims, and operational turnaround flags).
* **Reproducible Evaluation Pipeline (`evaluate_portfolio.py`):** Standalone CLI script that reproduces every actuarial, solvency, Monte Carlo, and ML metric reported in [EVALUATION_REPORT.md](EVALUATION_REPORT.md).

---

## Verified Actuarial & ML Summary

Every figure below is generated directly from the tracked synthetic datasets via `python evaluate_portfolio.py` (full derivations, GLM tables, Monte Carlo assumptions, and 10,000-trial convergence proof are documented in [EVALUATION_REPORT.md](EVALUATION_REPORT.md)):

| Metric | Verified Value | Methodology / Basis |
| :--- | :---: | :--- |
| **Unique Policyholders** | **51,974** | `50,000` deduplicated retail (from `950,000` 19×-replicated raw rows) + `1,974` corporate covered employees |
| **Retail Loss Ratio (Min Rate Multiple)** | **294.3% (`2.94×`)** | `GHS 717.75M` Poisson × Gamma GLM expected claims ÷ `GHS 243.87M` receivable (`Paid + Late`) |
| **Corporate Loss Ratio (Min Rate Multiple)** | **647.6% (`6.48×`)** | `GHS 47.25M` actual approved claims ÷ `GHS 7.30M` receivable (`Paid + Late` from payment ledger) |
| **Combined Portfolio Loss Ratio** | **304.6%** | `GHS 765.00M` combined claims ÷ `GHS 251.17M` combined receivable (`GHS 513.83M` deterministic shortfall) |
| **Monte Carlo Mean Claims (`1,000` trials)** | **GHS 810.61M** | `Poisson(λ_i) × Mean-Preserving Lognormal(μ = -0.5σ², σ = 0.20)`; MCSE = `0.017%` (0.014% vs. 10,000 trials) |
| **Monte Carlo 99% VaR / Solvency Reserve** | **GHS 820.43M / GHS 569.26M** | `99% VaR - Combined Receivable` (`GHS 526.66M` vs. total billed premiums of `GHS 293.77M`) |
| **XGBoost 4-Class Held-Out Test Accuracy** | **95.84%** | `N = 7,500` held-out test set (70/15/15 stratified split, train-only SMOTE); Macro F1 = `95.73%`, OvR ROC-AUC = `0.9967` |
| **Predictor Multicollinearity (VIF)** | **1.0001** | All 6 standardized demographic predictors well below the `5.0` threshold |

![Actuarial Evaluation Summary](docs/assets/actuarial_evaluation.png)

---

## Repository Structure

```text
insurance-risk-calculator/
├── app.py                              # Main Streamlit entry point & portfolio KPI summary
├── utils.py                            # Portable data loader, Poisson/Gamma GLMs, scorecard & VaR loadings
├── evaluate_portfolio.py               # Reproducible end-to-end actuarial, Monte Carlo & ML audit script
├── EVALUATION_REPORT.md                # Full methodology, GLM tables, Monte Carlo convergence & ML report
├── pages/                              # Multi-page Streamlit modules
│   ├── 1_Executive_Overview.py         # Solvency waterfall, boxplots, regional & product diagnostics
│   ├── 2_Statistical_Inference.py      # VIF diagnostics, correlation heatmaps & GLM regression tables
│   ├── 3_Predictive_Modeling.py        # 4-class XGBoost + SMOTE, real-time simulator & batch portal
│   └── 4_Fraud_Audit.py                # Isolation Forest outlier detection & rule-based abuse audit
├── landing/                            # Standalone static project showcase (HTML/CSS/JS + emblem)
├── Insurance_cleaned.csv               # Synthetic deduplicated retail dataset (50,000 rows)
├── Copy of Companies Ins.Data.xlsx     # Synthetic corporate workbook (70 clients, 1,974 employees, 2,500 claims)
├── Insurance_data_Individual.ipynb     # Exploratory retail analysis notebook
├── Insurance_data_Corporate.ipynb      # Exploratory corporate analysis notebook
├── Insurance_data_merged (1).ipynb     # Unified exploratory modelling notebook
├── patch_notebooks.py                  # Notebook maintenance utility
├── Business_Implications_Report.docx   # Supplementary executive write-up
├── PowerBI_Dashboard_Specification.docx# BI dashboard design specification
├── docs/assets/                        # Evaluation charts & application visuals
├── requirements.txt                    # Verified Python dependencies
└── README.md                           # Project documentation
```

---

## Setup & Reproducible Installation

### Prerequisites
* Python `3.10+`
* `pip` or `conda`

### 1. Clone the Repository
```bash
git clone https://github.com/emmaarthur191/insurance-risk-calculator.git
cd insurance-risk-calculator
```

### 2. Create Environment & Install Dependencies
```bash
python -m venv .venv
# Activate your virtual environment, then install dependencies:
pip install -r requirements.txt
```

### 3. Reproduce the Full Evaluation Report & Charts
Both synthetic dataset files (`Insurance_cleaned.csv` and `Copy of Companies Ins.Data.xlsx`) are included in the repository root and resolved automatically via portable relative paths:

```bash
python evaluate_portfolio.py
```

### 4. Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Contributors

Developed by **Emmanuel Arthur**, **Martha Afful**, and **Abdulla Salif** as an independent actuarial analytics portfolio project.
