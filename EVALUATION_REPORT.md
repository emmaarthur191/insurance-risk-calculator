# Insurance Risk Decision-Support Platform — Actuarial & ML Evaluation Report

> **Project Scope & Data Provenance:** This is an **independent actuarial analytics portfolio project** built on a **100% synthetic/simulated insurance portfolio dataset** modelling an illustrative Ghanaian retail and corporate life/group insurance book. No real policyholder, claimant, or corporate confidential records are used, and this project was not commissioned, endorsed, or deployed by any insurance company.

All numbers in this report are deterministically reproduced directly from the tracked repository files by running:

```bash
python evaluate_portfolio.py
```

---

## 1. Dataset Composition & Deduplication Audit (`950,000 -> 51,974`)

| Dataset Source | Raw Rows | Deduplication Basis | Unique Policyholders | Notes |
| :--- | :---: | :--- | :---: | :--- |
| **Retail Portfolio** (`Insurance.csv` raw -> `Insurance_cleaned.csv` tracked) | 950,000 | Drop exact duplicates across all columns except `Customer_ID` | **50,000** | Raw CSV contained 50,000 unique synthetic policyholder profiles replicated exactly **19×** with distinct `Customer_ID` values. Deduplication is executed **before** any GLM or ML fitting to avoid artificially deflated standard errors and p-values. |
| **Corporate Portfolio** (`Copy of Companies Ins.Data.xlsx`, `Covered Employees` sheet) | 1,974 | Deduplicate on `Employee_ID` (joined with `Corporate Clients`, `Claims` [2,500 rows], and `Premium Payments` [420 rows]) | **1,974** | Synthetic covered employees across 70 corporate branch policies. |
| **Unified Master Portfolio** | **951,974** | Concatenation of deduplicated Retail + Corporate | **51,974** | `22,489` combined claimants (`21,073` retail + `1,416` corporate). |

---

## 2. Actuarial Definitions & Financial Solvency Waterfall

### 2.1 Core Definitions
* **Annualised Retail Premium Income:** `Monthly Premium_GHS × 12`, segmented by `Policy_Status`:
  * **Paid (`Active`, `Renewed`):** `GHS 162.87M`
  * **Late / Overdue Collectable (`Pending Renewal`, `Lapsed`):** `GHS 81.00M`
  * **Written-Off (`Cancelled`, excluded from receivable):** `GHS 41.27M`
  * **Total Retail Billed:** `GHS 285.14M` | **Retail Receivable (`Paid + Late`):** **`GHS 243.87M`**
* **Corporate Annual Premium Income:** Sourced directly from the `Premium Payments` ledger (`Paid = GHS 5.60M`, `Late = GHS 1.69M`, `Pending = GHS 1.33M`):
  * **Total Corporate Billed (`Paid + Late + Pending`):** `GHS 8.63M` | **Corporate Receivable (`Paid + Late`):** **`GHS 7.30M`**
* **Claims Basis:**
  * **Retail Claims (GLM Expected Proxy):** Because the synthetic retail table records `Claim_Frequency` (count) and categorical `Claim_Severity` without a raw monetary payout column, monetary severity midpoints (`None = 0`, `Low = 7,500`, `Medium = 17,500`, `High = 37,500`, `Critical = 62,500 GHS`) are modelled via Gamma GLM and combined with Poisson GLM frequency: $\text{Expected Loss}_i = \hat{\lambda}_i \times \hat{\mu}_i$.
  * **Corporate Claims (Actual Approved):** Sum of `Claim_Amount_GHS` for rows with `Claim_Status == 'Approved'` (`GHS 47.25M`; rejected claims of `GHS 7.60M` excluded).
* **Loss Ratio Formula:**

$$\text{Loss Ratio} = \frac{\text{Total Claims (Expected Retail GLM or Approved Corporate)}}{\text{Receivable Annual Premium (Paid + Late)}} \times 100\%$$

* **Minimum Technical Rate Multiplier:** $\text{Rate Multiple} = \text{Loss Ratio} / 100\%$ (the minimum flat-rate multiplier required to reach a 100% pure-claims break-even before expenses and risk margins).

### 2.2 Reconciled Segment & Combined Solvency Table

| Segment | Billed Premium (GHS) | Receivable Premium `Paid + Late` (GHS) | Claims Basis | Claims Total (GHS) | Loss Ratio | Min Rate Multiple |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Retail (`N = 50,000`)** | 285.14M | **243.87M** | Poisson × Gamma GLM Expected | **717.75M** | **294.3%** | **2.94×** |
| **Corporate (`N = 1,974`)** | 8.63M | **7.30M** | Actual Approved Claims (`Claims` sheet) | **47.25M** | **647.6%** | **6.48×** |
| **Combined (`N = 51,974`)** | **293.77M** | **251.17M** | Retail GLM + Corporate Approved | **765.00M** | **304.6%** | **3.05×** |

* **Deterministic Combined Annual Shortfall (`Claims - Receivable`):** `GHS 765.00M - GHS 251.17M` = **`GHS 513.83M`**.

---

## 3. Generalized Linear Models & Multicollinearity Diagnostics

### 3.1 Variance Inflation Factor (VIF) Check
All six standardized predictors exhibit **VIF = 1.0001** (well below the 5.0 threshold), confirming zero multicollinearity across demographic inputs (`Age_scaled`, `BMI_scaled`, `Income_Thousands`, `Dependents_scaled`, `Gender_encoded`, `Smoker_encoded`).

### 3.2 Claim Frequency — Poisson GLM (Log Link, `N = 51,974`)
* **Goodness of Fit:** `Deviance / df = 1.236` (well-behaved dispersion).

| Predictor | Coefficient ($\beta$) | $z$-Statistic | $p$-Value | Actuarial Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| Intercept | `-0.4326` | `-38.95` | `< 0.001` | Baseline annual claim rate $e^{-0.4326} = 0.649$ |
| `Age_scaled` | **`+0.3053`** | **`+55.91`** | **`< 0.001`** | **Primary frequency driver** ($+35.7\%$ claim rate per 1 SD age increase) |
| `BMI_scaled` | `+0.0062` | `+1.17` | `0.242` | Not statistically significant at $\alpha = 0.05$ |
| `Smoker_encoded` | `-0.0232` | `-2.19` | `0.029` | Statistically negative in synthetic cohort (legacy +15 pt penalty unsupported; recalibrated to +5 pts) |
| `Income_Thousands` | `+0.0017` | `+1.83` | `0.067` | Marginally non-significant |
| `Dependents_scaled` | `-0.0007` | `-0.14` | `0.892` | Not statistically significant |

### 3.3 Claim Severity — Gamma GLM (Log Link, `N = 22,489` Claimants)
| Predictor | Coefficient ($\beta$) | $z$-Statistic | $p$-Value | Actuarial Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| Intercept | `+10.0050` | `+1009.70` | `< 0.001` | Baseline severity $e^{10.005} \approx \text{GHS } 22,137$ |
| `Age_scaled` | **`+0.0872`** | **`+17.74`** | **`< 0.001`** | **Primary severity driver** ($+9.1\%$ severity per 1 SD age increase) |
| `BMI_scaled` | `-0.0004` | `-0.09` | `0.926` | Not statistically significant |
| `Smoker_encoded` | `-0.0255` | `-2.69` | `0.007` | Marginally lower severity in synthetic cohort |
| `Income_Thousands` | `+0.0011` | `+1.31` | `0.192` | Not statistically significant |

---

## 4. Monte Carlo Solvency Simulation & Convergence Validation

### 4.1 Model Specification (`N = 51,974` Policies, `1,000` Trials, Seed `42`)
For every policyholder $i \in \{1, \dots, 51974\}$ in trial $s \in \{1, \dots, 1000\}$:

1. **Annual Claim Count:** $N_{i,s} \sim \text{Poisson}(\hat{\lambda}_i)$, where $\hat{\lambda}_i$ is the segment Poisson GLM predicted frequency.
2. **Claim Severity Multiplier:** $M_{i,s} \sim \text{Lognormal}(\mu = -\tfrac{1}{2}\sigma^2,\ \sigma = 0.20)$, which is strictly **mean-preserving** ($\mathbb{E}[M_{i,s}] = 1.0$) while modelling multiplicative right-skewed severity volatility.
3. **Aggregate Portfolio Loss:** $L_s = \sum_{i=1}^{51974} N_{i,s} \cdot \hat{\mu}_i \cdot M_{i,s}$.

### 4.2 Simulation Results & Shortfall Derivation

| Metric | 1,000 Trials (Primary) | 10,000 Trials (Convergence Check) | Relative Difference |
| :--- | :---: | :---: | :---: |
| **Simulated Mean Annual Claims** | **GHS 810.61M** | GHS 810.50M | **0.014%** |
| **Standard Deviation across Trials** | GHS 4.48M | — | — |
| **Monte Carlo Standard Error (MCSE)** | **GHS 0.14M (0.017% of mean)** | — | — |
| **95% Value at Risk (1-in-20 yr)** | GHS 818.08M | — | — |
| **99% Value at Risk (1-in-100 yr)** | **GHS 820.43M** | GHS 820.76M | **0.040%** |
| **Expected Shortfall vs. Receivable (`GHS 251.17M`)** | **GHS 559.44M** | — | — |
| **Expected Shortfall vs. Total Billed (`GHS 293.77M`)** | **GHS 516.84M** | — | — |
| **99% VaR Solvency Reserve vs. Receivable** | **GHS 569.26M** | — | — |
| **99% VaR Solvency Reserve vs. Total Billed** | **GHS 526.66M** | — | — |

### 4.3 Why 1,000 Simulations Are Statistically Sufficient
Because each trial aggregates `51,974` conditionally independent policyholders, the portfolio coefficient of variation across trials is very tight ($\text{CV} = 4.48 / 810.61 = 0.55\%$). Consequently, `1,000` trials achieve a **Monte Carlo Standard Error of just 0.017%** (`±0.034%` 95% confidence interval on the mean) and agree with a `10,000`-trial run within **0.014% on the mean** and **0.040% on the 99% VaR**, while keeping interactive simulation latency responsive.

> **Reconciliation Note on Earlier Draft Figures:** Earlier exploratory drafts cited `GHS 533.9M` expected shortfall / `GHS 544.7M` 99% VaR reserve using an uncentered `Lognormal(0, 0.20)` multiplier (which introduces a $+2.02\%$ mean drift, $\mathbb{E}[e^Z] = e^{0.02} = 1.0202$) compared against total billed premiums (`GHS 289.7M`). Switching to the standard mean-preserving `Lognormal(-0.5σ², σ)` parameterization and reconciling against `utils.get_financial_summary()` ensures every number is mathematically unbiased and 100% reproducible.

![Actuarial Evaluation Summary](docs/assets/actuarial_evaluation.png)

---

## 5. Machine Learning & Anomaly Audit Evaluation

### 5.1 4-Class XGBoost Underwriting Classifier (Renewals Workflow)
* **Dataset & Split:** `50,000` deduplicated Retail policies split via stratified `70% / 15% / 15%` (`Train = 35,000`, `Val = 7,500`, `Test = 7,500`).
* **Leakage Prevention:** `StandardScaler` and `SMOTE` (`35,000 -> 64,964` balanced training rows) are fit strictly on `X_train`. `Risk_Score` and all derived GLM pricing outputs are excluded from model inputs.
* **Held-Out Test Metrics (`N = 7,500`):**
  * **Validation Accuracy:** `95.36%`
  * **Held-Out Test Accuracy:** **`95.84%`**
  * **Macro F1-Score:** **`95.73%`** | **Weighted F1-Score:** **`95.86%`**
  * **Weighted OvR ROC-AUC:** **`0.9967`**

| Risk Tier | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Low Risk** | 97.45% | 99.51% | 98.47% | 1,422 |
| **Medium Risk** | 98.51% | 94.80% | 96.62% | 3,480 |
| **High Risk** | 90.66% | 94.31% | 92.45% | 1,740 |
| **Critical Risk** | 93.70% | 97.09% | 95.36% | 858 |

> **Methodological Caveat:** Because the 4 discrete risk classes are defined from bands of the calibrated underwriting scorecard, high classification accuracy on renewals confirms XGBoost accurately learns the scorecard decision surface from raw numerical inputs. For **new enrollees** lacking claims history, the platform routes applicants to the demographic scorecard rather than XGBoost to avoid circular reliance on prior-claim features.

### 5.2 Hybrid Fraud & Anomaly Audit (`N = 50,000` Retail)
* **Isolation Forest (`contamination = 0.01`):** `500` multivariate statistical outliers flagged.
* **Claims Severity Abuse Rule (`>= 3` claims with `High`/`Critical` severity):** `2,936` policies flagged.
* **Early Churn Claims Rule (`<= 3` months tenure, `>= 1` claim, `Cancelled`):** `478` policies flagged.
