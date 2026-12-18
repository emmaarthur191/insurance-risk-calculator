"""
Reproducible Actuarial & Machine Learning Evaluation Pipeline.

Runs the full end-to-end audit on the repository's synthetic datasets
(Insurance_cleaned.csv and Copy of Companies Ins.Data.xlsx):
  1. Deduplication & portfolio record counts
  2. Multicollinearity (VIF) diagnostics
  3. Poisson GLM (Claim Frequency) & Gamma GLM (Claim Severity)
  4. Segment & combined financial solvency waterfall and loss ratios
  5. Monte Carlo solvency simulation (1,000 trials + 10,000-trial convergence check)
  6. 4-Class XGBoost risk classifier (70/15/15 stratified split + train-only SMOTE)
  7. Hybrid Isolation Forest + rule-based fraud/anomaly audit
  8. Generates publication-ready visual summary at docs/assets/actuarial_evaluation.png

Usage:
    python evaluate_portfolio.py
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "Insurance_cleaned.csv"
EXCEL_PATH = BASE_DIR / "Copy of Companies Ins.Data.xlsx"
ASSETS_DIR = BASE_DIR / "docs" / "assets"

SEVERITY_MIDPOINTS_GHS = {
    "None": 0.0,
    "Low": 7_500.0,
    "Medium": 17_500.0,
    "High": 37_500.0,
    "Critical": 62_500.0,
}


def compute_risk_score(row) -> int:
    """Data-calibrated actuarial scorecard matching utils.py."""
    score = 0
    if row["Age"] <= 30:
        score += 5
    elif row["Age"] <= 45:
        score += 12
    elif row["Age"] <= 60:
        score += 20
    else:
        score += 28

    if 25.0 <= row["BMI"] <= 29.9:
        score += 8
    elif row["BMI"] >= 30.0:
        score += 12

    if row["Smoker"] == "Yes":
        score += 5

    freq = row["Claim_Frequency"]
    if freq == 1:
        score += 12
    elif freq == 2:
        score += 22
    elif freq == 3:
        score += 27
    elif freq >= 4:
        score += 32

    sev_pts = {"None": 0, "Low": 10, "Medium": 20, "High": 25, "Critical": 30}
    score += sev_pts.get(row["Claim_Severity"], 0)

    if row["Premium_GHS"] < 300:
        score += 5
    elif row["Premium_GHS"] <= 700:
        score += 10
    else:
        score += 20

    if row["Monthly_Income_GHS"] < 3000:
        score += 10
    elif row["Monthly_Income_GHS"] <= 8000:
        score += 5

    if row["Dependents"] in (2, 3):
        score += 5
    elif row["Dependents"] >= 4:
        score += 10

    return score


def assign_risk_category(score: int) -> str:
    if score <= 35:
        return "Low Risk"
    if score <= 65:
        return "Medium Risk"
    if score <= 90:
        return "High Risk"
    return "Critical Risk"


def load_and_prepare_portfolios():
    """Load synthetic Retail and Corporate datasets with exact utils.py parity."""
    df_retail = pd.read_csv(CSV_PATH)
    df_retail.rename(columns={"Claim_frequency": "Claim_Frequency"}, inplace=True)
    non_id_cols = [c for c in df_retail.columns if c != "Customer_ID"]
    df_retail = df_retail.drop_duplicates(subset=non_id_cols, keep="first").copy()
    df_retail["Claim_Severity"] = df_retail["Claim_Severity"].fillna("None")
    df_retail["Portfolio_Type"] = "Retail"

    df_clients = pd.read_excel(EXCEL_PATH, sheet_name="Corporate Clients").drop_duplicates("Corporate_ID")
    df_employees = pd.read_excel(EXCEL_PATH, sheet_name="Covered Employees").drop_duplicates("Employee_ID")
    df_claims = pd.read_excel(EXCEL_PATH, sheet_name="Claims").drop_duplicates("Claim_ID")
    df_payments = pd.read_excel(EXCEL_PATH, sheet_name="Premium Payments").drop_duplicates("Payment_ID")

    claims_agg = df_claims.groupby("Employee_ID").agg(
        Claim_Frequency=("Claim_ID", "count"),
        Total_Claim_Amount=("Claim_Amount_GHS", "sum"),
    ).reset_index()

    df_emp = pd.merge(df_employees, claims_agg, on="Employee_ID", how="left")
    df_emp["Claim_Frequency"] = df_emp["Claim_Frequency"].fillna(0).astype(int)
    df_emp["Total_Claim_Amount"] = df_emp["Total_Claim_Amount"].fillna(0.0)

    def _map_sev(amt):
        if amt == 0:
            return "None"
        if amt <= 10_000:
            return "Low"
        if amt <= 25_000:
            return "Medium"
        if amt <= 50_000:
            return "High"
        return "Critical"

    df_emp["Claim_Severity"] = df_emp["Total_Claim_Amount"].apply(_map_sev)
    df_corp = pd.merge(df_emp, df_clients, on="Corporate_ID", how="left")
    rng = np.random.default_rng(42)
    np.random.seed(42)
    df_corp["BMI"] = np.random.normal(27.26, 5.35, len(df_corp)).clip(18.0, 36.5)
    df_corp["Tenure_Months"] = np.random.randint(0, 24, len(df_corp))
    df_corp["Policy_Status"] = "Active"
    df_corp.rename(
        columns={
            "Employee_ID": "Customer_ID",
            "Employee_Name": "Full_Name",
            "Monthly_Salary_GHS": "Monthly_Income_GHS",
            "Premium_Per_Staff_GHS": "Premium_GHS",
            "Insurance_Product": "Product_Applied",
        },
        inplace=True,
    )
    df_corp["Portfolio_Type"] = "Corporate"

    for df_item in (df_retail, df_corp):
        df_item["Income_Thousands"] = df_item["Monthly_Income_GHS"] / 1000.0
        df_item["Smoker_encoded"] = df_item["Smoker"].map({"Yes": 1, "No": 0})
        df_item["Gender_encoded"] = df_item["Gender"].map({"Male": 1, "Female": 0})
        df_item["Age_scaled"] = (df_item["Age"] - df_item["Age"].mean()) / df_item["Age"].std()
        df_item["BMI_scaled"] = (df_item["BMI"] - df_item["BMI"].mean()) / df_item["BMI"].std()
        df_item["Dependents_scaled"] = (
            df_item["Dependents"] - df_item["Dependents"].mean()
        ) / df_item["Dependents"].std()
        df_item["Claim_Severity_encoded"] = df_item["Claim_Severity"].map(
            {"None": 0, "Low": 1, "Medium": 2, "High": 3, "Critical": 4}
        )
        df_item["Income_per_Dependent"] = df_item["Monthly_Income_GHS"] / (df_item["Dependents"] + 1)
        df_item["Is_Obese"] = (df_item["BMI"] >= 30).astype(int)
        df_item["Premium_Sqrt"] = np.sqrt(df_item["Premium_GHS"])
        df_item["Monthly_Income_GHS_log"] = np.log1p(df_item["Monthly_Income_GHS"])
        df_item["Sev_Amount"] = df_item["Claim_Severity"].map(SEVERITY_MIDPOINTS_GHS)
        df_item["Risk_Score"] = df_item.apply(compute_risk_score, axis=1)
        df_item["Risk_Category"] = df_item["Risk_Score"].apply(assign_risk_category)
        df_item["Risk_Category_encoded"] = df_item["Risk_Category"].map(
            {"Low Risk": 0, "Medium Risk": 1, "High Risk": 2, "Critical Risk": 3}
        )

    return df_retail, df_corp, df_claims, df_payments


def fit_actuarial_glms(df_item: pd.DataFrame):
    """Fit Poisson Frequency GLM and Gamma Severity GLM (log link)."""
    poisson_formula = (
        "Claim_Frequency ~ Age_scaled + BMI_scaled + Smoker_encoded + Income_Thousands + Dependents_scaled"
    )
    poisson_model = smf.glm(
        formula=poisson_formula,
        data=df_item,
        family=sm.families.Poisson(link=sm.families.links.Log()),
    ).fit(disp=False)
    df_item["Predicted_Freq"] = poisson_model.predict(df_item).clip(0, 10)

    claimants = df_item[df_item["Claim_Frequency"] > 0].copy()
    gamma_formula = "Sev_Amount ~ Age_scaled + BMI_scaled + Smoker_encoded + Income_Thousands"
    gamma_model = smf.glm(
        formula=gamma_formula,
        data=claimants,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    ).fit(disp=False)
    df_item["Predicted_Sev"] = gamma_model.predict(df_item).clip(5_000, 150_000)
    df_item["Expected_Loss"] = df_item["Predicted_Freq"] * df_item["Predicted_Sev"]
    return poisson_model, gamma_model


def run_portfolio_monte_carlo(
    freqs: np.ndarray,
    sevs: np.ndarray,
    n_simulations: int = 1000,
    sigma_ln: float = 0.20,
    seed: int = 42,
):
    """
    Collective risk Monte Carlo simulation over the full portfolio.
    For each policyholder i in each trial s:
        N_{i,s} ~ Poisson(lambda_i)
        M_{i,s} ~ Lognormal(mu = -0.5 * sigma^2, sigma = sigma_ln)   [E[M] = 1.0, mean-preserving]
        Loss_{i,s} = N_{i,s} * Predicted_Sev_i * M_{i,s}
    Also computes the uncentered lognormal(0, sigma_ln) variant for comparison.
    """
    rng = np.random.default_rng(seed)
    n_policies = len(freqs)
    mean_preserving = np.empty(n_simulations, dtype=np.float64)
    mu_centered = -0.5 * (sigma_ln ** 2)
    for s in range(n_simulations):
        counts = rng.poisson(freqs)
        mult = rng.lognormal(mu_centered, sigma_ln, n_policies)
        mean_preserving[s] = float(np.sum(counts * sevs * mult))
    return mean_preserving


def main():
    df_retail, df_corp, df_claims, df_payments = load_and_prepare_portfolios()

    # Fit GLMs per segment (matching utils.py) AND on unified portfolio
    p_ret, g_ret = fit_actuarial_glms(df_retail)
    p_corp, g_corp = fit_actuarial_glms(df_corp)

    common_cols = [
        "Age", "BMI", "Monthly_Income_GHS", "Premium_GHS", "Dependents", "Tenure_Months",
        "Claim_Frequency", "Claim_Severity", "Claim_Severity_encoded", "Sev_Amount",
        "Smoker", "Smoker_encoded", "Gender_encoded", "Income_Thousands",
        "Age_scaled", "BMI_scaled", "Dependents_scaled", "Income_per_Dependent",
        "Is_Obese", "Premium_Sqrt", "Monthly_Income_GHS_log",
        "Predicted_Freq", "Predicted_Sev", "Expected_Loss",
        "Risk_Score", "Risk_Category", "Risk_Category_encoded", "Portfolio_Type",
    ]
    df_combined = pd.concat([df_retail[common_cols], df_corp[common_cols]], ignore_index=True)

    # Fit unified GLMs for summary diagnostics
    p_all = smf.glm(
        "Claim_Frequency ~ Age_scaled + BMI_scaled + Smoker_encoded + Income_Thousands + Dependents_scaled",
        data=df_combined,
        family=sm.families.Poisson(link=sm.families.links.Log()),
    ).fit(disp=False)
    g_all = smf.glm(
        "Sev_Amount ~ Age_scaled + BMI_scaled + Smoker_encoded + Income_Thousands",
        data=df_combined[df_combined["Claim_Frequency"] > 0],
        family=sm.families.Gamma(link=sm.families.links.Log()),
    ).fit(disp=False)

    # VIF diagnostics
    vif_cols = ["Age_scaled", "BMI_scaled", "Income_Thousands", "Dependents_scaled", "Gender_encoded", "Smoker_encoded"]
    X_vif = sm.add_constant(df_combined[vif_cols].dropna())
    vif_map = {
        col: float(variance_inflation_factor(X_vif.values, i + 1))
        for i, col in enumerate(vif_cols)
    }

    # Financial & Solvency Waterfall (exact utils.get_financial_summary formulas)
    ret_billed = float(df_retail["Premium_GHS"].sum() * 12.0)
    ret_paid = float(df_retail[df_retail["Policy_Status"].isin(["Active", "Renewed"])]["Premium_GHS"].sum() * 12.0)
    ret_late = float(df_retail[df_retail["Policy_Status"].isin(["Pending Renewal", "Lapsed"])]["Premium_GHS"].sum() * 12.0)
    ret_woff = float(df_retail[df_retail["Policy_Status"] == "Cancelled"]["Premium_GHS"].sum() * 12.0)
    ret_receivable = ret_paid + ret_late
    ret_expected_claims = float(df_retail["Expected_Loss"].sum())
    ret_loss_ratio = (ret_expected_claims / ret_receivable) * 100.0
    ret_min_rate_mult = ret_expected_claims / ret_receivable

    corp_paid = float(df_payments[df_payments["Payment_Status"] == "Paid"]["Amount_GHS"].sum())
    corp_late = float(df_payments[df_payments["Payment_Status"] == "Late"]["Amount_GHS"].sum())
    corp_pending = float(df_payments[df_payments["Payment_Status"] == "Pending"]["Amount_GHS"].sum())
    corp_billed = corp_paid + corp_late + corp_pending
    corp_receivable = corp_paid + corp_late
    corp_approved_claims = float(df_claims[df_claims["Claim_Status"] == "Approved"]["Claim_Amount_GHS"].sum())
    corp_rejected_claims = float(df_claims[df_claims["Claim_Status"] == "Rejected"]["Claim_Amount_GHS"].sum())
    corp_loss_ratio = (corp_approved_claims / corp_receivable) * 100.0
    corp_min_rate_mult = corp_approved_claims / corp_receivable

    comb_billed = ret_billed + corp_billed
    comb_receivable = ret_receivable + corp_receivable
    comb_claims = ret_expected_claims + corp_approved_claims
    comb_loss_ratio = (comb_claims / comb_receivable) * 100.0

    # Monte Carlo Solvency Simulation (1,000 trials + 10,000-trial convergence validation)
    mc_1k = run_portfolio_monte_carlo(
        df_combined["Predicted_Freq"].values,
        df_combined["Predicted_Sev"].values,
        n_simulations=1_000,
        sigma_ln=0.20,
        seed=42,
    )
    mc_10k = run_portfolio_monte_carlo(
        df_combined["Predicted_Freq"].values,
        df_combined["Predicted_Sev"].values,
        n_simulations=10_000,
        sigma_ln=0.20,
        seed=42,
    )

    mc_mean_1k = float(mc_1k.mean())
    mc_sd_1k = float(mc_1k.std(ddof=1))
    mc_se_1k = mc_sd_1k / np.sqrt(len(mc_1k))
    mc_var95_1k = float(np.percentile(mc_1k, 95))
    mc_var99_1k = float(np.percentile(mc_1k, 99))

    mc_mean_10k = float(mc_10k.mean())
    mc_var99_10k = float(np.percentile(mc_10k, 99))

    # Shortfalls against Receivable (Paid+Late) AND against Total Billed
    shortfall_vs_receivable = mc_mean_1k - comb_receivable
    shortfall_vs_billed = mc_mean_1k - comb_billed
    solvency_var99_vs_receivable = mc_var99_1k - comb_receivable
    solvency_var99_vs_billed = mc_var99_1k - comb_billed

    # 4-Class XGBoost Classifier on full deduplicated Retail (50,000 policies, 70/15/15 stratified + train-only SMOTE)
    feature_cols = [
        "Age", "BMI", "Monthly_Income_GHS", "Premium_GHS", "Dependents", "Tenure_Months",
        "Claim_Frequency", "Claim_Severity_encoded", "Smoker_encoded",
        "Income_Thousands", "Age_scaled", "BMI_scaled", "Dependents_scaled",
        "Income_per_Dependent", "Is_Obese", "Premium_Sqrt", "Monthly_Income_GHS_log",
    ]
    X_ml = df_retail[feature_cols].copy()
    y_ml = df_retail["Risk_Category_encoded"].astype(int).copy()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_ml, y_ml, test_size=0.30, random_state=42, stratify=y_ml
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_s, y_train)

    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        eval_metric="mlogloss",
    )
    xgb.fit(X_train_bal, y_train_bal)

    y_val_pred = xgb.predict(X_val_s)
    y_test_pred = xgb.predict(X_test_s)
    y_test_prob = xgb.predict_proba(X_test_s)

    xgb_val_acc = float(accuracy_score(y_val, y_val_pred))
    xgb_test_acc = float(accuracy_score(y_test, y_test_pred))
    xgb_test_macro_f1 = float(f1_score(y_test, y_test_pred, average="macro"))
    xgb_test_weighted_f1 = float(f1_score(y_test, y_test_pred, average="weighted"))
    xgb_test_auc = float(roc_auc_score(y_test, y_test_prob, multi_class="ovr", average="weighted"))
    xgb_cm = confusion_matrix(y_test, y_test_pred)
    xgb_report = classification_report(
        y_test, y_test_pred, target_names=["Low Risk", "Medium Risk", "High Risk", "Critical Risk"], digits=4
    )

    # Isolation Forest Anomaly Audit on deduplicated Retail (50,000)
    iso_features = ["Age", "BMI", "Monthly_Income_GHS", "Premium_GHS", "Claim_Frequency", "Tenure_Months", "Dependents"]
    X_iso = StandardScaler().fit_transform(df_retail[iso_features])
    iso_preds = IsolationForest(contamination=0.01, random_state=42).fit_predict(X_iso)
    n_iso_outliers = int((iso_preds == -1).sum())
    n_abuse = int(((df_retail["Claim_Frequency"] >= 3) & (df_retail["Claim_Severity"].isin(["High", "Critical"]))).sum())
    n_early_churn = int(((df_retail["Tenure_Months"] <= 3) & (df_retail["Claim_Frequency"] >= 1) & (df_retail["Policy_Status"] == "Cancelled")).sum())

    # Generate high-res visual summary
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.2, 1.0]})
    fig.patch.set_facecolor("#0c0c12")

    # Left: Monte Carlo 1,000-trial loss distribution vs Receivable & 99% VaR
    ax1.set_facecolor("#12121b")
    mc_m = mc_1k / 1e6
    ax1.hist(mc_m, bins=32, color="#DC143C", alpha=0.78, edgecolor="#1e1e2c")
    ax1.axvline(mc_mean_1k / 1e6, color="#38bdf8", linestyle="--", linewidth=2.2, label=f"MC Mean: GHS {mc_mean_1k/1e6:.1f}M")
    ax1.axvline(mc_var99_1k / 1e6, color="#fbbf24", linestyle="-", linewidth=2.4, label=f"99% VaR: GHS {mc_var99_1k/1e6:.1f}M")
    ax1.set_title("Monte Carlo Aggregate Claims (1,000 Trials, N = 51,974)", color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Simulated Annual Portfolio Claims (GHS Millions)", color="#cbd5e1", fontsize=10.5)
    ax1.set_ylabel("Trial Frequency", color="#cbd5e1", fontsize=10.5)
    ax1.tick_params(colors="#cbd5e1")
    ax1.grid(axis="y", color="#27273a", linestyle="--", alpha=0.7)
    ax1.legend(facecolor="#181825", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9.5, loc="upper left")
    for s in ax1.spines.values():
        s.set_edgecolor("#334155")

    # Add solvency callout box on chart
    callout = (
        f"Combined Receivable: GHS {comb_receivable/1e6:.1f}M\n"
        f"Retail Loss Ratio: {ret_loss_ratio:.1f}% ({ret_min_rate_mult:.2f}x)\n"
        f"Corp Loss Ratio: {corp_loss_ratio:.1f}% ({corp_min_rate_mult:.2f}x)\n"
        f"Expected Shortfall (vs Recv): GHS {shortfall_vs_receivable/1e6:.1f}M"
    )
    ax1.text(
        0.97, 0.95, callout, transform=ax1.transAxes,
        ha="right", va="top", fontsize=8.8, color="#f8fafc",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#181825", edgecolor="#DC143C", alpha=0.92),
    )

    # Right: 4-Class XGBoost Held-Out Test Confusion Matrix
    ax2.set_facecolor("#12121b")
    cm_norm = xgb_cm / xgb_cm.sum(axis=1, keepdims=True)
    ax2.imshow(cm_norm, cmap="Reds", vmin=0.0, vmax=1.0)
    tier_labels = ["Low", "Medium", "High", "Critical"]
    ax2.set_xticks(range(4))
    ax2.set_yticks(range(4))
    ax2.set_xticklabels(tier_labels, color="#e2e8f0", fontsize=10, fontweight="bold")
    ax2.set_yticklabels(tier_labels, color="#e2e8f0", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Predicted Risk Tier", color="#cbd5e1", fontsize=10.5, labelpad=8)
    ax2.set_ylabel("Actual Risk Tier", color="#cbd5e1", fontsize=10.5, labelpad=8)
    ax2.set_title(f"XGBoost Held-Out Test Matrix (N = {len(y_test):,}, Acc = {xgb_test_acc:.2%})",
                  color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
    for i in range(4):
        for j in range(4):
            val = xgb_cm[i, j]
            pct = cm_norm[i, j] * 100
            txt_col = "#f8fafc" if cm_norm[i, j] > 0.45 else "#0f172a"
            ax2.text(j, i, f"{val:,}\n({pct:.1f}%)", ha="center", va="center",
                     color=txt_col, fontsize=9, fontweight="bold")
    for s in ax2.spines.values():
        s.set_edgecolor("#334155")

    fig.suptitle("Insurance Risk Decision-Support Platform — Reproducible Evaluation Summary (Synthetic Portfolio)",
                 color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    chart_path = ASSETS_DIR / "actuarial_evaluation.png"
    plt.savefig(chart_path, facecolor=fig.get_facecolor(), dpi=180)
    plt.close()

    summary = {
        "counts": {
            "retail_deduplicated": int(len(df_retail)),
            "corporate_employees": int(len(df_corp)),
            "combined_unique": int(len(df_combined)),
            "retail_claimants": int((df_retail["Claim_Frequency"] > 0).sum()),
            "combined_claimants": int((df_combined["Claim_Frequency"] > 0).sum()),
            "corporate_claims_rows": int(len(df_claims)),
        },
        "vif": vif_map,
        "poisson_glm_unified": {
            "deviance_over_df": float(p_all.deviance / p_all.df_resid),
            "params": {k: {"coef": float(p_all.params[k]), "z": float(p_all.tvalues[k]), "p": float(p_all.pvalues[k])} for k in p_all.params.index},
        },
        "gamma_glm_unified": {
            "n_claimants": int((df_combined["Claim_Frequency"] > 0).sum()),
            "params": {k: {"coef": float(g_all.params[k]), "z": float(g_all.tvalues[k]), "p": float(g_all.pvalues[k])} for k in g_all.params.index},
        },
        "financials_ghs": {
            "retail_billed": ret_billed,
            "retail_paid": ret_paid,
            "retail_late": ret_late,
            "retail_written_off": ret_woff,
            "retail_receivable": ret_receivable,
            "retail_expected_claims_glm": ret_expected_claims,
            "retail_loss_ratio_pct": ret_loss_ratio,
            "retail_min_rate_mult": ret_min_rate_mult,
            "corp_billed": corp_billed,
            "corp_paid": corp_paid,
            "corp_late": corp_late,
            "corp_pending": corp_pending,
            "corp_receivable": corp_receivable,
            "corp_approved_claims": corp_approved_claims,
            "corp_rejected_claims": corp_rejected_claims,
            "corp_loss_ratio_pct": corp_loss_ratio,
            "corp_min_rate_mult": corp_min_rate_mult,
            "combined_billed": comb_billed,
            "combined_receivable": comb_receivable,
            "combined_claims": comb_claims,
            "combined_loss_ratio_pct": comb_loss_ratio,
        },
        "monte_carlo_ghs": {
            "trials": 1000,
            "sigma_ln": 0.20,
            "mean_claims_1k": mc_mean_1k,
            "sd_claims_1k": mc_sd_1k,
            "mcse_1k": float(mc_se_1k),
            "mcse_rel_pct": float(mc_se_1k / mc_mean_1k * 100.0),
            "var95_1k": mc_var95_1k,
            "var99_1k": mc_var99_1k,
            "mean_claims_10k": mc_mean_10k,
            "var99_10k": mc_var99_10k,
            "rel_diff_mean_1k_vs_10k_pct": float(abs(mc_mean_1k - mc_mean_10k) / mc_mean_10k * 100.0),
            "rel_diff_var99_1k_vs_10k_pct": float(abs(mc_var99_1k - mc_var99_10k) / mc_var99_10k * 100.0),
            "expected_shortfall_vs_receivable": shortfall_vs_receivable,
            "expected_shortfall_vs_billed": shortfall_vs_billed,
            "solvency_reserve_var99_vs_receivable": solvency_var99_vs_receivable,
            "solvency_reserve_var99_vs_billed": solvency_var99_vs_billed,
        },
        "xgboost_4class_retail": {
            "train_size": int(len(X_train)),
            "train_smote_size": int(len(X_train_bal)),
            "val_size": int(len(X_val)),
            "test_size": int(len(X_test)),
            "val_accuracy": xgb_val_acc,
            "test_accuracy": xgb_test_acc,
            "test_macro_f1": xgb_test_macro_f1,
            "test_weighted_f1": xgb_test_weighted_f1,
            "test_roc_auc_ovr_weighted": xgb_test_auc,
            "confusion_matrix": xgb_cm.tolist(),
        },
        "anomaly_audit_retail": {
            "isolation_forest_outliers_1pct": n_iso_outliers,
            "claims_severity_abuse_3plus": n_abuse,
            "early_churn_claims": n_early_churn,
        },
    }

    print(json.dumps(summary, indent=2))
    print("\n=== XGBoost Held-Out Test Classification Report ===")
    print(xgb_report)
    print(f"Saved visual summary to: {chart_path}")


if __name__ == "__main__":
    main()
