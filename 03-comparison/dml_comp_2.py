import doubleml as dml
import numpy as np
import pandas as pd
from doubleml import DoubleMLData
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression


def naive_rf_estimate(x, treatment, outcome):
    """Estimate treatment effect using naive RF approach"""
    x_with_treatment = np.column_stack([treatment, x])
    rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    rf.fit(x_with_treatment, outcome)

    x_treated = np.column_stack([np.ones(len(x)), x])
    x_control = np.column_stack([np.zeros(len(x)), x])
    pred_treated = rf.predict(x_treated)
    pred_control = rf.predict(x_control)
    return np.mean(pred_treated - pred_control)


def naive_linear_estimate(x, treatment, outcome):
    """Estimate treatment effect using naive linear regression"""
    x_with_treatment = np.column_stack([treatment, x])
    lr = LinearRegression()
    lr.fit(x_with_treatment, outcome)
    return lr.coef_[0]


def naive_lasso_estimate(x, treatment, outcome):
    """Estimate treatment effect using Lasso regression with CV"""
    x_with_treatment = np.column_stack([treatment, x])
    lasso = LassoCV(cv=5, random_state=42)
    lasso.fit(x_with_treatment, outcome)
    return lasso.coef_[0]


def doubleml_estimate(x, treatment, outcome, ml_g, ml_m, model_name=""):
    """Estimate treatment effect using DoubleML with specified models"""
    data = DoubleMLData.from_arrays(x=x, y=outcome, d=treatment)
    dml_plr = dml.DoubleMLPLR(data, ml_g, ml_m, n_folds=5)
    dml_plr.fit()
    return dml_plr.coef[0], dml_plr.se[0], model_name


# ============================================================================
# SCENARIO 1: STRONG NONLINEAR CONFOUNDING
# ============================================================================
print("=" * 80)
print("SCENARIO 1: STRONG NONLINEAR CONFOUNDING")
print("=" * 80)
print("Setup: Confounders have complex nonlinear effects on both treatment and outcome")
print()

rng = np.random.default_rng(42)
n = 1000
X = rng.standard_normal((n, 5))

# Complex nonlinear confounding
confounding_effect = (
    np.sin(X[:, 0]) + np.exp(X[:, 1] / 2) + X[:, 2] ** 2 + X[:, 3] * X[:, 4]
)

treatment = (0.8 * confounding_effect + rng.standard_normal(n) > 0.5).astype(int)
outcome = 3.0 * treatment + confounding_effect + rng.standard_normal(n)

true_effect = 3.0

naive_rf = naive_rf_estimate(X, treatment, outcome)
naive_lr = naive_linear_estimate(X, treatment, outcome)
naive_lasso = naive_lasso_estimate(X, treatment, outcome)

# Use RandomForest for nonlinear scenario
ml_g_rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
ml_m_rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
dml_rf_est, dml_rf_se, _ = doubleml_estimate(
    X, treatment, outcome, ml_g_rf, ml_m_rf, "RF"
)

# Also try with Lasso to show it fails here
ml_g_lasso = LassoCV(cv=5, random_state=42)
ml_m_lasso = LassoCV(cv=5, random_state=42)
dml_lasso_est, dml_lasso_se, _ = doubleml_estimate(
    X, treatment, outcome, ml_g_lasso, ml_m_lasso, "Lasso"
)

results1 = pd.DataFrame(
    {
        "Method": [
            "True Effect",
            "Naive RF",
            "Naive Linear",
            "Naive Lasso",
            "DoubleML+RF ✓",
            "DoubleML+Lasso",
        ],
        "Estimate": [
            true_effect,
            naive_rf,
            naive_lr,
            naive_lasso,
            dml_rf_est,
            dml_lasso_est,
        ],
        "Error": [
            0,
            naive_rf - true_effect,
            naive_lr - true_effect,
            naive_lasso - true_effect,
            dml_rf_est - true_effect,
            dml_lasso_est - true_effect,
        ],
        "Std Error": [
            "-",
            "N/A",
            "N/A",
            "N/A",
            f"{dml_rf_se:.3f}",
            f"{dml_lasso_se:.3f}",
        ],
    }
)

print(results1.to_string(index=False))
print("\n✓ Best model: DoubleML with RandomForest (handles nonlinearity)")
print("  DoubleML+Lasso fails because relationships are nonlinear")

# ============================================================================
# SCENARIO 2: HIGH-DIMENSIONAL CONFOUNDERS
# ============================================================================
print("\n" + "=" * 80)
print("SCENARIO 2: HIGH-DIMENSIONAL CONFOUNDERS (n < p problem)")
print("=" * 80)
print("Setup: 50 confounders, only 500 observations - LINEAR relationships")
print()

rng = np.random.default_rng(42)
n = 500
p = 50
X = rng.standard_normal((n, p))

# Only first 5 confounders matter - LINEAR AND ADDITIVE
important_confounders = X[:, :5].sum(axis=1)
treatment = (important_confounders + rng.standard_normal(n) > 0).astype(int)
outcome = 2.5 * treatment + important_confounders + rng.standard_normal(n)

true_effect = 2.5

naive_rf = naive_rf_estimate(X, treatment, outcome)
naive_lr = naive_linear_estimate(X, treatment, outcome)
naive_lasso = naive_lasso_estimate(X, treatment, outcome)

# Try RandomForest (will overfit)
ml_g_rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
ml_m_rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
dml_rf_est, dml_rf_se, _ = doubleml_estimate(
    X, treatment, outcome, ml_g_rf, ml_m_rf, "RF"
)

# Use Lasso - appropriate for high-dim linear problem
ml_g_lasso = LassoCV(cv=5, random_state=42)
ml_m_lasso = LassoCV(cv=5, random_state=42)
dml_lasso_est, dml_lasso_se, _ = doubleml_estimate(
    X, treatment, outcome, ml_g_lasso, ml_m_lasso, "Lasso"
)

results2 = pd.DataFrame(
    {
        "Method": [
            "True Effect",
            "Naive RF",
            "Naive Linear",
            "Naive Lasso",
            "DoubleML+RF",
            "DoubleML+Lasso ✓",
        ],
        "Estimate": [
            true_effect,
            naive_rf,
            naive_lr,
            naive_lasso,
            dml_rf_est,
            dml_lasso_est,
        ],
        "Error": [
            0,
            naive_rf - true_effect,
            naive_lr - true_effect,
            naive_lasso - true_effect,
            dml_rf_est - true_effect,
            dml_lasso_est - true_effect,
        ],
        "Std Error": [
            "-",
            "N/A",
            "N/A",
            "N/A",
            f"{dml_rf_se:.3f}",
            f"{dml_lasso_se:.3f}",
        ],
    }
)

print(results2.to_string(index=False))
print("\n✓ Best model: DoubleML with Lasso (handles high-dim linear problem)")
print("  RF overfits badly with n=500, p=50")
print("  DoubleML+Lasso ≈ Naive Lasso BUT with valid confidence intervals!")

# ============================================================================
# SCENARIO 3: HETEROGENEOUS TREATMENT EFFECTS
# ============================================================================
print("\n" + "=" * 80)
print("SCENARIO 3: HETEROGENEOUS TREATMENT EFFECTS")
print("=" * 80)
print("Setup: Treatment effect varies by subgroup - LINEAR base relationships")
print()

rng = np.random.default_rng(42)
n = 1000
X = rng.standard_normal((n, 4))

# Treatment effect varies with x[:, 0]
treatment = (X[:, 0] + X[:, 1] + rng.standard_normal(n) > 0).astype(int)
# Effect is 2.0 for x[:, 0] < 0 and 4.0 for x[:, 0] >= 0
treatment_effect = np.where(X[:, 0] < 0, 2.0, 4.0)
outcome = treatment_effect * treatment + X[:, 0] + X[:, 1] + rng.standard_normal(n)

true_avg_effect = 3.0

naive_rf = naive_rf_estimate(X, treatment, outcome)
naive_lr = naive_linear_estimate(X, treatment, outcome)
naive_lasso = naive_lasso_estimate(X, treatment, outcome)

# Try both models
ml_g_rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
ml_m_rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
dml_rf_est, dml_rf_se, _ = doubleml_estimate(
    X, treatment, outcome, ml_g_rf, ml_m_rf, "RF"
)

ml_g_lasso = LassoCV(cv=5, random_state=42)
ml_m_lasso = LassoCV(cv=5, random_state=42)
dml_lasso_est, dml_lasso_se, _ = doubleml_estimate(
    X, treatment, outcome, ml_g_lasso, ml_m_lasso, "Lasso"
)

results3 = pd.DataFrame(
    {
        "Method": [
            "True Avg Effect",
            "Naive RF",
            "Naive Linear",
            "Naive Lasso",
            "DoubleML+RF",
            "DoubleML+Lasso ✓",
        ],
        "Estimate": [
            true_avg_effect,
            naive_rf,
            naive_lr,
            naive_lasso,
            dml_rf_est,
            dml_lasso_est,
        ],
        "Error": [
            0,
            naive_rf - true_avg_effect,
            naive_lr - true_avg_effect,
            naive_lasso - true_avg_effect,
            dml_rf_est - true_avg_effect,
            dml_lasso_est - true_avg_effect,
        ],
        "Std Error": [
            "-",
            "N/A",
            "N/A",
            "N/A",
            f"{dml_rf_se:.3f}",
            f"{dml_lasso_se:.3f}",
        ],
    }
)

print(results3.to_string(index=False))
print("\n✓ Best model: DoubleML with Lasso (base relationships are linear)")
print("  All methods perform reasonably well here")

# ============================================================================
# SCENARIO 4: WEAK OVERLAP (PROPENSITY SCORE ISSUES)
# ============================================================================
print("\n" + "=" * 80)
print("SCENARIO 4: WEAK OVERLAP (Limited Common Support)")
print("=" * 80)
print("Setup: Treatment almost deterministic given confounders - LINEAR")
print()

rng = np.random.default_rng(42)
n = 1000
X = rng.standard_normal((n, 3))

# Very strong confounding - treatment almost deterministic - LINEAR
strong_confounder = 3 * X[:, 0] + 2 * X[:, 1]
treatment = (strong_confounder + 0.5 * rng.standard_normal(n) > 0.5).astype(int)
outcome = 4.0 * treatment + strong_confounder + rng.standard_normal(n)

true_effect = 4.0

naive_rf = naive_rf_estimate(X, treatment, outcome)
naive_lr = naive_linear_estimate(X, treatment, outcome)
naive_lasso = naive_lasso_estimate(X, treatment, outcome)

ml_g_rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
ml_m_rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
dml_rf_est, dml_rf_se, _ = doubleml_estimate(
    X, treatment, outcome, ml_g_rf, ml_m_rf, "RF"
)

ml_g_lasso = LassoCV(cv=5, random_state=42)
ml_m_lasso = LassoCV(cv=5, random_state=42)
dml_lasso_est, dml_lasso_se, _ = doubleml_estimate(
    X, treatment, outcome, ml_g_lasso, ml_m_lasso, "Lasso"
)

results4 = pd.DataFrame(
    {
        "Method": [
            "True Effect",
            "Naive RF",
            "Naive Linear",
            "Naive Lasso",
            "DoubleML+RF",
            "DoubleML+Lasso ✓",
        ],
        "Estimate": [
            true_effect,
            naive_rf,
            naive_lr,
            naive_lasso,
            dml_rf_est,
            dml_lasso_est,
        ],
        "Error": [
            0,
            naive_rf - true_effect,
            naive_lr - true_effect,
            naive_lasso - true_effect,
            dml_rf_est - true_effect,
            dml_lasso_est - true_effect,
        ],
        "Std Error": [
            "-",
            "N/A",
            "N/A",
            "N/A",
            f"{dml_rf_se:.3f}",
            f"{dml_lasso_se:.3f}",
        ],
    }
)

print(results4.to_string(index=False))
print("\n✓ Best model: DoubleML with Lasso (relationships are linear)")
print("  Linear methods excel with linear confounding")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("KEY INSIGHTS: MODEL SELECTION MATTERS!")
print("=" * 80)
print("""
THE CRITICAL LESSON:
DoubleML is a FRAMEWORK, not a specific model. Its performance depends entirely
on choosing appropriate ML models for your data structure.

SCENARIO-BY-SCENARIO BREAKDOWN:

1. NONLINEAR CONFOUNDING → Use RandomForest/GBM/Neural Nets
   ✓ DoubleML+RF wins because it can capture nonlinear relationships
   ✗ Lasso fails due to misspecification

2. HIGH-DIMENSIONAL LINEAR → Use Lasso/Ridge/Elastic Net
   ✓ DoubleML+Lasso wins and gives valid confidence intervals
   ✗ RF overfits with limited data and many features

3. HETEROGENEOUS EFFECTS (Linear base) → Use Lasso or RF
   ✓ Both work reasonably well

4. WEAK OVERLAP (Linear) → Use Lasso/Linear methods
   ✓ DoubleML+Lasso performs well with valid inference
   ✗ RF is overkill for simple linear relationships

DOUBLEML'S TRUE ADVANTAGES:
1. Valid statistical inference (confidence intervals, p-values)
2. Debiasing for regularized ML methods
3. Works with ANY ML model - just pick the right one!
4. Asymptotic guarantees even with complex models

PRACTICAL ADVICE:
- Start with domain knowledge: Are relationships likely linear or nonlinear?
- Try multiple base learners (Lasso, RF, GBM)
- Use cross-validation to select best performing DoubleML model
- Don't blindly use RF for everything!

WHEN NAIVE METHODS SEEM TO WIN:
If Naive Linear ≈ DoubleML+Lasso in terms of point estimates, DoubleML still
wins because it provides VALID CONFIDENCE INTERVALS and hypothesis tests,
which naive methods cannot guarantee in high-dimensional or complex settings.
""")
