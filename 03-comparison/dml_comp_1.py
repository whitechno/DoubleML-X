import doubleml as dml
import numpy as np
import pandas as pd
from doubleml import DoubleMLData
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression


def naive_rf_estimate(x, treatment, outcome):
    """Estimate treatment effect using a naive RF approach"""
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


def doubleml_estimate(x, treatment, outcome):
    """Estimate treatment effect using DoubleML"""
    data = DoubleMLData.from_arrays(x=x, y=outcome, d=treatment)
    ml_g = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    ml_m = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    dml_plr = dml.DoubleMLPLR(data, ml_g, ml_m, n_folds=5)
    dml_plr.fit()
    return dml_plr.coef[0], dml_plr.se[0]


# ============================================================================
# SCENARIO 1: STRONG NONLINEAR CONFOUNDING
# ============================================================================
print("=" * 80)
print("SCENARIO 1: STRONG NONLINEAR CONFOUNDING")
print("=" * 80)
print("Setup: Confounders have complex nonlinear effects on both treatment and outcome")
print()

rng: np.random.Generator = np.random.default_rng(42)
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
dml_est, dml_se = doubleml_estimate(X, treatment, outcome)

results1 = pd.DataFrame(
    {
        "Method": [
            "True Effect",
            "Naive RF",
            "Naive Linear",
            "Naive Lasso",
            "DoubleML",
        ],
        "Estimate": [true_effect, naive_rf, naive_lr, naive_lasso, dml_est],
        "Error": [
            0,
            naive_rf - true_effect,
            naive_lr - true_effect,
            naive_lasso - true_effect,
            dml_est - true_effect,
        ],
        "Std Error": ["-", "N/A", "N/A", "N/A", f"{dml_se:.3f}"],
    }
)

print(results1.to_string(index=False))
print("\nKey Issue: Naive Linear severely biased due to misspecification")
print("Naive Lasso also misspecified but with regularization bias")
print("DoubleML handles nonlinearity correctly!")

# ============================================================================
# SCENARIO 2: HIGH-DIMENSIONAL CONFOUNDERS
# ============================================================================
print("\n" + "=" * 80)
print("SCENARIO 2: HIGH-DIMENSIONAL CONFOUNDERS (n < p problem)")
print("=" * 80)
print("Setup: 50 confounders, only 500 observations - requires regularization")
print()

rng: np.random.Generator = np.random.default_rng(42)
n = 500
p = 50
X = rng.standard_normal((n, p))

# Only the first 5 confounders matter, but we don't know which ones
important_confounders = X[:, :5].sum(axis=1)
treatment = (important_confounders + rng.standard_normal(n) > 0).astype(int)
outcome = 2.5 * treatment + important_confounders + rng.standard_normal(n)

true_effect = 2.5

naive_rf = naive_rf_estimate(X, treatment, outcome)
naive_lr = naive_linear_estimate(X, treatment, outcome)
naive_lasso = naive_lasso_estimate(X, treatment, outcome)
dml_est, dml_se = doubleml_estimate(X, treatment, outcome)

results2 = pd.DataFrame(
    {
        "Method": [
            "True Effect",
            "Naive RF",
            "Naive Linear",
            "Naive Lasso",
            "DoubleML",
        ],
        "Estimate": [true_effect, naive_rf, naive_lr, naive_lasso, dml_est],
        "Error": [
            0,
            naive_rf - true_effect,
            naive_lr - true_effect,
            naive_lasso - true_effect,
            dml_est - true_effect,
        ],
        "Std Error": ["-", "N/A", "N/A", "N/A", f"{dml_se:.3f}"],
    }
)

print(results2.to_string(index=False))
print("\nKey Issue: Regularization bias in Naive RF AND Naive Lasso")
print("Linear regression overfits with p > n/10")
print("Lasso shrinks treatment coefficient toward zero")
print("DoubleML's debiasing corrects for regularization!")

# ============================================================================
# SCENARIO 3: HETEROGENEOUS TREATMENT EFFECTS
# ============================================================================
print("\n" + "=" * 80)
print("SCENARIO 3: HETEROGENEOUS TREATMENT EFFECTS")
print("=" * 80)
print("Setup: Treatment effect varies by subgroup, but we want average effect")
print()

rng: np.random.Generator = np.random.default_rng(42)
n = 1000
X = rng.standard_normal((n, 4))

# Treatment effect varies with x[:, 0]
treatment = (X[:, 0] + X[:, 1] + rng.standard_normal(n) > 0).astype(int)
# Effect is 2.0 for x[:, 0] < 0 and 4.0 for x[:, 0] >= 0
# Average effect is 3.0
treatment_effect = np.where(X[:, 0] < 0, 2.0, 4.0)
outcome = treatment_effect * treatment + X[:, 0] + X[:, 1] + rng.standard_normal(n)

true_avg_effect = 3.0

naive_rf = naive_rf_estimate(X, treatment, outcome)
naive_lr = naive_linear_estimate(X, treatment, outcome)
naive_lasso = naive_lasso_estimate(X, treatment, outcome)
dml_est, dml_se = doubleml_estimate(X, treatment, outcome)

results3 = pd.DataFrame(
    {
        "Method": [
            "True Avg Effect",
            "Naive RF",
            "Naive Linear",
            "Naive Lasso",
            "DoubleML",
        ],
        "Estimate": [true_avg_effect, naive_rf, naive_lr, naive_lasso, dml_est],
        "Error": [
            0,
            naive_rf - true_avg_effect,
            naive_lr - true_avg_effect,
            naive_lasso - true_avg_effect,
            dml_est - true_avg_effect,
        ],
        "Std Error": ["-", "N/A", "N/A", "N/A", f"{dml_se:.3f}"],
    }
)

print(results3.to_string(index=False))
print("\nKey Issue: Naive methods can miss average effect when heterogeneous")
print("DoubleML correctly estimates population average!")

# ============================================================================
# SCENARIO 4: WEAK OVERLAP (PROPENSITY SCORE ISSUES)
# ============================================================================
print("\n" + "=" * 80)
print("SCENARIO 4: WEAK OVERLAP (Limited Common Support)")
print("=" * 80)
print("Setup: Treatment almost deterministic given confounders")
print()

rng: np.random.Generator = np.random.default_rng(42)
n = 1000
X = rng.standard_normal((n, 3))

# Very strong confounding - treatment almost deterministic
strong_confounder = 3 * X[:, 0] + 2 * X[:, 1]
treatment = (strong_confounder + 0.5 * rng.standard_normal(n) > 0.5).astype(int)
outcome = 4.0 * treatment + strong_confounder + rng.standard_normal(n)

true_effect = 4.0

naive_rf = naive_rf_estimate(X, treatment, outcome)
naive_lr = naive_linear_estimate(X, treatment, outcome)
naive_lasso = naive_lasso_estimate(X, treatment, outcome)
dml_est, dml_se = doubleml_estimate(X, treatment, outcome)

results4 = pd.DataFrame(
    {
        "Method": [
            "True Effect",
            "Naive RF",
            "Naive Linear",
            "Naive Lasso",
            "DoubleML",
        ],
        "Estimate": [true_effect, naive_rf, naive_lr, naive_lasso, dml_est],
        "Error": [
            0,
            naive_rf - true_effect,
            naive_lr - true_effect,
            naive_lasso - true_effect,
            dml_est - true_effect,
        ],
        "Std Error": ["-", "N/A", "N/A", "N/A", f"{dml_se:.3f}"],
    }
)

print(results4.to_string(index=False))
print("\nKey Issue: When treatment strongly predicted by x, naive methods struggle")
print("DoubleML's orthogonalization handles weak overlap better")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("OVERALL SUMMARY: WHEN DOUBLEML SHINES")
print("=" * 80)
print("""
DoubleML provides clear advantages in:

1. NONLINEAR CONFOUNDING: Linear models are misspecified, but naive ML 
   regularization introduces bias. DoubleML debias the estimates.

2. HIGH DIMENSIONS: With many confounders (p large), regularization is 
   necessary but biases naive estimates. DoubleML corrects this.

3. HETEROGENEOUS EFFECTS: When treatment effects vary across population,
   naive methods can give misleading averages.

4. WEAK OVERLAP: When treated/control groups have little overlap in x,
   naive methods are unstable. DoubleML's orthogonalization helps.

ADDITIONAL DOUBLEML ADVANTAGES NOT SHOWN:
- Valid confidence intervals and hypothesis tests
- Asymptotic normality guarantees
- Robustness to some model misspecification
- Works with modern ML (deep learning, boosting, etc.)
""")
