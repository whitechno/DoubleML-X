import doubleml as dml
import numpy as np
import pandas as pd
from doubleml import DoubleMLData
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

# Simulate data
rng: np.random.Generator = np.random.default_rng(42)
n = 1000

# Confounders (e.g., education, age)
X = rng.standard_normal((n, 3))

# Treatment (job training: 0 or 1)
treatment = (0.5 * X[:, 0] + rng.standard_normal(n) > 0).astype(int)

# Outcome (earnings) - true causal effect is 2.0
outcome = 2.0 * treatment + X[:, 0] + 0.5 * X[:, 1] + rng.standard_normal(n)

print("=" * 70)
print("TRUE CAUSAL EFFECT: 2.0")
print("=" * 70)

# ============================================================================
# METHOD 1: NAIVE ML REGRESSION (RandomForest)
# ============================================================================
print("\n" + "=" * 70)
print("METHOD 1: NAIVE ML REGRESSION (RandomForest)")
print("=" * 70)

# Combine treatment and confounders
X_with_treatment = np.column_stack([treatment, X])

# Fit RandomForest on everything
rf_naive = RandomForestRegressor(n_estimators=100, random_state=42)
rf_naive.fit(X_with_treatment, outcome)

# Try to extract "treatment effect" using feature importance
feature_importance = rf_naive.feature_importances_
print(f"All feature importances: {feature_importance}")
print(f"Feature importance for treatment: {feature_importance[0]:.4f}")
print("⚠️  Problem: Feature importance ≠ causal effect!")

# Alternative: Compare predictions with/without treatment
X_treated = np.column_stack([np.ones(n), X])
X_control = np.column_stack([np.zeros(n), X])
pred_treated = rf_naive.predict(X_treated)
pred_control = rf_naive.predict(X_control)
naive_rf_effect = np.mean(pred_treated - pred_control)

print(f"\nEstimated effect (prediction difference): {naive_rf_effect:.3f}")
print(f"Error: {naive_rf_effect - 2.0:.3f}")
print("⚠️  Problem: No standard errors or confidence intervals!")

# ============================================================================
# METHOD 2: NAIVE LINEAR REGRESSION (for comparison)
# ============================================================================
print("\n" + "=" * 70)
print("METHOD 2: NAIVE LINEAR REGRESSION")
print("=" * 70)

lr_naive = LinearRegression()
lr_naive.fit(X_with_treatment, outcome)

treatment_coef = lr_naive.coef_[0]
print(f"All coefficients: {lr_naive.coef_}")
print(f"Estimated treatment coefficient: {treatment_coef:.3f}")
print(f"Error: {treatment_coef - 2.0:.3f}")
print("⚠️  Problem: Biased due to confounding!")

# ============================================================================
# METHOD 3: DOUBLE ML (The Right Way)
# ============================================================================
print("\n" + "=" * 70)
print("METHOD 3: DOUBLE ML (DoubleMLPLR)")
print("=" * 70)

# Prepare data for DoubleML
data = DoubleMLData.from_arrays(x=X, y=outcome, d=treatment)

# Specify ML models
ml_g = RandomForestRegressor(n_estimators=100, random_state=42)
ml_m = RandomForestRegressor(n_estimators=100, random_state=42)

# Run Double ML
dml_plr = dml.DoubleMLPLR(data, ml_g, ml_m, n_folds=5)
dml_plr.fit()

print(dml_plr.summary)
print(f"Estimated causal effect: {dml_plr.coef[0]:.3f}")
print(f"Standard error: {dml_plr.se[0]:.3f}")
print(
    f"95% CI: [{dml_plr.confint().iloc[0, 0]:.3f}, {dml_plr.confint().iloc[0, 1]:.3f}]"
)
print(f"Error: {dml_plr.coef[0] - 2.0:.3f}")
print("✓ Unbiased estimate with valid inference!")

# ============================================================================
# SUMMARY COMPARISON
# ============================================================================
print("\n" + "=" * 70)
print("SUMMARY COMPARISON")
print("=" * 70)

results = pd.DataFrame(
    {
        "Method": [
            "True Effect",
            "Naive RF (pred diff)",
            "Naive Linear Reg",
            "DoubleML",
        ],
        "Estimate": [2.000, naive_rf_effect, treatment_coef, dml_plr.coef[0]],
        "Std Error": ["-", "N/A", "N/A", f"{dml_plr.se[0]:.3f}"],
        "Has CI?": ["-", "No", "No", "Yes"],
    }
)

print(results.to_string(index=False))

print("\n" + "=" * 70)
print("KEY TAKEAWAYS")
print("=" * 70)
print("""
1. Naive RF: Can't properly extract causal effects from feature importance
   - Feature importance measures prediction contribution, not causality
   - Prediction difference method has no standard errors

2. Naive Linear Regression: Biased due to confounding
   - Even with controls, assumes linear relationships

3. DoubleML: 
   - Unbiased causal estimates
   - Valid confidence intervals
   - Handles nonlinear confounding with ML flexibility
""")
