import doubleml as dml
import numpy as np
from doubleml import DoubleMLData
from sklearn.ensemble import RandomForestRegressor

# Simulate data
rng: np.random.Generator = np.random.default_rng(42)
n: int = 1000

# Confounders (e.g., education, age)
X: np.ndarray = rng.standard_normal((n, 3))

# Treatment (job training: 0 or 1)
treatment: np.ndarray = (0.5 * X[:, 0] + rng.standard_normal(n) > 0).astype(int)

# Outcome (earnings) - true causal effect is 2.0
outcome: np.ndarray = 2.0 * treatment + X[:, 0] + 0.5 * X[:, 1] + rng.standard_normal(n)

# Prepare data for DoubleML
data: DoubleMLData = DoubleMLData.from_arrays(
    x=X,  # Confounders
    y=outcome,  # Outcome variable
    d=treatment,  # Treatment variable
)

# Specify ML models
ml_g: RandomForestRegressor = RandomForestRegressor()  # For outcome prediction
ml_m: RandomForestRegressor = RandomForestRegressor()  # For treatment prediction

# Run Double ML
dml_plr: dml.DoubleMLPLR = dml.DoubleMLPLR(data, ml_g, ml_m, n_folds=5)
dml_plr.fit()

# Results
print(f"n: {n}")
print(f"Estimated causal effect: {dml_plr.coef[0]:.3f}")
print(f"Standard error: {dml_plr.se[0]:.3f}")
print(
    f"95% CI: [{dml_plr.confint().iloc[0, 0]:.3f}, {dml_plr.confint().iloc[0, 1]:.3f}]"
)
