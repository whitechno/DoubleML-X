DoubleML PLR Summary Comparison
===============================

**PLR** stands for **Partially Linear Regression**. The model assumes:
```
Y = θ·D + g(X) + ε, E[ε|D,X] = 0
D = m(X) + V,       E[V|X] = 0
```
Where:
- `Y` is the outcome
- `D` is the treatment
- `X` are confounders
- `θ` is the causal effect you want to estimate
- `g(X)` and `m(X)` are potentially complex, nonlinear functions

Neyman-orthogonal score / moment functions:
For the PLR model the default score is `partialling out`, i.e.,

<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">
  <mi>&#x3C8;</mi>
  <mo stretchy="false">(</mo>
  <mi>W</mi>
  <mo>;</mo>
  <mi>&#x3B8;</mi>
  <mo>,</mo>
  <mi>&#x3B7;</mi>
  <mo stretchy="false">)</mo>
  <mo>:=</mo>
  <mo stretchy="false">[</mo>
  <mi>Y</mi>
  <mo>&#x2212;</mo>
  <mi>&#x2113;</mi>
  <mo stretchy="false">(</mo>
  <mi>X</mi>
  <mo stretchy="false">)</mo>
  <mo>&#x2212;</mo>
  <mi>&#x3B8;</mi>
  <mo stretchy="false">(</mo>
  <mi>D</mi>
  <mo>&#x2212;</mo>
  <mi>m</mi>
  <mo stretchy="false">(</mo>
  <mi>X</mi>
  <mo stretchy="false">)</mo>
  <mo stretchy="false">)</mo>
  <mo stretchy="false">]</mo>
  <mo stretchy="false">[</mo>
  <mi>D</mi>
  <mo>&#x2212;</mo>
  <mi>m</mi>
  <mo stretchy="false">(</mo>
  <mi>X</mi>
  <mo stretchy="false">)</mo>
  <mo stretchy="false">]</mo>
  <mo>.</mo>
</math>

Note that with this score, we do not estimate `g(X)` directly, but the
conditional expectation of `Y` given `X`.

DoubleML uses a clever procedure that combines ML flexibility with causal
inference rigor:

### Step 1: Cross-Fitting

The data is split into K folds (default `n_folds=5`). For each fold:

**a) Predict the Outcome (ml_g)**
- Train RandomForest on other 4 folds to predict `Y` from `X` alone (ignoring
  treatment)
- Get predictions for the held-out fold: `Ŷ = ĝ(X)`
- Calculate residuals: `Ỹ = Y - Ŷ` (the part of outcome not explained by
  confounders)

**b) Predict the Treatment (ml_m)**
- Train RandomForest on other 4 folds to predict `D` from `X`
- Get predictions for the held-out fold: `D̂ = m̂(X)`
- Calculate residuals: `D̃ = D - D̂` (the part of treatment not explained by
  confounders)

### Step 2: Estimate Causal Effect

Now regress the outcome residuals on the treatment residuals:
```
Ỹ = θ·D̃ + error
```

Comparison of models on variations of simulated data
----------------------------------------------------

We compare the DoubleML estimators to naive linear regression, Lasso regression
and Random Forest regression for different scenarios of randomly generated data.
(See [dml_intro_1_sim](dml_intro_1_sim.ipynb) notebook.)

### Linear confounders

### Small number of covariates (7)

Base case
```text
n_obs: 1000, n_vars: 7, theta: 3.000
mX: linear, kxd: 5.000, gX: linear, kxy: 5.000
learner: LassoCV
             Method  Estimate  Error Score
        True Effect  3.000000      -     -
       DoubleML PLR  2.948507 -0.051 0.030
   Naive Linear Reg  2.944256 -0.056 0.999
    Naive Lasso Reg  3.979947  0.980 0.998
Naive Random Forest  2.990133 -0.010 1.000
```

RandomForestRegressor
```text
n_obs: 1000, n_vars: 7, theta: 3.000
mX: linear, kxd: 5.000, gX: linear, kxy: 5.000
learner: RandomForestRegressor
             Method  Estimate  Error Score
        True Effect  3.000000      -     -
       DoubleML PLR  3.614222  0.614 0.046
   Naive Linear Reg  2.944256 -0.056 0.999
    Naive Lasso Reg  3.979947  0.980 0.998
Naive Random Forest  3.005387  0.005 1.000
```
```text
n_obs: 10000, n_vars: 7, theta: 3.000
mX: linear, kxd: 5.000, gX: linear, kxy: 5.000
learner: RandomForestRegressor
             Method  Estimate Error Score
        True Effect  3.000000     -     -
       DoubleML PLR  3.247369 0.247 0.017
   Naive Linear Reg  3.005413 0.005 0.999
    Naive Lasso Reg  3.980847 0.981 0.998
Naive Random Forest  4.283780 1.284 1.000
```

Large `kx`
```text
n_obs: 1000, n_vars: 7, theta: 3.000
mX: linear, kxd: 50.000, gX: linear, kxy: 50.000
learner: LassoCV
             Method  Estimate  Error Score
        True Effect  3.000000      -     -
       DoubleML PLR  3.084713  0.085 0.027
   Naive Linear Reg  2.944256 -0.056 1.000
    Naive Lasso Reg  3.978368  0.978 1.000
Naive Random Forest  1.510961 -1.489 1.000
```
```text
n_obs: 10000, n_vars: 7, theta: 3.000
mX: linear, kxd: 50.000, gX: linear, kxy: 50.000
learner: LassoCV
             Method  Estimate Error Score
        True Effect  3.000000     -     -
       DoubleML PLR  3.203681 0.204 0.009
   Naive Linear Reg  3.005413 0.005 1.000
    Naive Lasso Reg  3.975215 0.975 1.000
Naive Random Forest  4.086492 1.086 1.000
```

Very large `kx`
```text
n_obs: 1000, n_vars: 7, theta: 3.000
mX: linear, kxd: 100.000, gX: linear, kxy: 100.000
learner: LassoCV
             Method  Estimate  Error Score
        True Effect  3.000000      -     -
       DoubleML PLR  3.391155  0.391 0.026
   Naive Linear Reg  2.944256 -0.056 1.000
    Naive Lasso Reg  3.978548  0.979 1.000
Naive Random Forest  4.222187  1.222 1.000
```
```text
n_obs: 10000, n_vars: 7, theta: 3.000
mX: linear, kxd: 100.000, gX: linear, kxy: 100.000
learner: LassoCV
             Method  Estimate Error Score
        True Effect  3.000000     -     -
       DoubleML PLR  3.487388 0.487 0.008
   Naive Linear Reg  3.005413 0.005 1.000
    Naive Lasso Reg  3.977023 0.977 1.000
Naive Random Forest  4.175550 1.176 1.000
```

Small `kx`
```text
n_obs: 1000, n_vars: 7, theta: 3.000
mX: linear, kxd: 0.100, gX: linear, kxy: 0.100
learner: LassoCV
             Method  Estimate  Error Score
        True Effect  3.000000      -     -
       DoubleML PLR  2.950708 -0.049 0.029
   Naive Linear Reg  2.944256 -0.056 0.910
    Naive Lasso Reg  2.942254 -0.058 0.910
Naive Random Forest  3.135758  0.136 0.985
```

Very small `kx`
```text
n_obs: 10000, n_vars: 7, theta: 3.000
mX: linear, kxd: 0.010, gX: linear, kxy: 0.010
learner: LassoCV
             Method  Estimate Error Score
        True Effect  3.000000     -     -
       DoubleML PLR  3.005565 0.006 0.010
   Naive Linear Reg  3.005413 0.005 0.900
    Naive Lasso Reg  3.000271 0.000 0.900
Naive Random Forest  3.053443 0.053 0.985
```

### Large number of covariates (100)

Base case
```text
n_obs: 1000, n_vars: 100, theta: 3.000
mX: linear, kxd: 5.000, gX: linear, kxy: 5.000
learner: LassoCV
             Method  Estimate Error Score
        True Effect  3.000000     -     -
       DoubleML PLR  3.004332 0.004 0.033
   Naive Linear Reg  3.012788 0.013 0.999
    Naive Lasso Reg  3.987473 0.987 0.998
Naive Random Forest  5.466047 2.466 1.000
```
```text
n_obs: 10000, n_vars: 100, theta: 3.000
mX: linear, kxd: 5.000, gX: linear, kxy: 5.000
learner: LassoCV
             Method  Estimate Error Score
        True Effect  3.000000     -     -
       DoubleML PLR  3.013924 0.014 0.010
   Naive Linear Reg  3.014204 0.014 0.999
    Naive Lasso Reg  3.982618 0.983 0.998
Naive Random Forest  3.783183 0.783 1.000
```

RandomForestRegressor
```text
n_obs: 1000, n_vars: 100, theta: 3.000
mX: linear, kxd: 5.000, gX: linear, kxy: 5.000
learner: RandomForestRegressor
             Method  Estimate Error Score
        True Effect  3.000000     -     -
       DoubleML PLR  3.830035 0.830 0.037
   Naive Linear Reg  3.012788 0.013 0.999
    Naive Lasso Reg  3.987473 0.987 0.998
Naive Random Forest  5.867625 2.868 1.000
```

Very large `kx`
```text
n_obs: 1000, n_vars: 100, theta: 3.000
mX: linear, kxd: 100.000, gX: linear, kxy: 100.000
learner: LassoCV
             Method  Estimate Error Score
        True Effect  3.000000     -     -
       DoubleML PLR  3.521192 0.521 0.026
   Naive Linear Reg  3.012788 0.013 1.000
    Naive Lasso Reg  3.978837 0.979 1.000
Naive Random Forest  4.509807 1.510 1.000
```
```text
n_obs: 10000, n_vars: 100, theta: 3.000
mX: linear, kxd: 100.000, gX: linear, kxy: 100.000
learner: LassoCV
             Method  Estimate Error Score
        True Effect  3.000000     -     -
       DoubleML PLR  3.443020 0.443 0.008
   Naive Linear Reg  3.014204 0.014 1.000
    Naive Lasso Reg  3.977138 0.977 1.000
Naive Random Forest  5.818222 2.818 1.000
```

Very large `kx` with RandomForestRegressor
```text
n_obs: 10000, n_vars: 100, theta: 3.000
mX: linear, kxd: 100.000, gX: linear, kxy: 100.000
learner: RandomForestRegressor
             Method  Estimate Error Score
        True Effect  3.000000     -     -
       DoubleML PLR  3.829435 0.829 0.022
   Naive Linear Reg  3.014204 0.014 1.000
    Naive Lasso Reg  3.977138 0.977 1.000
Naive Random Forest  5.767360 2.767 1.000
```

Very small `kx`
```text
n_obs: 1000, n_vars: 100, theta: 3.000
mX: linear, kxd: 0.010, gX: linear, kxy: 0.010
learner: LassoCV
             Method  Estimate  Error Score
        True Effect  3.000000      -     -
       DoubleML PLR  3.010211  0.010 0.034
   Naive Linear Reg  3.012788  0.013 0.900
    Naive Lasso Reg  2.942909 -0.057 0.890
Naive Random Forest  3.456666  0.457 0.982
```
```text
n_obs: 10000, n_vars: 100, theta: 3.000
mX: linear, kxd: 0.010, gX: linear, kxy: 0.010
learner: LassoCV
             Method  Estimate  Error Score
        True Effect  3.000000      -     -
       DoubleML PLR  3.014233  0.014 0.010
   Naive Linear Reg  3.014204  0.014 0.902
    Naive Lasso Reg  2.989437 -0.011 0.901
Naive Random Forest  3.053540  0.054 0.986
```

Very small `kxd` and very large `kxy`
```text
n_obs: 1000, n_vars: 100, theta: 3.000
mX: linear, kxd: 0.010, gX: linear, kxy: 100.000
learner: LassoCV
             Method  Estimate  Error Score
        True Effect  3.000000      -     -
       DoubleML PLR  3.007649  0.008 0.038
   Naive Linear Reg  3.012788  0.013 1.000
    Naive Lasso Reg  1.969895 -1.030 1.000
Naive Random Forest  0.147536 -2.852 0.989
```

Very large `kxd` and very small `kxy`
```text
n_obs: 1000, n_vars: 100, theta: 3.000
mX: linear, kxd: 100.000, gX: linear, kxy: 0.010
learner: LassoCV
             Method  Estimate  Error Score
        True Effect  3.000000      -     -
       DoubleML PLR  3.026120  0.026 0.023
   Naive Linear Reg  3.012788  0.013 1.000
    Naive Lasso Reg  2.984176 -0.016 1.000
Naive Random Forest  3.806502  0.807 1.000
```

### Quadratic confounders

### Large number of covariates (100)

Base case
```text
n_obs: 1000, n_vars: 100, theta: 3.000
mX: quadratic, kxd: 5.000, gX: quadratic, kxy: 5.000
learner: LassoCV
             Method  Estimate  Error Score
        True Effect  3.000000      -     -
       DoubleML PLR  3.993272  0.993 0.004
   Naive Linear Reg  3.994126  0.994 0.999
    Naive Lasso Reg  3.986735  0.987 0.999
Naive Random Forest  2.748699 -0.251 0.999
```
```text
n_obs: 10000, n_vars: 100, theta: 3.000
mX: quadratic, kxd: 5.000, gX: quadratic, kxy: 5.000
learner: LassoCV
             Method  Estimate Error Score
        True Effect  3.000000     -     -
       DoubleML PLR  3.992640 0.993 0.001
   Naive Linear Reg  3.992713 0.993 0.999
    Naive Lasso Reg  3.988645 0.989 0.999
Naive Random Forest  3.231572 0.232 1.000
```

RandomForestRegressor
```text
n_obs: 1000, n_vars: 100, theta: 3.000
mX: quadratic, kxd: 5.000, gX: quadratic, kxy: 5.000
learner: RandomForestRegressor
             Method  Estimate  Error Score
        True Effect  3.000000      -     -
       DoubleML PLR  3.947918  0.948 0.043
   Naive Linear Reg  3.994126  0.994 0.999
    Naive Lasso Reg  3.986735  0.987 0.999
Naive Random Forest  2.634946 -0.365 0.999
```
```text
n_obs: 10000, n_vars: 100, theta: 3.000
mX: quadratic, kxd: 5.000, gX: quadratic, kxy: 5.000
learner: RandomForestRegressor
             Method  Estimate Error Score
        True Effect  3.000000     -     -
       DoubleML PLR  3.771949 0.772 0.023
   Naive Linear Reg  3.992713 0.993 0.999
    Naive Lasso Reg  3.988645 0.989 0.999
Naive Random Forest  3.283218 0.283 1.000
```

