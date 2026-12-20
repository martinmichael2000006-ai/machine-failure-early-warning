# EDA & cleaning findings (auto-generated)

## 1. Data understanding
- shape: (10000, 14)
- dtypes:
|                         | dtype   |
|:------------------------|:--------|
| UDI                     | int64   |
| Product ID              | str     |
| Type                    | str     |
| Air temperature [K]     | float64 |
| Process temperature [K] | float64 |
| Rotational speed [rpm]  | int64   |
| Torque [Nm]             | float64 |
| Tool wear [min]         | int64   |
| Machine failure         | int64   |
| TWF                     | int64   |
| HDF                     | int64   |
| PWF                     | int64   |
| OSF                     | int64   |
| RNF                     | int64   |
- random records:
|   UDI | Product ID   | Type   |   Air temperature [K] |   Process temperature [K] |   Rotational speed [rpm] |   Torque [Nm] |   Tool wear [min] |   Machine failure |   TWF |   HDF |   PWF |   OSF |   RNF |
|------:|:-------------|:-------|----------------------:|--------------------------:|-------------------------:|--------------:|------------------:|------------------:|------:|------:|------:|------:|------:|
|  9954 | L57133       | L      |                 298.1 |                     307.8 |                     1565 |          35.3 |               119 |                 0 |     0 |     0 |     0 |     0 |     0 |
|  3851 | M18710       | M      |                 302.3 |                     311   |                     1421 |          41.3 |               182 |                 0 |     0 |     0 |     0 |     0 |     0 |
|  4963 | M19822       | M      |                 304   |                     312.7 |                     1456 |          51.2 |               160 |                 0 |     0 |     0 |     0 |     0 |     0 |
|  3887 | L51066       | L      |                 302.4 |                     311.3 |                     1392 |          50.5 |                51 |                 0 |     0 |     0 |     0 |     0 |     0 |
|  5438 | M20297       | M      |                 302.9 |                     312.6 |                     1394 |          46.4 |                82 |                 0 |     0 |     0 |     0 |     0 |     0 |
- describe():
|                         |   count |    mean |     std |    min |     25% |    50% |     75% |     max |
|:------------------------|--------:|--------:|--------:|-------:|--------:|-------:|--------:|--------:|
| UDI                     |   10000 | 5000.5  | 2886.9  |    1   | 2500.75 | 5000.5 | 7500.25 | 10000   |
| Air temperature [K]     |   10000 |  300    |    2    |  295.3 |  298.3  |  300.1 |  301.5  |   304.5 |
| Process temperature [K] |   10000 |  310.01 |    1.48 |  305.7 |  308.8  |  310.1 |  311.1  |   313.8 |
| Rotational speed [rpm]  |   10000 | 1538.78 |  179.28 | 1168   | 1423    | 1503   | 1612    |  2886   |
| Torque [Nm]             |   10000 |   39.99 |    9.97 |    3.8 |   33.2  |   40.1 |   46.8  |    76.6 |
| Tool wear [min]         |   10000 |  107.95 |   63.65 |    0   |   53    |  108   |  162    |   253   |
| Machine failure         |   10000 |    0.03 |    0.18 |    0   |    0    |    0   |    0    |     1   |
| TWF                     |   10000 |    0    |    0.07 |    0   |    0    |    0   |    0    |     1   |
| HDF                     |   10000 |    0.01 |    0.11 |    0   |    0    |    0   |    0    |     1   |
| PWF                     |   10000 |    0.01 |    0.1  |    0   |    0    |    0   |    0    |     1   |
| OSF                     |   10000 |    0.01 |    0.1  |    0   |    0    |    0   |    0    |     1   |
| RNF                     |   10000 |    0    |    0.04 |    0   |    0    |    0   |    0    |     1   |
- unique counts:
|                         |   unique |
|:------------------------|---------:|
| UDI                     |    10000 |
| Product ID              |    10000 |
| Type                    |        3 |
| Air temperature [K]     |       93 |
| Process temperature [K] |       82 |
| Rotational speed [rpm]  |      941 |
| Torque [Nm]             |      577 |
| Tool wear [min]         |      246 |
| Machine failure         |        2 |
| TWF                     |        2 |
| HDF                     |        2 |
| PWF                     |        2 |
| OSF                     |        2 |
| RNF                     |        2 |
- target balance (Machine failure):
|   Machine failure |   share |
|------------------:|--------:|
|                 0 |  0.9661 |
|                 1 |  0.0339 |
- IDs (['UDI', 'Product ID']) are identifiers -> excluded. Failure-mode flags ['TWF', 'HDF', 'PWF', 'OSF', 'RNF'] define the target (Machine failure = any of them) -> **target leakage**, excluded from features (used only for error analysis).

## 2. Cleaning - before/after
|                                  |   before |   after |
|:---------------------------------|---------:|--------:|
| rows                             |    10000 |   10000 |
| columns                          |       14 |      14 |
| missing cells (features+target)  |        0 |       0 |
| duplicate rows (features+target) |        0 |       0 |
| duplicate UDI                    |        0 |       0 |
| invalid Type values              |        0 |       0 |
| values outside physical range    |        0 |       0 |
| process temp <= air temp         |        0 |       0 |
- rows removed: 0

### Outliers (IQR / Z-score)
|                         |   IQR outliers |   |Z|>3 |   skew |   kurtosis |   failure rate among outliers |
|:------------------------|---------------:|--------:|-------:|-----------:|------------------------------:|
| Air temperature [K]     |              0 |       0 |   0.11 |      -0.84 |                       nan     |
| Process temperature [K] |              0 |       0 |   0.02 |      -0.5  |                       nan     |
| Rotational speed [rpm]  |            418 |     164 |   1.99 |       7.39 |                         0.084 |
| Torque [Nm]             |             69 |      25 |  -0.01 |      -0.01 |                         0.899 |
| Tool wear [min]         |              0 |       0 |   0.03 |      -1.17 |                       nan     |
- overall failure rate: 0.034. **Decision: keep all outliers** - they are physically valid values, and extreme torque/speed/wear are exactly where failures happen; deleting them would remove the signal. Scaling is fitted on train only and tree models are insensitive to them.

## 3. EDA
### Group summaries
Failure rate by Type:
| Type   |   count |   failure_rate |
|:-------|--------:|---------------:|
| H      |    1003 |         0.0209 |
| L      |    6000 |         0.0392 |
| M      |    2997 |         0.0277 |
Failure rate by tool-wear bin:
| wear_bin    |   count |   mean |
|:------------|--------:|-------:|
| (-1, 50]    |    2396 | 0.0217 |
| (50, 100]   |    2271 | 0.0233 |
| (100, 150]  |    2295 | 0.0218 |
| (150, 200]  |    2276 | 0.029  |
| (200, 1000] |     762 | 0.1549 |
Failure rate by torque quintile:
| torque_bin    |   count |   mean |
|:--------------|--------:|-------:|
| (3.799, 31.4] |    2002 | 0.0235 |
| (31.4, 37.5]  |    2012 | 0.0045 |
| (37.5, 42.7]  |    2018 | 0.0059 |
| (42.7, 48.3]  |    1985 | 0.0217 |
| (48.3, 76.6]  |    1983 | 0.115  |
Mean of each feature, no-failure(0) vs failure(1):
|                         |       0 |       1 |
|:------------------------|--------:|--------:|
| Air temperature [K]     |  299.97 |  300.89 |
| Process temperature [K] |  310    |  310.29 |
| Rotational speed [rpm]  | 1540.26 | 1496.49 |
| Torque [Nm]             |   39.63 |   50.17 |
| Tool wear [min]         |  106.69 |  143.78 |
| Temp diff [K]           |   10.02 |    9.4  |
| Power [W]               | 6244.55 | 7282.82 |
| Wear x Torque           | 4213.84 | 7187.94 |
### Multicollinearity (VIF)
raw inputs:
|                         |   VIF |
|:------------------------|------:|
| Air temperature [K]     |  4.3  |
| Process temperature [K] |  4.3  |
| Rotational speed [rpm]  |  4.27 |
| Torque [Nm]             |  4.27 |
| Tool wear [min]         |  1    |
raw + engineered:
|                         |    VIF |
|:------------------------|-------:|
| Air temperature [K]     | inf    |
| Process temperature [K] | inf    |
| Rotational speed [rpm]  |   5.8  |
| Torque [Nm]             |  51.68 |
| Tool wear [min]         |  17.09 |
| Temp diff [K]           | inf    |
| Power [W]               |  32.45 |
| Wear x Torque           |  19.92 |
### Quality checks
- process temp <= air temp: 0
- zero/negative torque: 0
- tool wear > 240 min: 11
- Machine failure=1 but no failure-mode flag: 9
- failure-mode flag set but Machine failure=0: 18
- Type shares (rare-category check): {'L': 0.6, 'M': 0.3, 'H': 0.1}

## 4. Evidence-based findings
1. **Class imbalance.** Only 3.4% of rows are failures (339 of 10000), so accuracy is misleading (always predicting 'no failure' is 96.6% accurate). Use PR-AUC/recall/F1, stratified splits, and class weights as a tuned option.
2. **Failures concentrate in specific operating regimes, not one feature.** 34% of failures have temperature-difference < 8.6 K with speed < 1380 rpm (heat-dissipation regime; this regime holds 1.1% of all rows); 28% have mechanical power outside 3.5-9 kW (rows in that regime: 0.9%). See fig 05/07: raw features overlap heavily, which motivates the engineered features.
3. **Engineered features separate the classes better than raw ones.** Correlation with the target: Air temperature [K] +0.08, Process temperature [K] +0.04, Rotational speed [rpm] -0.04, Torque [Nm] +0.19, Tool wear [min] +0.11, Temp diff [K] -0.11, Power [W] +0.18, Wear x Torque +0.19. Raw torque/speed are individually weak; the products/differences carry domain meaning (power, overstrain = wear x torque, heat difference).
4. **Tool wear has a threshold effect, Type a small one.** Failure rate is 15.5% when wear exceeds 200 min versus 2.4% below it; by Type: H 2.1%, L 3.9%, M 2.8%. The rarest Type (H, 10.0% of rows) has few failures, so per-Type estimates are unstable - avoid over-reading them.
5. **Collinearity.** Raw-input VIF max = 4.3 (air/process temperature are correlated); after adding engineered features the VIF is infinite for the temperature trio (Temp diff = Process - Air exactly) and up to 52 for the rest (expected: engineered features are deterministic functions of raw inputs). It hurts coefficient interpretation in logistic regression (use regularization), not tree models.

### What each figure shows
01 distributions (rpm right-skewed, others ~normal) | 02 boxplots (spread/outliers) | 03 class balance and Type vs failure | 04 correlation heatmap (engineered vs raw) | 05 speed-vs-torque, failures at the extremes | 06 features vs target | 07 power vs wear | 08 pairplot (sample).

### Risks for feature design
Leakage (failure-mode columns), synthetic-data artefacts (hard thresholds a real plant would not show), very few positives -> unstable CV; engineered thresholds come from the dataset documentation, so results are optimistic compared with a real deployment.