# Parallel-trends check (pre-treatment placebo)

DiD computed on the **pre-treatment** interval T-6 -> T-1 (both before adoption). Under parallel trends this should be ~0; a **95% CI excluding 0 means the arms were already diverging before treatment**, so the post-treatment DiD for that metric is not cleanly causal.

**Caveats:** (1) non-rejection here is *failure to reject*, not proof of parallel trends. (2) Bootstrap CIs on order-statistic (max CC) and median (churn) metrics are unstable, so read those qualitatively.

| Metric | n | Placebo DiD (T-6->T-1) [95% CI] | Parallel trends |
|---|---|---|---|
| Avg. cyclomatic complexity | 544 | -0.05 [-0.12, 0.00] | ok (CI incl. 0) |
| Max cyclomatic complexity | 544 | 2.42 [-0.03, 4.60] | ok (CI incl. 0) |
| Complex functions (CC>10) share | 544 | -0.00 [-0.00, 0.00] | ok (CI incl. 0) |
| Function length p95 (NLOC) | 544 | -0.10 [-1.19, 0.96] | ok (CI incl. 0) |
| Avg. params / function | 544 | -0.02 [-0.05, 0.00] | ok (CI incl. 0) |
| Comment density (comments/code) | 517 | -0.00 [-0.01, 0.01] | ok (CI incl. 0) |
| Code duplication ratio | 548 | 0.00 [-0.00, 0.01] | ok (CI incl. 0) |
| Typed-param ratio (Py) | 273 | 0.00 [-0.02, 0.03] | ok (CI incl. 0) |
| Docstring coverage (Py) | 274 | 0.04 [0.02, 0.06] | **VIOLATED** |
| Lint warnings / kLOC | 516 | 1.54 [-2.65, 7.71] | ok (CI incl. 0) |
| Test density | 517 | 0.02 [0.01, 0.03] | **VIOLATED** |
| Test-file ratio | 566 | 0.01 [-0.00, 0.02] | ok (CI incl. 0) |
| Test count / kLOC | 517 | 0.94 [0.12, 1.76] | **VIOLATED** |
