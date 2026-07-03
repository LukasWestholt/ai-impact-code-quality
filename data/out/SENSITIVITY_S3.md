# S3 sensitivity analysis

Robustness check: the main spec defines treatment by S1/S2 only. Here **10** keyword-only (S3) treated repos (`needs_manual_confirmation`) are admitted to the treated arm and the primary-contrast DiD is recomputed. Controls are identical (screened against S1/S2/S3 in both). A finding is robust if its DiD direction / significance is unchanged.

| Metric | DiD (main, S1/S2) | DiD (+S3 treated) |
|---|---|---|
| Avg. cyclomatic complexity | -0.04 [-0.13, 0.04] | -0.03 [-0.12, 0.05] |
| Max cyclomatic complexity | 8.47 [4.22, 12.58] | 8.02 [3.96, 12.10] |
| Complex functions (CC>10) share | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] |
| Function length p95 (NLOC) | 0.19 [-1.49, 2.02] | 0.29 [-1.39, 2.07] |
| Avg. params / function | -0.08 [-0.14, -0.04] | -0.07 [-0.13, -0.03] |
| Comment density (comments/code) | 0.01 [-0.01, 0.03] | 0.01 [-0.01, 0.03] |
| Code duplication ratio | 0.00 [-0.01, 0.01] | 0.00 [-0.01, 0.01] |
| Typed-param ratio (Py) | 0.02 [-0.03, 0.06] | 0.02 [-0.02, 0.06] |
| Docstring coverage (Py) | 0.09 [0.04, 0.13] | 0.08 [0.04, 0.12] |
| Lint warnings / kLOC | -4.78 [-13.01, 1.23] | -4.94 [-12.67, 1.00] |
| Test density | 0.05 [0.03, 0.07] | 0.05 [0.03, 0.07] |
| Test-file ratio | 0.02 [-0.00, 0.03] | 0.02 [-0.00, 0.03] |
| Test count / kLOC | 3.07 [1.69, 4.50] | 2.91 [1.59, 4.34] |
| Bug-fix commit ratio | 0.03 [-0.02, 0.09] | 0.03 [-0.02, 0.09] |
| Code churn / commit (median, ex-lockfiles) | -524.26 [-1779.65, 967.62] | -516.10 [-1762.31, 944.44] |
