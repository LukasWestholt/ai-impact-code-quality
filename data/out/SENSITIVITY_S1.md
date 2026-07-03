# S1-only sensitivity analysis

Robustness check restricting the treated arm to the **140** repos with a strong S1 file-marker signal (excludes S2 co-author trailers). Controls unchanged. Primary-contrast DiD:

| Metric | DiD (main) | DiD (S1-only) |
|---|---|---|
| Avg. cyclomatic complexity | -0.04 [-0.13, 0.04] | -0.02 [-0.13, 0.08] |
| Max cyclomatic complexity | 8.47 [4.22, 12.58] | 6.97 [0.91, 12.72] |
| Complex functions (CC>10) share | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] |
| Function length p95 (NLOC) | 0.19 [-1.49, 2.02] | -0.33 [-2.57, 1.87] |
| Avg. params / function | -0.08 [-0.14, -0.04] | -0.05 [-0.12, 0.00] |
| Comment density (comments/code) | 0.01 [-0.01, 0.03] | 0.01 [-0.01, 0.03] |
| Code duplication ratio | 0.00 [-0.01, 0.01] | 0.00 [-0.01, 0.02] |
| Typed-param ratio (Py) | 0.02 [-0.03, 0.06] | 0.04 [-0.02, 0.10] |
| Docstring coverage (Py) | 0.09 [0.04, 0.13] | 0.10 [0.04, 0.17] |
| Lint warnings / kLOC | -4.78 [-13.01, 1.23] | -1.08 [-5.46, 3.06] |
| Test density | 0.05 [0.03, 0.07] | 0.05 [0.02, 0.07] |
| Test-file ratio | 0.02 [-0.00, 0.03] | 0.01 [-0.01, 0.03] |
| Test count / kLOC | 3.07 [1.69, 4.50] | 3.28 [1.36, 5.47] |
| Bug-fix commit ratio | 0.03 [-0.02, 0.09] | 0.04 [-0.02, 0.09] |
| Code churn / commit (median, ex-lockfiles) | -524.26 [-1779.65, 967.62] | -679.32 [-2209.26, 974.15] |
