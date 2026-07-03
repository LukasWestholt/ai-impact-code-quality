# Shifted-treatment sensitivity

Treatment dates re-anchored earlier by 30/60/90 days (both arms) to bound undetected pre-signal adoption. A finding is robust if its primary-contrast DiD direction/significance is stable across shifts.

| Metric | DiD (main) | DiD (-30 d) | DiD (-60 d) | DiD (-90 d) |
|---|---|---|---|---|
| Avg. cyclomatic complexity | -0.04 [-0.13, 0.04] | -0.05 [-0.14, 0.05] | -0.05 [-0.14, 0.04] | -0.05 [-0.14, 0.04] |
| Max cyclomatic complexity | 8.47 [4.22, 12.58] | 8.68 [4.38, 12.82] | 8.34 [4.52, 11.99] | 9.33 [5.13, 13.40] |
| Complex functions (CC>10) share | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.00 [-0.00, 0.00] |
| Function length p95 (NLOC) | 0.19 [-1.49, 2.02] | 0.19 [-1.69, 2.11] | 0.15 [-1.60, 1.99] | 0.20 [-1.58, 2.07] |
| Avg. params / function | -0.08 [-0.14, -0.04] | -0.08 [-0.14, -0.03] | -0.07 [-0.13, -0.03] | -0.08 [-0.13, -0.04] |
| Comment density (comments/code) | 0.01 [-0.01, 0.03] | 0.00 [-0.02, 0.02] | -0.00 [-0.02, 0.02] | -0.01 [-0.02, 0.01] |
| Code duplication ratio | 0.00 [-0.01, 0.01] | 0.00 [-0.01, 0.01] | 0.01 [-0.00, 0.02] | 0.01 [0.00, 0.02] |
| Typed-param ratio (Py) | 0.02 [-0.03, 0.06] | 0.01 [-0.03, 0.05] | 0.02 [-0.02, 0.06] | 0.02 [-0.02, 0.05] |
| Docstring coverage (Py) | 0.09 [0.04, 0.13] | 0.08 [0.03, 0.13] | 0.07 [0.02, 0.11] | 0.06 [0.02, 0.11] |
| Lint warnings / kLOC | -4.78 [-13.01, 1.23] | -5.56 [-14.86, 2.42] | -5.05 [-14.44, 2.93] | -5.11 [-14.42, 2.80] |
| Test density | 0.05 [0.03, 0.07] | 0.04 [0.03, 0.06] | 0.04 [0.02, 0.06] | 0.05 [0.03, 0.06] |
| Test-file ratio | 0.02 [-0.00, 0.03] | 0.01 [-0.01, 0.03] | 0.01 [-0.01, 0.02] | 0.01 [-0.00, 0.03] |
| Test count / kLOC | 3.07 [1.69, 4.50] | 2.91 [1.59, 4.32] | 1.88 [0.48, 3.25] | 1.98 [0.57, 3.37] |
