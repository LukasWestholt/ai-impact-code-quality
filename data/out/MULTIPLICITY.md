# Multiplicity-corrected DiD (Bonferroni)

The robust-effect rule (DiD 95% CI excludes 0) is applied across the **15-metric family** without correction, so some robust findings could be false positives. Below, each primary-contrast (T-6 -> T+6) DiD CI is recomputed at the **Bonferroni family level** (alpha = 0.05/15 = 0.0033; the 99.67% bootstrap interval), same seed-42, 10000-resample bootstrap as the headline. A row whose corrected CI still excludes 0 is robust to multiplicity.

| Metric | n | DiD | 95% CI | Bonferroni CI | robust | robust (Bonf.) |
|---|---|---|---|---|---|---|
| Avg. cyclomatic complexity | 231 | -0.04 | [-0.13, 0.04] | [-0.18, 0.08] | no | no |
| Max cyclomatic complexity | 231 | 8.47 | [4.22, 12.58] | [2.14, 14.71] | yes | **yes** |
| Complex functions (CC>10) share | 231 | 0.00 | [-0.00, 0.00] | [-0.00, 0.00] | no | no |
| Function length p95 (NLOC) | 231 | 0.19 | [-1.49, 2.02] | [-2.38, 3.12] | no | no |
| Avg. params / function | 231 | -0.08 | [-0.14, -0.04] | [-0.18, -0.02] | yes | **yes** |
| Comment density (comments/code) | 200 | 0.01 | [-0.01, 0.03] | [-0.02, 0.04] | no | no |
| Code duplication ratio | 232 | 0.00 | [-0.01, 0.01] | [-0.01, 0.02] | no | no |
| Typed-param ratio (Py) | 93 | 0.02 | [-0.03, 0.06] | [-0.06, 0.08] | no | no |
| Docstring coverage (Py) | 93 | 0.09 | [0.04, 0.13] | [0.02, 0.15] | yes | **yes** |
| Lint warnings / kLOC | 91 | -4.78 | [-13.01, 1.23] | [-18.31, 3.46] | no | no |
| Test density | 200 | 0.05 | [0.03, 0.07] | [0.02, 0.08] | yes | **yes** |
| Test-file ratio | 237 | 0.02 | [-0.00, 0.03] | [-0.01, 0.04] | no | no |
| Test count / kLOC | 200 | 3.07 | [1.69, 4.50] | [1.04, 5.26] | yes | **yes** |
| Bug-fix commit ratio | 242 | 0.03 | [-0.02, 0.09] | [-0.05, 0.11] | no | no |
| Code churn / commit (median, ex-lockfiles) | 242 | -524.26 | [-1779.65, 967.62] | [-2347.87, 2023.59] | no | no |

**5 of the 5** nominally-robust effects survive Bonferroni correction at alpha = 0.05/15.
