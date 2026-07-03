# Results summary

- Treated repos: **272**  |  Control repos: **299**
- Primary contrast: **T-6->T+6** (secondary T-1->T+1)

## Per-metric (primary contrast, treated pre vs post)

DiD = 2x2; Adj.DiD = covariate-adjusted regression DiD (age, log-stars, contributors, language). n = paired repos (pairwise-complete for the contrast). delta = Cliff's delta with its magnitude label. See METHODS.md for all definitions.

| Metric | n | Cliff's δ [CI] (mag) | p_adj | DiD [CI] | Adj.DiD |
|---|---|---|---|---|---|
| Avg. cyclomatic complexity | 231 | 0.02 [-0.02, 0.06] (negligible) | 0.005 | -0.04 [-0.13, 0.04] | -0.04 |
| Max cyclomatic complexity | 231 | 0.20 [0.15, 0.25] (small) | <0.001 | 8.47 [4.22, 12.58] | 8.47 |
| Complex functions (CC>10) share | 231 | 0.06 [0.02, 0.11] (negligible) | 0.005 | 0.00 [-0.00, 0.00] | 0.00 |
| Function length p95 (NLOC) | 231 | 0.06 [0.01, 0.10] (negligible) | <0.001 | 0.19 [-1.49, 2.02] | 0.19 |
| Avg. params / function | 231 | -0.06 [-0.10, -0.04] (negligible) | <0.001 | -0.08 [-0.14, -0.04] | -0.08 |
| Comment density (comments/code) | 200 | 0.08 [0.03, 0.13] (negligible) | 0.447 | 0.01 [-0.01, 0.03] | 0.01 |
| Code duplication ratio | 232 | 0.03 [-0.02, 0.08] (negligible) | 0.533 | 0.00 [-0.01, 0.01] | 0.00 |
| Typed-param ratio (Py) | 93 | 0.10 [0.04, 0.16] (negligible) | <0.001 | 0.02 [-0.03, 0.06] | 0.02 |
| Docstring coverage (Py) | 93 | 0.27 [0.18, 0.37] (small) | <0.001 | 0.09 [0.04, 0.13] | 0.09 |
| Lint warnings / kLOC | 91 | -0.13 [-0.23, -0.04] (negligible) | 0.001 | -4.78 [-13.01, 1.23] | -4.78 |
| Test density | 200 | 0.17 [0.12, 0.22] (small) | <0.001 | 0.05 [0.03, 0.07] | 0.05 |
| Test-file ratio | 237 | 0.08 [0.03, 0.13] (negligible) | <0.001 | 0.02 [-0.00, 0.03] | 0.02 |
| Test count / kLOC | 200 | 0.17 [0.12, 0.23] (small) | <0.001 | 3.07 [1.69, 4.50] | 3.07 |
| Bug-fix commit ratio | 242 | 0.10 [0.05, 0.16] (negligible) | 0.002 | 0.03 [-0.02, 0.09] | 0.03 |
| Code churn / commit (median, ex-lockfiles) | 242 | 0.16 [0.10, 0.23] (small) | <0.001 | -524.26 [-1779.65, 967.62] | -524.26 |

## AI signal breakdown (treated arm, main spec)

Tier is the detected signal that set the treatment date; tool is the specific marker/trailer that fired (`signal_evidence` -> tool).

| Tier | n | share |
|---|---|---|
| S1 | 140 | 51% |
| S2 | 132 | 49% |

| Tool | n |
|---|---|
| Copilot | 110 |
| Claude | 56 |
| Cursor | 55 |
| Devin | 11 |
| UnknownAITool | 10 |
| Cline | 9 |
| Windsurf | 5 |
| Aider | 4 |
| RooCode | 4 |
| Gemini | 3 |
| Goose | 2 |
| AmazonQ | 2 |
| KiloCode | 1 |

## Methods & deviations

Full definitions of every metric, statistic, criterion and tool version are in **METHODS.md**. In brief: DiD CIs that exclude 0 indicate a robust treated-vs-control effect; p_adj is Benjamini-Hochberg across the 12 metrics in each (contrast, stratum) family. Primary contrast T-6/T+6 (+/-180 d), secondary T-1/T+1. Bootstrap resamples=10000, seed=42.

- **Treated arm**: 272 (Python 113, TypeScript 159); smaller than the ~200 target (see deviations).
- **Observation window**: 2022-06-01 .. 2025-12-31. Extended past the paper's 2024 cutoff because most S1/S2 signals are 2024-2025; signals in 2026 are still excluded (no 180-day post-history yet), the binding constraint on the treated-arm size.
- **Inclusion gates** (relaxed from paper): created<2024-01-01, >=10 stars. The paper's created<2020 / >=20-star rule is near-empty combined with a recent AI signal (AI-marker repos are recent and often small).
- **Lint** analysed within language strata only (ruff vs eslint not comparable). Controls use the per-language median treatment date as a synthetic cutoff.
- **Size cap**: repos larger than 400 MB are excluded at the measurement stage (clone/measure cost), so the cohort is restricted to repos <= 400 MB. This skews away from very large codebases; we adjust for stars/age/contributors but not repo size.
- **Bug-fix classifier over-counts** (RQ2): validated by two raters on a stratified 200-commit sample (Cohen's kappa, precision/recall/F1 in validation.tex). It is high-recall but low-precision: dependency/version bumps, release and merge commits get flagged as fixes, so BFR systematically over-counts. RQ2's null is therefore a *noisy-measure* null (an effect could be attenuated), not a confident no-effect. Classifier kept as-is (Mockus & Votta keyword style); sharpening it is future work.
