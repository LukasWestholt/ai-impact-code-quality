# Paper notes (orientation for the writer)

Companion to METHODS.md (definitions) and RESULTS.md (numbers). Generated from
this run, so the findings below reflect the current data.

## Research questions (primary)
The three questions motivating the study. **NOT formally pre-registered:** do
not write "pre-registered" or "confirmatory" (no OSF/AsPredicted entry and the
plan was not locked in a dated proposal). They are the study's *primary*
questions; the metrics in the next section are *secondary/exploratory*.
- **RQ1:** change in average cyclomatic complexity of functions after the first
  detectable AI-assistant adoption.
- **RQ2:** change in the bug-fix commit ratio, before vs after adoption.
- **RQ3:** do metric differences vary by primary language or activity level?

## RQ -> evidence map
- **RQ1**: `results_main.tex` row *Avg. cyclomatic complexity* (primary contrast
  T-6->T+6); trajectory/forest/DiD figures.
- **RQ2**: `results_main.tex` row *Bug-fix commit ratio* (classifier validated,
  n=200; it over-counts -> RQ2's null is a noisy-measure null, see limitations).
- **RQ3**: `results_strata.tex` (Mann-Whitney U by language and activity stratum).
- A result is the robust treated-vs-control effect **iff its DiD 95% CI excludes
  0**. Report primary-RQ outcomes as-is, including **null results** (a null is a
  valid answer).

## Exploratory (secondary) findings, NOT among the primary RQs
The metrics below show a robust DiD in this run but are **not** among the primary
RQs. Present them as **exploratory / hypothesis-generating**, not as answers to
RQ1-RQ3 (re-labelling RQs to match these would be HARKing):
- **Max cyclomatic complexity** (robust DiD)
- **Avg. params / function** (robust DiD)
- **Docstring coverage (Py)** (robust DiD)
- **Test density** (robust DiD)
- **Test count / kLOC** (robust DiD)

**Robustness caveat (do not overstate):** these exploratory findings are robust in the main S1+S2 sample but **lose significance under the S1-only subset** (DiD CI now includes 0): Avg. params / function (-0.05 [-0.12, 0.00]). Qualify any "stable across signal-tier" statement in the abstract/text accordingly; not all exploratory effects hold under S1-only.

## Threats to validity (data-checked; state these in the paper)
- **Parallel trends (the DiD identifying assumption).** **Parallel trends fails for 3 of the 5 exploratory findings** (significant pre-treatment T-6->T-1 placebo DiD; see PARALLEL_TRENDS.md): Docstring coverage (Py) (pre-trend 0.04 [0.02, 0.06]); Test density (pre-trend 0.02 [0.01, 0.03]); Test count / kLOC (pre-trend 0.94 [0.12, 1.76]). The arms were already diverging before adoption, so report these as associations, not established causal effects.
- **Max-CC size artifact.** Max cyclomatic complexity is an *unnormalized order
  statistic*; treated codebases grow faster (loc_total DiD 10013
  [3587, 16211]; baseline T-6 median LOC 15556 treated / 4686 control),
  so the maximum rises mechanically with codebase size. The *normalized* tail
  share (% functions CC>10) is null (DiD 0.00 [-0.00, 0.00]); the rise is not
  corroborated. Treat the max-CC increase as a likely size artifact.
- **Selection on treatment.** Adopting an AI marker file (S1) selects
  tooling-mature teams that may already mandate tests/docs; the pre-trends above
  are consistent with this. DiD removes *time-invariant* selection but not a
  differential *pre-existing trend*.
- **Multiplicity.** The DiD "CI excludes 0" rule is applied across 15
  metrics without correction; some "robust" findings may be false positives.
  Bonferroni-corrected DiD CIs (alpha/15) are in `MULTIPLICITY.md` /
  `multiplicity.tex`: all 5 of the 5 nominally-robust effects still exclude 0 (Max cyclomatic complexity, Avg. params / function, Docstring coverage (Py), Test density, Test count / kLOC).
- **No-effect claims need an equivalence bound.** RQ1/RQ2/duplication nulls are
  "no *detected* effect", not "no effect" (a CI covering 0 fails to reject; it
  does not prove equivalence). State a SESOI or run an equivalence (TOST) test
  before claiming absence of an effect.
- **Discovery completeness (recall).** Against 132 independently web-researched
  known-AI repos (ground truth, not from our own search), the 17-marker
  discovery set recalls 56/132 = 42.4% (an 8-marker set recalled only 13/132 =
  9.8%). Most misses are AI-*tool* repos (aider, openhands, anthropics/*) that
  are AI-native by construction, not clean established-adopter samples; the
  remainder hit GitHub code-search's ~900-results-per-marker index cap.
  Undetected adopters could sit in the control arm and attenuate the DiD; the
  S1/S2/S3 (any-tier) control-contamination screen is the mitigation.

## Covariate balance (limitation)
Repo age: treated median creation year 2021.0 vs control 2019, Mann-Whitney p=0.0002 -> control is **older**. The **DiD design itself** handles
this: differencing removes time-invariant confounders, incl. the age gap. Do
**not** claim the covariate-*adjusted* DiD remedies it; the covariates are
time-invariant, so Adj.DiD equals the 2x2 DiD to the digit (see METHODS.md), a
redundant robustness check rather than a distinct estimator. See
`fig_repo_age.png` (creation-year boxplot by arm) and
`fig_creation_scatter.png` (creation vs treatment date), ad-hoc figures in this
directory.

## Other limitations to state
- Cohort restricted to repos <= 400 MB
  (measurement cost) -> skews from very large codebases.
- Observation window extended to 2025-12-31; 2026 signals
  excluded (no post-history), the binding constraint on treated-arm size.
- Inclusion relaxed from the paper's created<2020/>=20-star rule to
  created<2024-01-01/>=10-star. The
  fully paper-strict rule (created<2020 + >=20 stars + a recent in-window AI
  signal) yielded only ~18 treated repos, forcing the relaxation: a genuine
  paper-fidelity vs usable-N tension, not an oversight.
- **Bug-fix classifier over-counts** (RQ2): two-rater validation, n=200
  (Cohen's kappa + precision/recall/F1 in `validation.tex`). High recall, low
  precision: it over-flags dependency/version bumps, releases, merges, CI
  commits as fixes. BFR is therefore an over-count, so RQ2's null is a
  *noisy-measure* null (an effect could be attenuated), not a clean no-effect.
  **Non-differential misclassification attenuates the DiD toward zero; it does
  NOT cancel**, so do **not** write that the bias "cancels in the DiD" or that
  the RQ2 null is "robust to it" (a real effect could be masked). Classifier
  kept as-is (Mockus & Votta style); sharpening it is future work.

## Citations to add (named in METHODS, need bib entries)
Cliff's delta (Cliff 1993); magnitude thresholds (Romano et al. 2006); Wilcoxon
signed-rank (Wilcoxon 1945); Benjamini-Hochberg FDR (1995); bug-fix keyword
classifier (Mockus & Votta 2000); difference-in-differences (e.g. Angrist &
Pischke); tools: cloc, lizard, ruff, ESLint/typescript-eslint, jscpd, radon.

## Reproducibility / data availability
Pinned tool image `mining-tools:3` (read-only mount, --network=none);
seed 42; per-commit measurement cache. The exact run configuration is
snapshotted here as `config.used.yaml`. Published tables in `data/tables/`
(repos, snapshots, stats, stats_s1/s3/shift*); figures + tables in `data/out/`.
Validation sample in `validation_rater_A/B.csv`.
