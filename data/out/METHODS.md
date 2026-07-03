# Methods reference

Auto-generated from `config.yaml` + code constants, so it matches the run that
produced the results in this directory.

## Design
Interrupted Time Series + Difference-in-Differences on OSS repos, comparing
static code-quality metrics before vs after AI coding-tool adoption (treated)
against never-adopters (control). Per repo, four snapshots are taken relative
to the treatment date.

## Snapshots (offset = 180 d)
- **T-6** = last commit before (treatment - 180 d)
- **T-1** = last commit strictly before treatment
- **T+1** = first commit on/after treatment (the signal commit when known)
- **T+6** = first commit after (treatment + 180 d)

Primary paired contrast **T-6->T+6** (accumulated effect); secondary
**T-1->T+1** (immediate). Missing snapshot -> NaN, repo kept.

## AI adoption signals
- **S1** (strong): AI marker files/dirs added (e.g. CLAUDE.md, .cursor/rules,
  AGENTS.md). Treatment date = author date of the commit that added it.
- **S2** (medium): `Co-authored-by:` AI-tool trailer; date = first such commit.
- **S3** (weak): commit-message keywords (whole-word, case-insensitive; the
  authoritative set is `signal.py._S3_PATTERNS`): `\bcopilot\b`, `\bai[- ]generated\b`, `\bgenerated (by|with) (ai|claude|copilot|cursor)\b`. **Asymmetric policy**:
  S3 never defines treatment, but the control-contamination screen DOES use
  S1/S2/S3, so any AI-hinting repo is removed from controls. S3-only repos are
  reported only in the S3 sensitivity.
- Treatment must fall inside the observation window and not equal repo-creation
  date (no baseline). Earliest valid S1/S2 wins.

## Cohort: inclusion / exclusion
- Created before **2024-01-01**, **>= 10** stars,
  primary language in **{Python, TypeScript}**, not archived.
- Post-clone gates: min LOC 6, min contributors
  1, min commits/month
  0 per window. These sit at non-binding boundaries (paper-strict: LOC 1000, contributors 2, commits/month 1, which would tighten the cohort) and excluded no repositories.
- **Size caps**: measured only if <= 400 MB; blobless
  signal detection (classification only) runs up to
  10000 MB, so larger repos are still classified
  treated/control (see the flow table) but excluded from N.
- Controls share all criteria but carry no AI signal; anchored at the
  per-language **median treated treatment date** (synthetic cutoff).
- Discovery via marker/trailer search + manual seed list + pip/fork/contributor
  snowball; target >= 10% snowball share per arm (reported, not enforced).

## Metrics (point-in-time unless noted)
| Metric | Definition | Better |
|---|---|---|
| Avg. cyclomatic complexity | Mean McCabe cyclomatic complexity over all functions (lizard). | lower |
| Max cyclomatic complexity | Highest single-function CC in the snapshot, the worst case (lizard). | lower |
| Complex functions (CC>10) share | Share of functions with CC > 10 (lizard). | lower |
| Function length p95 (NLOC) | 95th-percentile function length, non-comment LOC (lizard). | lower |
| Avg. params / function | Mean parameter count per function (lizard). | lower |
| Comment density (comments/code) | Comment lines / code lines, primary-language files (cloc). | higher |
| Code duplication ratio | Duplicated-line fraction, token-based clone detection, primary language (jscpd --mode strict). | lower |
| Typed-param ratio (Py) | Python only: annotated params / total params (AST; self/cls excluded). | higher |
| Docstring coverage (Py) | Python only: functions with a docstring / total functions (AST). | higher |
| Lint warnings / kLOC | Lint findings per 1000 LOC. Python=ruff (fixed E,F,W; E501 ignored), TS=eslint (fixed typescript-eslint/recommended), never the repo's own config. Language-stratified (ruff vs eslint not comparable). | lower |
| Test density | Test LOC / total LOC (cloc over the test-file subset). | higher |
| Test-file ratio | Test files / source files (0.0 with no tests = valid). | higher |
| Test count / kLOC | Test functions per 1000 LOC. | higher |
| Bug-fix commit ratio | Bug-fix commit ratio: window commits matching the two-tier bug-fix keyword classifier / total. Per-repo, pre & post windows. | lower |
| Code churn / commit (median, ex-lockfiles) | Median per-commit churn (insertions+deletions) over window commits, EXCLUDING lockfiles/vendored/generated files. Per-repo, pre & post. | lower |

Window metrics (BFR, churn) are per-repo over two disjoint windows: pre =
T-6..T-1, post = T+1..T+6.

## Tools (pinned, containerised: `mining-tools:3`)
cloc 2.06, ruff 0.15.12, lizard 1.22.1, radon 6.0.1, node 20, eslint 9.18.0, @typescript-eslint 8.21.0, typescript 5.7.3, jscpd 4.0.5. All run inside the image with the source mounted **read-only** and
**`--network=none`**, pointed at fixed configs, so the analysed repo's own
configs never influence a metric. lizard + the Python AST run in-process.
Per-commit results cached by (repo, commit, tool, image tag).

## Statistics (alpha = 0.05, seed = 42)
- **Paired Wilcoxon signed-rank** test per metric (treated pre vs post),
  pairwise-complete deletion; the reported **n** is the number of paired repos.
- **Cliff's delta**: nonparametric effect size = P(post>pre) - P(post<pre),
  range [-1, 1]. Magnitude (Romano): |d|<0.147 negligible, <0.33 small,
  <0.474 medium, else large. **[CI]** is its 95% bootstrap CI
  (10000 resamples).
- **p_adj**: Benjamini-Hochberg FDR across the metric family within each
  (contrast, stratum).
- **DiD** = difference-in-differences vs control. *2x2*: (treated post-pre) -
  (control post-pre) with a bootstrap CI; *Adj.DiD*: OLS
  `y ~ treated + post + treated:post + age + log-stars + contributors
  [+ C(language)]` with repo-cluster-robust SE (the `treated:post` coefficient).
  **A DiD whose 95% CI excludes 0 is the robust treated-vs-control effect.**
  NOTE: the covariates are **time-invariant per repo**, so in this two-period
  design the adjusted DiD equals the 2x2 DiD *by construction* (a time-invariant
  control has no within-repo temporal variation and cannot move the
  `treated:post` coefficient). The DiD design itself already differences out
  time-invariant confounders (incl. the treated/control age imbalance); Adj.DiD
  is therefore a redundant robustness check, **not** a distinct estimator or the
  remedy for imbalance. Moving the estimate would require time-varying
  covariates.
- **RQ3** strata: Mann-Whitney U on the change scores by language and activity.
- **Sensitivities**: S1-only subset, S3-included, treatment shifted
  -30/60/90 days.

## Missing-value policy
Missing snapshot commit -> NaN (repo kept); tool parse error -> NaN +
parse_error flag; LOC=0 -> snapshot dropped; no test files -> ratios = 0.0
(valid). Paired tests use pairwise-complete deletion, so n varies by metric.
