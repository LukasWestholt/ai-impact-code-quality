"""Stage 6. Statistics: paired tests, effect sizes, DiD, and stratification.

Operates on the per-repo :class:`RepoRecord` results. For each metric x contrast
x stratum it computes:

* a paired **Wilcoxon** signed-rank test on treated repos (pre vs post),
* **Cliff's δ** with a seeded bootstrap 95% CI (Romano magnitude label),
* a **Difference-in-Differences** estimate (2x2 with bootstrap CI **and** a
  cluster-robust regression DiD),

then applies **Benjamini-Hochberg** FDR correction across the seven metrics
within each (contrast, stratum) family. RQ3 adds **Mann-Whitney U** comparisons
of the per-repo pre→post change between language and activity strata.

The seven metrics: cyclomatic complexity, lint/kLOC, test density, test-file
ratio, test count/kLOC (point-in-time), bug-fix ratio and code churn (window).
``lint_warnings_per_kloc`` is analysed within language strata only.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests

if TYPE_CHECKING:
    from ai_impact_code_quality_github.snapshot import RepoRecord
    from ai_impact_code_quality_github.study_config import StudyConfig

logger = logging.getLogger(__name__)

POINT_METRICS = [
    "avg_cyclomatic_complexity",
    "max_cyclomatic_complexity",
    "pct_functions_cc_gt10",
    "p95_function_nloc",
    "avg_params_per_function",
    "comment_density",
    "duplication_ratio",
    "typed_param_ratio",
    "docstring_coverage",
    "lint_warnings_per_kloc",
    "test_density",
    "test_file_ratio",
    "test_count_per_kloc",
]
WINDOW_METRICS = ["bfr", "median_churn_per_commit"]
ALL_METRICS = POINT_METRICS + WINDOW_METRICS
# Metrics computed per-language only (not pooled in the "all" stratum): lint
# (ruff vs eslint not comparable) and the Python-only AST coverage metrics.
LANG_ONLY_METRICS = {
    "lint_warnings_per_kloc",
    "typed_param_ratio",
    "docstring_coverage",
}

_MIN_PAIRS = 3
_MIN_GROUPS = 2


def cliffs_delta(post: np.ndarray, pre: np.ndarray) -> float:
    """Cliff's δ = P(post>pre) - P(post<pre) over all pairs."""
    if len(post) == 0 or len(pre) == 0:
        return float("nan")
    diff = post[:, None] - pre[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def romano_label(delta: float) -> str:
    """Romano (2006) magnitude label for |Cliff's δ|."""
    d = abs(delta)
    if np.isnan(d):
        return "na"
    if d < 0.147:  # noqa: PLR2004
        return "negligible"
    if d < 0.33:  # noqa: PLR2004
        return "small"
    if d < 0.474:  # noqa: PLR2004
        return "medium"
    return "large"


def paired_bootstrap_ci(
    post: np.ndarray,
    pre: np.ndarray,
    seed: int,
    n_resamples: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Bootstrap CI for Cliff's δ by resampling paired indices."""
    if len(post) < _MIN_PAIRS:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = np.arange(len(post))
    samples = (
        rng.choice(idx, size=len(idx), replace=True) for _ in range(n_resamples)
    )
    boots = [cliffs_delta(post[s], pre[s]) for s in samples]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _snap_value(record: RepoRecord, label: str, metric: str) -> float | None:
    for snap in record.snapshots:
        if snap.label.value == label:
            return getattr(snap, metric)
    return None


def _window_value(record: RepoRecord, which: str, metric: str) -> float | None:
    window = record.pre_window if which == "pre" else record.post_window
    return getattr(window, metric) if window else None


def _pair(
    record: RepoRecord, metric: str, contrast: tuple[str, str]
) -> tuple[float | None, float | None]:
    if metric in WINDOW_METRICS:
        return _window_value(record, "pre", metric), _window_value(
            record, "post", metric
        )
    return _snap_value(record, contrast[0], metric), _snap_value(
        record, contrast[1], metric
    )


def _paired_arrays(
    records: list[RepoRecord],
    metric: str,
    contrast: tuple[str, str],
    *,
    control: bool,
) -> tuple[np.ndarray, np.ndarray]:
    pres: list[float] = []
    posts: list[float] = []
    for r in records:
        if r.is_control != control:
            continue
        pre, post = _pair(r, metric, contrast)
        if pre is None or post is None:
            continue
        if np.isnan(pre) or np.isnan(post):
            continue
        pres.append(float(pre))
        posts.append(float(post))
    return np.array(posts), np.array(pres)


def _wilcoxon(post: np.ndarray, pre: np.ndarray) -> tuple[float, float]:
    if len(post) < _MIN_PAIRS:
        return float("nan"), float("nan")
    try:
        stat, p = wilcoxon(post, pre, alternative="two-sided")
    except ValueError:  # all-zero differences
        return float("nan"), 1.0
    return float(stat), float(p)


def _did_2x2(
    records: list[RepoRecord], metric: str, contrast: tuple[str, str]
) -> float:
    t_post, t_pre = _paired_arrays(records, metric, contrast, control=False)
    c_post, c_pre = _paired_arrays(records, metric, contrast, control=True)
    if len(t_post) == 0 or len(c_post) == 0:
        return float("nan")
    treated = t_post.mean() - t_pre.mean()
    control = c_post.mean() - c_pre.mean()
    return float(treated - control)


def _did_bootstrap_ci(  # noqa: PLR0913
    records: list[RepoRecord],
    metric: str,
    contrast: tuple[str, str],
    seed: int,
    n_resamples: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    t_post, t_pre = _paired_arrays(records, metric, contrast, control=False)
    c_post, c_pre = _paired_arrays(records, metric, contrast, control=True)
    if len(t_post) < _MIN_PAIRS or len(c_post) < _MIN_PAIRS:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)

    def _resample(post: np.ndarray, pre: np.ndarray) -> float:
        idx = rng.choice(len(post), size=len(post), replace=True)
        return post[idx].mean() - pre[idx].mean()

    boots = [
        _resample(t_post, t_pre) - _resample(c_post, c_pre)
        for _ in range(n_resamples)
    ]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


_COVARIATES = ["age_years", "log_stars", "contributors"]


def _did_long_frame(
    records: list[RepoRecord], metric: str, contrast: tuple[str, str]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for r in records:
        pre, post = _pair(r, metric, contrast)
        if pre is None or post is None or np.isnan(pre) or np.isnan(post):
            continue
        cov = {
            "age_years": r.repo_age_at_treatment_days / 365
            if r.repo_age_at_treatment_days is not None
            else np.nan,
            "log_stars": np.log1p(r.stars_at_treatment)
            if r.stars_at_treatment is not None
            else np.nan,
            "contributors": r.contributor_count
            if r.contributor_count is not None
            else np.nan,
            "language": r.language.lower(),
        }
        base = {"repo": r.repo_id, "treated": 0 if r.is_control else 1, **cov}
        rows.append({**base, "post": 0, "y": pre})
        rows.append({**base, "post": 1, "y": post})
    return pd.DataFrame(rows)


def _fit_did(df: pd.DataFrame, formula: str) -> float:
    if (
        df.empty
        or df["treated"].nunique() < _MIN_GROUPS
        or df["repo"].nunique() < _MIN_PAIRS
    ):
        return float("nan")
    try:
        model = ols(formula, data=df).fit(
            cov_type="cluster", cov_kwds={"groups": df["repo"]}
        )
        return float(model.params.get("treated:post", float("nan")))
    except (ValueError, np.linalg.LinAlgError, KeyError):
        return float("nan")


def _regression_did(
    records: list[RepoRecord], metric: str, contrast: tuple[str, str]
) -> float:
    """Unadjusted cluster-robust regression DiD (treated:post coefficient)."""
    return _fit_did(
        _did_long_frame(records, metric, contrast),
        "y ~ treated + post + treated:post",
    )


def _regression_did_adjusted(
    records: list[RepoRecord], metric: str, contrast: tuple[str, str]
) -> float:
    """Covariate-adjusted regression DiD (age, log-stars, contributors, lang).

    Adjusts the treated:post estimate for baseline composition differences
    between arms (controls are older / smaller-team than treated). Repos with a
    missing covariate are dropped pairwise; a language term is added only when
    the stratum has both languages.
    """
    df = _did_long_frame(records, metric, contrast)
    if df.empty:
        return float("nan")
    df = df.dropna(subset=[*_COVARIATES, "y"])
    terms = "treated + post + treated:post + " + " + ".join(_COVARIATES)
    if not df.empty and df["language"].unique().size > 1:
        terms += " + C(language)"
    return _fit_did(df, f"y ~ {terms}")


STRATA = ["all", "python", "typescript"]


def _metric_row(
    records: list[RepoRecord],
    metric: str,
    contrast: tuple[str, str],
    stratum: str,
    cfg: StudyConfig,
) -> dict[str, Any]:
    """Compute the full result row for one metric x contrast x stratum."""
    t_post, t_pre = _paired_arrays(records, metric, contrast, control=False)
    stat, p = _wilcoxon(t_post, t_pre)
    delta = cliffs_delta(t_post, t_pre)
    n_boot = cfg.stats.bootstrap_resamples
    lo, hi = paired_bootstrap_ci(t_post, t_pre, cfg.seed, n_boot)
    did_lo, did_hi = _did_bootstrap_ci(
        records, metric, contrast, cfg.seed, n_boot
    )
    return {
        "metric": metric,
        "contrast": f"{contrast[0]}->{contrast[1]}",
        "stratum": stratum,
        "test": "wilcoxon",
        "n": len(t_post),
        "statistic": stat,
        "p_raw": p,
        "p_adj": float("nan"),
        "effect_size": delta,
        "effect_label": romano_label(delta),
        "ci_low": lo,
        "ci_high": hi,
        "did": _did_2x2(records, metric, contrast),
        "did_ci_low": did_lo,
        "did_ci_high": did_hi,
        "regression_did": _regression_did(records, metric, contrast),
        "regression_did_adj": _regression_did_adjusted(
            records, metric, contrast
        ),
    }


def _apply_bh(family: list[dict[str, Any]], cfg: StudyConfig) -> None:
    """Apply Benjamini-Hochberg across a family of rows in place."""
    valid = [i for i, r in enumerate(family) if not np.isnan(r["p_raw"])]
    if not valid:
        return
    adj = multipletests(
        [family[i]["p_raw"] for i in valid],
        alpha=cfg.stats.alpha,
        method=cfg.stats.fdr_method,
    )[1]
    for j, i in enumerate(valid):
        family[i]["p_adj"] = float(adj[j])


def _delta_by_repo(
    records: list[RepoRecord], metric: str, contrast: tuple[str, str]
) -> list[tuple[str, int, float]]:
    """Per treated repo: (language, total commit activity, post-pre delta)."""
    out: list[tuple[str, int, float]] = []
    for r in records:
        if r.is_control:
            continue
        pre, post = _pair(r, metric, contrast)
        if pre is None or post is None or np.isnan(pre) or np.isnan(post):
            continue
        activity = (r.pre_window.commit_count if r.pre_window else 0) + (
            r.post_window.commit_count if r.post_window else 0
        )
        out.append((r.language.lower(), activity, float(post - pre)))
    return out


def _mw_row(
    metric: str, comparison: str, a: list[float], b: list[float]
) -> dict:
    """Mann-Whitney U row comparing two strata's pre->post deltas."""
    if len(a) < _MIN_PAIRS or len(b) < _MIN_PAIRS:
        stat, p = float("nan"), float("nan")
    else:
        stat, p = mannwhitneyu(a, b, alternative="two-sided")
    return {
        "metric": metric,
        "contrast": comparison,
        "stratum": "rq3",
        "test": "mannwhitney",
        "n": len(a) + len(b),
        "statistic": float(stat),
        "p_raw": float(p),
        "p_adj": float("nan"),
    }


def _rq3_rows(
    records: list[RepoRecord], contrast: tuple[str, str]
) -> list[dict[str, Any]]:
    """RQ3: Mann-Whitney on deltas across language and activity strata."""
    rows: list[dict[str, Any]] = []
    for metric in ALL_METRICS:
        if metric in LANG_ONLY_METRICS:
            continue  # not comparable across languages/strata
        data = _delta_by_repo(records, metric, contrast)
        if not data:
            continue
        py = [d for lang, _, d in data if lang == "python"]
        ts = [d for lang, _, d in data if lang == "typescript"]
        rows.append(_mw_row(metric, "language:python_vs_typescript", py, ts))
        activities = [a for _, a, _ in data]
        if len(activities) >= 4:  # noqa: PLR2004
            q1, q3 = np.percentile(activities, [25, 75])
            low = [d for _, a, d in data if a <= q1]
            high = [d for _, a, d in data if a >= q3]
            rows.append(_mw_row(metric, "activity:low_vs_high", low, high))
    return rows


def run_stats(records: list[RepoRecord], cfg: StudyConfig) -> pd.DataFrame:
    """Compute the full statistics table over all metrics/contrasts/strata."""
    contrasts = {
        "primary": tuple(cfg.stats.primary_contrast),
        "secondary": tuple(cfg.stats.secondary_contrast),
    }
    rows: list[dict[str, Any]] = []
    for kind, contrast in contrasts.items():
        for stratum in STRATA:
            srecs = (
                records
                if stratum == "all"
                else [r for r in records if r.language.lower() == stratum]
            )
            family: list[dict[str, Any]] = []
            for metric in ALL_METRICS:
                if metric in LANG_ONLY_METRICS and stratum == "all":
                    continue
                row = _metric_row(srecs, metric, contrast, stratum, cfg)
                row["contrast_kind"] = kind
                family.append(row)
            _apply_bh(family, cfg)
            rows.extend(family)
    rows.extend(_rq3_rows(records, tuple(cfg.stats.primary_contrast)))
    return pd.DataFrame(rows)
