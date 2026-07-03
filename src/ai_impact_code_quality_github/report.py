r"""Stage 7, Reporting: paper-ready LaTeX tables, figures, and a summary.

Emits ``\input``-ready artifacts into ``data/out/``:

* ``results_main.tex``: per metric: pre/post median, Cliff's δ [CI], BH p, DiD
* ``results_strata.tex``: RQ3 Mann-Whitney across language/activity strata
* ``flow.tex``: participant flow (inclusion / exclusion reasons)
* ``descriptives.tex``: baseline covariate medians per group x language
* ``counts.tex``: \\nTreated / \\nControl / \\nPython / ... macros
* ``fig_*.pdf`` (+ ``.json``): trajectories, Cliff's-δ forest, DiD estimates
* ``RESULTS.md``: human-readable RQ1-RQ3 summary

Each figure writes a sibling JSON of its raw numbers so prose and figures never
disagree. A standalone ``results.pdf`` is compiled when ``pdflatex`` is present.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import statistics
import subprocess
from collections import Counter
from typing import TYPE_CHECKING

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

from ai_impact_code_quality_github.signal import _S3_PATTERNS
from ai_impact_code_quality_github.stats import (
    ALL_METRICS,
    LANG_ONLY_METRICS,
    POINT_METRICS,
    WINDOW_METRICS,
    _did_2x2,
    _did_bootstrap_ci,
    _paired_arrays,
)
from ai_impact_code_quality_github.storage import DATA_DIR
from ai_impact_code_quality_github.study_config import DEFAULT_CONFIG_PATH

if TYPE_CHECKING:
    from ai_impact_code_quality_github.snapshot import RepoRecord
    from ai_impact_code_quality_github.study_config import StudyConfig

logger = logging.getLogger(__name__)

OUT_DIR = DATA_DIR / "out"

# Embed TrueType (Type 42), not Type 3. Type 3 is an ACM/IEEE preflight
# tripwire; this keeps figure text as outline fonts that pass submission checks.
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42


def _stratum_for(metric: str) -> str:
    """Report language-stratified metrics in the Python stratum, else pooled."""
    return "python" if metric in LANG_ONLY_METRICS else "all"


METRIC_LABEL = {
    "avg_cyclomatic_complexity": "Avg. cyclomatic complexity",
    "max_cyclomatic_complexity": "Max cyclomatic complexity",
    "pct_functions_cc_gt10": "Complex functions (CC>10) share",
    "p95_function_nloc": "Function length p95 (NLOC)",
    "avg_params_per_function": "Avg. params / function",
    "comment_density": "Comment density (comments/code)",
    "duplication_ratio": "Code duplication ratio",
    "typed_param_ratio": "Typed-param ratio (Py)",
    "docstring_coverage": "Docstring coverage (Py)",
    "lint_warnings_per_kloc": "Lint warnings / kLOC",
    "test_density": "Test density",
    "test_file_ratio": "Test-file ratio",
    "test_count_per_kloc": "Test count / kLOC",
    "bfr": "Bug-fix commit ratio",
    "avg_churn_per_commit": "Code churn / commit (mean, ex-lockfiles)",
    "median_churn_per_commit": "Code churn / commit (median, ex-lockfiles)",
}
# True when lower is better (for the improvement arrow in prose).
METRIC_LOWER_BETTER = {
    "avg_cyclomatic_complexity": True,
    "max_cyclomatic_complexity": True,
    "pct_functions_cc_gt10": True,
    "p95_function_nloc": True,
    "avg_params_per_function": True,
    "comment_density": False,
    "duplication_ratio": True,
    "typed_param_ratio": False,
    "docstring_coverage": False,
    "lint_warnings_per_kloc": True,
    "bfr": True,
    "avg_churn_per_commit": True,
    "median_churn_per_commit": True,
    "test_density": False,
    "test_file_ratio": False,
    "test_count_per_kloc": False,
}
_SNAP_ORDER = ["T-6", "T-1", "T+1", "T+6"]


def _fmt_p(p: float) -> str:
    if math.isnan(p):
        return "--"
    return "<0.001" if p < 0.001 else f"{p:.3f}"  # noqa: PLR2004


def _fmt(x: float, digits: int = 2) -> str:
    return "--" if math.isnan(x) else f"{x:.{digits}f}"


def _fmt_ci(lo: float, hi: float) -> str:
    if math.isnan(lo) or math.isnan(hi):
        return "--"
    return f"[{lo:.2f}, {hi:.2f}]"


def _ci_excludes_zero(lo: float, hi: float) -> bool:
    """Return True iff [lo, hi] is a valid interval strictly one side of 0."""
    return (
        not math.isnan(lo)
        and not math.isnan(hi)
        and lo != 0
        and hi != 0
        and (lo > 0) == (hi > 0)
    )


def _texint(n: int) -> str:
    r"""Integer for LaTeX with ``{,}`` thousands separators when > 999.

    Used for the ``\input``-ed tables (counts/results_main/flow). Do NOT pass
    years through this; 4-digit years stay bare and are rendered elsewhere.
    """
    return f"{int(n):,}".replace(",", "{,}")


def _texfloat(x: float, digits: int = 2) -> str:
    """Float for LaTeX tables with ``{,}`` thousands separators; NaN -> ``--``."""
    return "--" if math.isnan(x) else f"{x:,.{digits}f}".replace(",", "{,}")


def _texci(lo: float, hi: float) -> str:
    """Confidence interval for LaTeX tables with thousands separators."""
    if math.isnan(lo) or math.isnan(hi):
        return "--"
    return f"[{_texfloat(lo)}, {_texfloat(hi)}]"


def _median(values: list[float]) -> float:
    nums = [v for v in values if v is not None and not math.isnan(v)]
    return statistics.median(nums) if nums else float("nan")


def _median_pre_post(
    records: list[RepoRecord], metric: str, contrast: tuple[str, str]
) -> tuple[float, float]:
    post, pre = _paired_arrays(records, metric, contrast, control=False)
    pre_m = float(statistics.median(pre)) if len(pre) else float("nan")
    post_m = float(statistics.median(post)) if len(post) else float("nan")
    return pre_m, post_m


def _write(name: str, content: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _results_main_tex(
    records: list[RepoRecord], stats_df: pd.DataFrame, contrast: tuple[str, str]
) -> str:
    label = f"{contrast[0]}->{contrast[1]}"
    primary = stats_df[
        (stats_df.test == "wilcoxon") & (stats_df.contrast == label)
    ]
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Metric & $n$ & Pre & Post & Cliff's $\delta$ [95\% CI] & "
        r"$p_{\mathrm{adj}}$ & DiD [95\% CI] \\",
        r"\midrule",
    ]
    for metric in ALL_METRICS:
        stratum = _stratum_for(metric)
        row = primary[(primary.metric == metric) & (primary.stratum == stratum)]
        if row.empty:
            continue
        r = row.iloc[0]
        pre_m, post_m = _median_pre_post(records, metric, contrast)
        delta = f"{_texfloat(r.effect_size)} {_texci(r.ci_low, r.ci_high)}"
        did = f"{_texfloat(r.did)} {_texci(r.did_ci_low, r.did_ci_high)}"
        name = METRIC_LABEL[metric]
        if metric == "lint_warnings_per_kloc":
            name += " (Py)"
        # Bold = the robust treated-vs-control effect: DiD 95% CI excludes 0
        # (matches the caption and the paper's central claim, NOT the within-
        # treated Wilcoxon p_adj, which is significant for the RQ nulls too).
        # Bold only the name cell; \textbf cannot span the & alignment tabs.
        lo, hi = r.did_ci_low, r.did_ci_high
        bold = (
            not math.isnan(lo)
            and not math.isnan(hi)
            and lo != 0
            and hi != 0
            and (lo > 0) == (hi > 0)
        )
        if bold:
            name = r"\textbf{" + name + "}"
        cells = (
            f"{name} & {_texint(int(r.n))} & {_texfloat(pre_m)} & "
            f"{_texfloat(post_m)} & {delta} & {_fmt_p(r.p_adj)} & {did}"
        )
        lines.append(cells + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def _results_strata_tex(stats_df: pd.DataFrame) -> str:
    mw = stats_df[stats_df.test == "mannwhitney"]
    lines = [
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"Metric & Comparison & $n$ & $p$ \\",
        r"\midrule",
    ]
    for _, r in mw.iterrows():
        lines.append(
            f"{METRIC_LABEL.get(r.metric, r.metric)} & "
            f"{str(r.contrast).replace('_', ' ')} & {int(r.n)} & "
            f"{_fmt_p(r.p_raw)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def _flow_tex(
    repos_df: pd.DataFrame | None,
    max_repo_size_kb: int,
    size_excluded: tuple[int, int] | None = None,
    *,
    ledger: dict | None = None,
) -> str:
    """Participant-flow table (thousands-separated counts).

    With ``ledger`` (detection/cohort counts) this emits the full targeted-
    measurement ledger: Discovered -> cheap-check exclusions -> eligibility pool
    -> signal detection, then a Treated *census* branch and a Control *capped-
    sample* branch, each closing on its analyzed N. All ledger counts are
    derived (none hardcoded). Without a ledger it falls back to Discovered +
    cheap-check exclusions + Included.
    """
    end = [r"\bottomrule", r"\end{tabular}"]
    lines = [
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Stage & $n$ \\",
        r"\midrule",
    ]
    if repos_df is None or repos_df.empty or "included" not in repos_df.columns:
        return "\n".join(lines + end)
    lines.append(rf"Discovered candidates & {_texint(len(repos_df))} \\")
    # Cheap-check exclusions nested under Discovered; Included is the net.
    excl = repos_df[~repos_df.included]
    if "exclusion_reason" in excl.columns:
        for reason, n in excl.exclusion_reason.value_counts().items():
            lines.append(
                rf"\quad excluded: {str(reason).replace('_', ' ')} "
                rf"& {_texint(int(n))} \\"
            )
    included = int(repos_df.included.sum())
    if ledger is None or size_excluded is None:
        lines.append(rf"Included (cheap checks) & {_texint(included)} \\")
        return "\n".join(lines + end)
    # Full ledger. treated_cand = analyzed treated + treated over the size cap;
    # control_eligible = detected minus treated candidates minus S3-only; the
    # control cap leaves (eligible - size-capped - measured) unsampled.
    mb = max_repo_size_kb // 1000
    nt, nc, ns3 = ledger["n_treated"], ledger["n_control"], ledger["n_s3"]
    detected, measured = ledger["detected"], ledger["control_measured"]
    st, sc = size_excluded
    treated_cand = nt + st
    control_elig = detected - treated_cand - ns3
    not_detected = included - detected
    not_sampled = (control_elig - sc) - measured
    no_snapshot = measured - nc
    lines += [
        rf"Included (eligibility pool) & {_texint(included)} \\",
        rf"\quad not put through detection (by design) & "
        rf"{_texint(not_detected)} \\",
        rf"Signal-detected & {_texint(detected)} \\",
        r"\midrule",
        rf"\textbf{{Treated}} (census of adopters): S1/S2 signal & "
        rf"{_texint(treated_cand)} \\",
        rf"\quad excluded: size $>$ {mb}~MB & {_texint(st)} \\",
        rf"\quad analyzed & \textbf{{{_texint(nt)}}} \\",
        rf"S3-only (sensitivity arm, not headline) & {_texint(ns3)} \\",
        r"\midrule",
        rf"\textbf{{Control}} (capped sample): no valid signal & "
        rf"{_texint(control_elig)} \\",
        rf"\quad excluded: size $>$ {mb}~MB & {_texint(sc)} \\",
        rf"\quad not sampled (control cap, target {_texint(measured)}) & "
        rf"{_texint(not_sampled)} \\",
        rf"\quad excluded: failure & {_texint(no_snapshot)} \\",
        rf"\quad analyzed & \textbf{{{_texint(nc)}}} \\",
    ]
    return "\n".join(lines + end)


def _descriptives_tex(records: list[RepoRecord]) -> str:
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Group & Lang & Stars & Age (d) & Contributors \\",
        r"\midrule",
    ]
    for control in (False, True):
        for lang in ("python", "typescript"):
            grp = [
                r
                for r in records
                if r.is_control == control and r.language.lower() == lang
            ]
            if not grp:
                continue
            stars = _median([r.stars_at_treatment for r in grp])
            age = _median([r.repo_age_at_treatment_days for r in grp])
            contrib = _median([r.contributor_count for r in grp])
            group = "Control" if control else "Treated"
            lines.append(
                f"{group} & {lang} & {_fmt(stars, 0)} & "
                f"{_fmt(age, 0)} & {_fmt(contrib, 0)} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def _counts_tex(records: list[RepoRecord]) -> str:
    treated = [r for r in records if not r.is_control]
    control = [r for r in records if r.is_control]

    def _lang(rows: list[RepoRecord], lang: str) -> int:
        return sum(1 for r in rows if r.language.lower() == lang)

    return "\n".join(
        [
            rf"\newcommand{{\nTreated}}{{{len(treated)}}}",
            rf"\newcommand{{\nControl}}{{{len(control)}}}",
            rf"\newcommand{{\nPython}}{{{_lang(treated, 'python')}}}",
            rf"\newcommand{{\nTypeScript}}{{{_lang(treated, 'typescript')}}}",
            rf"\newcommand{{\nTreatedPython}}{{{_lang(treated, 'python')}}}",
            rf"\newcommand{{\nTreatedTypeScript}}"
            rf"{{{_lang(treated, 'typescript')}}}",
            rf"\newcommand{{\nControlPython}}{{{_lang(control, 'python')}}}",
            rf"\newcommand{{\nControlTypeScript}}"
            rf"{{{_lang(control, 'typescript')}}}",
        ]
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _snapshot_means(
    records: list[RepoRecord], metric: str, *, control: bool
) -> list[float]:
    means = []
    for label in _SNAP_ORDER:
        vals = []
        for r in records:
            if r.is_control != control:
                continue
            for s in r.snapshots:
                if s.label.value == label:
                    v = getattr(s, metric, None)
                    if v is not None and not math.isnan(v):
                        vals.append(v)
        means.append(statistics.mean(vals) if vals else float("nan"))
    return means


def _fig_trajectories(records: list[RepoRecord]) -> None:
    metrics = ["avg_cyclomatic_complexity", "test_density"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(9, 3.5))
    payload = {}
    for ax, metric in zip(axes, metrics, strict=False):
        treated = _snapshot_means(records, metric, control=False)
        control = _snapshot_means(records, metric, control=True)
        ax.plot(_SNAP_ORDER, treated, "o-", label="treated")
        ax.plot(_SNAP_ORDER, control, "s--", label="control")
        ax.set_title(METRIC_LABEL[metric])
        ax.legend()
        payload[metric] = {"treated": treated, "control": control}
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_trajectories.pdf")
    plt.close(fig)
    _write("fig_trajectories.json", json.dumps(payload, indent=2))


def _fig_forest(stats_df: pd.DataFrame, contrast: tuple[str, str]) -> None:
    label = f"{contrast[0]}->{contrast[1]}"
    rows = stats_df[
        (stats_df.test == "wilcoxon")
        & (stats_df.contrast == label)
        & (stats_df.stratum.isin(["all", "python"]))
    ]
    rows = rows[rows.metric.isin(ALL_METRICS)]
    if rows.empty:
        return
    names = [METRIC_LABEL.get(m, m) for m in rows.metric]
    y = range(len(rows))
    fig, ax = plt.subplots(figsize=(6, 0.5 * len(rows) + 1))
    ax.errorbar(
        rows.effect_size,
        list(y),
        xerr=[
            rows.effect_size - rows.ci_low,
            rows.ci_high - rows.effect_size,
        ],
        fmt="o",
        capsize=3,
    )
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names)
    ax.set_xlabel(r"Cliff's $\delta$ (post vs pre)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_forest.pdf")
    plt.close(fig)
    _write(
        "fig_forest.json",
        rows[["metric", "effect_size", "ci_low", "ci_high"]].to_json(
            orient="records"
        ),
    )


def _fig_did(stats_df: pd.DataFrame, contrast: tuple[str, str]) -> None:
    label = f"{contrast[0]}->{contrast[1]}"
    rows = stats_df[
        (stats_df.test == "wilcoxon")
        & (stats_df.contrast == label)
        & (stats_df.stratum == "all")
    ]
    rows = rows[rows.metric.isin(ALL_METRICS) & rows.did.notna()]
    if rows.empty:
        return
    names = [METRIC_LABEL.get(m, m) for m in rows.metric]
    y = range(len(rows))
    fig, ax = plt.subplots(figsize=(6, 0.5 * len(rows) + 1))
    ax.errorbar(
        rows.did,
        list(y),
        xerr=[rows.did - rows.did_ci_low, rows.did_ci_high - rows.did],
        fmt="s",
        capsize=3,
        color="tab:red",
    )
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names)
    ax.set_xlabel("Difference-in-Differences")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_did.pdf")
    plt.close(fig)


def _fig_age_balance(
    records: list[RepoRecord], repos_df: pd.DataFrame | None
) -> None:
    """Write repo-age balance figures (boxplot + scatter), by arm.

    Documents the control-older covariate imbalance.
    """
    if repos_df is None or "created_at" not in getattr(repos_df, "columns", []):
        return
    created = dict(zip(repos_df.full_name, repos_df.created_at, strict=False))

    def _yrs(ctrl: bool) -> list[int]:
        return [
            int(str(created[r.repo_id])[:4])
            for r in records
            if r.is_control == ctrl and created.get(r.repo_id)
        ]

    ty, cy = _yrs(False), _yrs(True)
    if not ty or not cy:
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(
        [ty, cy],
        tick_labels=[f"treated (n={len(ty)})", f"control (n={len(cy)})"],
        showmeans=True,
    )
    ax.set_ylabel("repo creation year")
    ax.set_title("Repo age by group (lower year = older)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_repo_age.png", dpi=120)
    plt.close(fig)

    def _pts(ctrl: bool) -> tuple[list, list]:
        xs, ys = [], []
        for r in records:
            c = created.get(r.repo_id)
            if r.is_control == ctrl and c and r.treatment_date:
                xs.append(pd.to_datetime(str(c)).tz_localize(None))
                ys.append(pd.to_datetime(r.treatment_date).tz_localize(None))
        return xs, ys

    cx, cyv = _pts(True)
    tx, tyv = _pts(False)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(
        cx, cyv, s=18, alpha=0.5, c="tab:orange", label=f"control (n={len(cx)})"
    )
    ax.scatter(
        tx, tyv, s=18, alpha=0.6, c="tab:blue", label=f"treated (n={len(tx)})"
    )
    ax.set_xlabel("repo creation date")
    ax.set_ylabel("treatment / synthetic-cutoff date")
    ax.set_title("Creation vs treatment date by group")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_creation_scatter.png", dpi=120)
    plt.close(fig)

    _write(
        "fig_repo_age.json",
        json.dumps(
            {
                "treated_median_year": statistics.median(ty),
                "control_median_year": statistics.median(cy),
                "n_treated": len(ty),
                "n_control": len(cy),
            },
            indent=2,
        ),
    )


# ---------------------------------------------------------------------------
# Markdown summary + PDF
# ---------------------------------------------------------------------------


def _results_md(
    records: list[RepoRecord], stats_df: pd.DataFrame, cfg: StudyConfig
) -> str:
    treated = [r for r in records if not r.is_control]
    control = [r for r in records if r.is_control]
    contrast = tuple(cfg.stats.primary_contrast)
    label = f"{contrast[0]}->{contrast[1]}"
    lines = [
        "# Results summary",
        "",
        f"- Treated repos: **{len(treated)}**  |  Control repos: "
        f"**{len(control)}**",
        f"- Primary contrast: **{label}** "
        f"(secondary {cfg.stats.secondary_contrast[0]}->"
        f"{cfg.stats.secondary_contrast[1]})",
        "",
        "## Per-metric (primary contrast, treated pre vs post)",
        "",
        "DiD = 2x2; Adj.DiD = covariate-adjusted regression DiD "
        "(age, log-stars, contributors, language). n = paired repos "
        "(pairwise-complete for the contrast). delta = Cliff's delta with its "
        "magnitude label. See METHODS.md for all definitions.",
        "",
        "| Metric | n | Cliff's δ [CI] (mag) | p_adj | DiD [CI] | Adj.DiD |",
        "|---|---|---|---|---|---|",
    ]
    primary = stats_df[
        (stats_df.test == "wilcoxon") & (stats_df.contrast == label)
    ]
    for metric in ALL_METRICS:
        stratum = _stratum_for(metric)
        row = primary[(primary.metric == metric) & (primary.stratum == stratum)]
        if row.empty:
            continue
        r = row.iloc[0]
        adj = r.get("regression_did_adj", float("nan"))
        mag = r.get("effect_label", "")
        lines.append(
            f"| {METRIC_LABEL[metric]} | {int(r.n)} | {_fmt(r.effect_size)} "
            f"{_fmt_ci(r.ci_low, r.ci_high)} ({mag}) | {_fmt_p(r.p_adj)} | "
            f"{_fmt(r.did)} {_fmt_ci(r.did_ci_low, r.did_ci_high)} | "
            f"{_fmt(adj)} |"
        )
    lines += _signal_breakdown_md(treated)
    lines += _methods_md(records, cfg)
    return "\n".join(lines) + "\n"


def _signal_breakdown_md(treated: list[RepoRecord]) -> list[str]:
    """Per-tier and per-tool counts for the treated arm (RQ context)."""
    tiers = Counter(r.signal_tier or "?" for r in treated)
    tools = Counter(r.signal_tool or "unknown" for r in treated)
    n = len(treated) or 1
    lines = [
        "",
        "## AI signal breakdown (treated arm, main spec)",
        "",
        "Tier is the detected signal that set the treatment date; tool is the "
        "specific marker/trailer that fired (`signal_evidence` -> tool).",
        "",
        "| Tier | n | share |",
        "|---|---|---|",
    ]
    lines += [
        f"| {t} | {c} | {100 * c / n:.0f}% |" for t, c in sorted(tiers.items())
    ]
    lines += ["", "| Tool | n |", "|---|---|"]
    lines += [f"| {t} | {c} |" for t, c in tools.most_common()]
    return lines


def _methods_md(records: list[RepoRecord], cfg: StudyConfig) -> list[str]:
    """Methods + deviations section documenting the run's choices."""
    treated = [r for r in records if not r.is_control]
    py = sum(r.language.lower() == "python" for r in treated)
    ts = sum(r.language.lower() == "typescript" for r in treated)
    win = cfg.observation_window
    inc = cfg.inclusion
    n_family = len(POINT_METRICS) + len(WINDOW_METRICS) - len(LANG_ONLY_METRICS)
    return [
        "",
        "## Methods & deviations",
        "",
        "Full definitions of every metric, statistic, criterion and tool "
        "version are in **METHODS.md**. In brief: DiD CIs that exclude 0 "
        "indicate a robust treated-vs-control effect; p_adj is Benjamini-"
        f"Hochberg across the {n_family} metrics in each (contrast, stratum) "
        f"family. Primary contrast T-6/T+6 (+/-{cfg.snapshot.offset_days} d), "
        f"secondary T-1/T+1. Bootstrap resamples="
        f"{cfg.stats.bootstrap_resamples}, seed={cfg.seed}.",
        "",
        f"- **Treated arm**: {len(treated)} (Python {py}, TypeScript {ts}); "
        "smaller than the ~200 target (see deviations).",
        f"- **Observation window**: {win.start} .. {win.end}. Extended past "
        "the paper's 2024 cutoff because most S1/S2 signals are 2024-2025; "
        "signals in 2026 are still excluded (no 180-day post-history yet), "
        "the binding constraint on the treated-arm size.",
        "- **Inclusion gates** (relaxed from paper): "
        f"created<{inc.created_before}, >={inc.min_stars} stars. The paper's "
        "created<2020 / >=20-star rule is near-empty combined with a recent "
        "AI signal (AI-marker repos are recent and often small).",
        "- **Lint** analysed within language strata only (ruff vs eslint not "
        "comparable). Controls use the per-language median treatment date as a "
        "synthetic cutoff.",
        f"- **Size cap**: repos larger than {cfg.tools.max_repo_size_kb // 1000}"
        " MB are excluded at the measurement stage (clone/measure cost), so the "
        f"cohort is restricted to repos <= {cfg.tools.max_repo_size_kb // 1000} "
        "MB. This skews away from very large codebases; we adjust for "
        "stars/age/contributors but not repo size.",
        "- **Bug-fix classifier over-counts** (RQ2): validated by two raters on "
        "a stratified 200-commit sample (Cohen's kappa, precision/recall/F1 in "
        "validation.tex). It is high-recall but low-precision: dependency/"
        "version bumps, release and merge commits get flagged as fixes, so BFR "
        "systematically over-counts. RQ2's null is therefore a *noisy-measure* "
        "null (an effect could be attenuated), not a confident no-effect. "
        "Classifier kept as-is (Mockus & Votta keyword style); sharpening it is "
        "future work.",
    ]


def _compile_pdf() -> None:
    if shutil.which("pdflatex") is None:
        logger.info("pdflatex not found; skipping results.pdf")
        return
    # Wider margins + adjustbox (shrink-to-fit) so the wide results table does
    # not overflow the standalone preview; narrow tables are left untouched.
    doc = r"""\documentclass{article}
\usepackage[a4paper,margin=1.5cm]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{adjustbox}
\setlength{\parindent}{0pt}
\newcommand{\fittable}[1]{%
  \begin{adjustbox}{max width=\textwidth}\input{#1}\end{adjustbox}}
\begin{document}
\section*{Results}
\fittable{results_main.tex}\clearpage
\fittable{results_strata.tex}\clearpage
\fittable{descriptives.tex}\clearpage
\fittable{flow.tex}\clearpage
\newcommand{\fitfig}[1]{%
  \begin{center}%
  \includegraphics[width=\linewidth,height=0.92\textheight,keepaspectratio]{#1}%
  \end{center}}
\fitfig{fig_trajectories.pdf}\clearpage
\fitfig{fig_forest.pdf}\clearpage
\fitfig{fig_did.pdf}
\end{document}
"""
    _write("results.tex", doc)
    with subprocess.Popen(
        ["pdflatex", "-interaction=nonstopmode", "results.tex"],
        cwd=OUT_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as proc:
        proc.wait()


def _sensitivity_s3_md(
    main_stats: pd.DataFrame,
    s3_stats: pd.DataFrame,
    n_s3_treated: int,
    cfg: StudyConfig,
) -> str:
    """S3 robustness: main DiD vs DiD when keyword-only treated are admitted."""
    label = f"{cfg.stats.primary_contrast[0]}->{cfg.stats.primary_contrast[1]}"

    def did_of(df: pd.DataFrame, metric: str) -> str:
        stratum = _stratum_for(metric)
        row = df[
            (df.test == "wilcoxon")
            & (df.contrast == label)
            & (df.metric == metric)
            & (df.stratum == stratum)
        ]
        if row.empty:
            return "—"
        r = row.iloc[0]
        return f"{_fmt(r.did)} {_fmt_ci(r.did_ci_low, r.did_ci_high)}"

    lines = [
        "# S3 sensitivity analysis",
        "",
        f"Robustness check: the main spec defines treatment by S1/S2 only. "
        f"Here **{n_s3_treated}** keyword-only (S3) treated repos "
        "(`needs_manual_confirmation`) are admitted to the treated arm and the "
        "primary-contrast DiD is recomputed. Controls are identical (screened "
        "against S1/S2/S3 in both). A finding is robust if its DiD direction / "
        "significance is unchanged.",
        "",
        "| Metric | DiD (main, S1/S2) | DiD (+S3 treated) |",
        "|---|---|---|",
    ]
    lines += [
        f"| {METRIC_LABEL[m]} | {did_of(main_stats, m)} | "
        f"{did_of(s3_stats, m)} |"
        for m in ALL_METRICS
    ]
    return "\n".join(lines) + "\n"


def _primary_did(df: pd.DataFrame, metric: str, label: str) -> str:
    """Return the formatted primary-contrast DiD [CI] for one metric."""
    row = df[
        (df.test == "wilcoxon")
        & (df.contrast == label)
        & (df.metric == metric)
        & (df.stratum == _stratum_for(metric))
    ]
    if row.empty:
        return "—"
    r = row.iloc[0]
    return f"{_fmt(r.did)} {_fmt_ci(r.did_ci_low, r.did_ci_high)}"


def _sensitivity_s1_md(
    main_stats: pd.DataFrame,
    s1_stats: pd.DataFrame,
    n_s1: int,
    cfg: StudyConfig,
) -> str:
    """S1-only robustness: main DiD vs DiD on the S1 (file-marker) subset."""
    label = f"{cfg.stats.primary_contrast[0]}->{cfg.stats.primary_contrast[1]}"
    lines = [
        "# S1-only sensitivity analysis",
        "",
        f"Robustness check restricting the treated arm to the **{n_s1}** repos "
        "with a strong S1 file-marker signal (excludes S2 co-author trailers). "
        "Controls unchanged. Primary-contrast DiD:",
        "",
        "| Metric | DiD (main) | DiD (S1-only) |",
        "|---|---|---|",
    ]
    lines += [
        f"| {METRIC_LABEL[m]} | {_primary_did(main_stats, m, label)} | "
        f"{_primary_did(s1_stats, m, label)} |"
        for m in ALL_METRICS
    ]
    return "\n".join(lines) + "\n"


def _shifted_treatment_md(
    main_stats: pd.DataFrame,
    shifted: dict[int, pd.DataFrame],
    cfg: StudyConfig,
) -> str:
    """Shifted-treatment robustness: DiD with treatment re-anchored earlier."""
    label = f"{cfg.stats.primary_contrast[0]}->{cfg.stats.primary_contrast[1]}"
    shifts = sorted(shifted)
    head = (
        "| Metric | DiD (main) | "
        + " | ".join(f"DiD (-{s} d)" for s in shifts)
        + " |"
    )
    lines = [
        "# Shifted-treatment sensitivity",
        "",
        "Treatment dates re-anchored earlier by 30/60/90 days (both arms) to "
        "bound undetected pre-signal adoption. A finding is robust if its "
        "primary-contrast DiD direction/significance is stable across shifts.",
        "",
        head,
        "|" + "---|" * (len(shifts) + 2),
    ]
    # Point-in-time metrics only; windows are not re-anchored by the shift.
    for m in POINT_METRICS:
        cells = [_primary_did(main_stats, m, label)] + [
            _primary_did(shifted[s], m, label) for s in shifts
        ]
        lines.append(f"| {METRIC_LABEL[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# --- LaTeX (\input-able) versions of the sensitivity tables ---------------


def _texesc(s: str) -> str:
    """Minimal LaTeX escaping for metric labels / cells."""
    for a, b in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("#", r"\#"),
        ("_", r"\_"),
        (">", r"\textgreater{}"),
        ("<", r"\textless{}"),
        ("—", "--"),
    ):
        s = s.replace(a, b)
    return s


def _tex_table(colspec: str, header: list[str], rows: list[list[str]]) -> str:
    lines = [
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def _sensitivity_s1_tex(
    main_stats: pd.DataFrame, s1_stats: pd.DataFrame, cfg: StudyConfig
) -> str:
    label = f"{cfg.stats.primary_contrast[0]}->{cfg.stats.primary_contrast[1]}"
    rows = [
        [
            _texesc(METRIC_LABEL[m]),
            _texesc(_primary_did(main_stats, m, label)),
            _texesc(_primary_did(s1_stats, m, label)),
        ]
        for m in ALL_METRICS
    ]
    return _tex_table("lrr", ["Metric", "DiD (main)", "DiD (S1-only)"], rows)


def _sensitivity_s3_tex(
    main_stats: pd.DataFrame, s3_stats: pd.DataFrame, cfg: StudyConfig
) -> str:
    label = f"{cfg.stats.primary_contrast[0]}->{cfg.stats.primary_contrast[1]}"
    rows = [
        [
            _texesc(METRIC_LABEL[m]),
            _texesc(_primary_did(main_stats, m, label)),
            _texesc(_primary_did(s3_stats, m, label)),
        ]
        for m in ALL_METRICS
    ]
    return _tex_table("lrr", ["Metric", "DiD (main)", "DiD (+S3)"], rows)


def _shifted_treatment_tex(
    main_stats: pd.DataFrame, shifted: dict[int, pd.DataFrame], cfg: StudyConfig
) -> str:
    label = f"{cfg.stats.primary_contrast[0]}->{cfg.stats.primary_contrast[1]}"
    shifts = sorted(shifted)
    header = ["Metric", "DiD (main)"] + [rf"DiD ($-${s}\,d)" for s in shifts]
    rows = [
        [_texesc(METRIC_LABEL[m]), _texesc(_primary_did(main_stats, m, label))]
        + [_texesc(_primary_did(shifted[s], m, label)) for s in shifts]
        for m in POINT_METRICS
    ]
    return _tex_table("l" + "r" * (len(shifts) + 1), header, rows)


# Pinned tool versions: MUST match docker/Dockerfile.
_TOOL_VERSIONS = {
    "cloc": "2.06",
    "ruff": "0.15.12",
    "lizard": "1.22.1",
    "radon": "6.0.1",
    "node": "20",
    "eslint": "9.18.0",
    "@typescript-eslint": "8.21.0",
    "typescript": "5.7.3",
    "jscpd": "4.0.5",
}

# One-line definition + measuring tool for every analysed metric.
_METRIC_DOCS = {
    "avg_cyclomatic_complexity": "Mean McCabe cyclomatic complexity over all functions (lizard).",
    "max_cyclomatic_complexity": "Highest single-function CC in the snapshot, the worst case (lizard).",
    "pct_functions_cc_gt10": "Share of functions with CC > 10 (lizard).",
    "p95_function_nloc": "95th-percentile function length, non-comment LOC (lizard).",
    "avg_params_per_function": "Mean parameter count per function (lizard).",
    "comment_density": "Comment lines / code lines, primary-language files (cloc).",
    "duplication_ratio": "Duplicated-line fraction, token-based clone detection, primary "
    "language (jscpd --mode strict).",
    "typed_param_ratio": "Python only: annotated params / total params (AST; self/cls excluded).",
    "docstring_coverage": "Python only: functions with a docstring / total functions (AST).",
    "lint_warnings_per_kloc": "Lint findings per 1000 LOC. Python=ruff (fixed E,F,W; E501 ignored), "
    "TS=eslint (fixed typescript-eslint/recommended), never the repo's own "
    "config. Language-stratified (ruff vs eslint not comparable).",
    "test_density": "Test LOC / total LOC (cloc over the test-file subset).",
    "test_file_ratio": "Test files / source files (0.0 with no tests = valid).",
    "test_count_per_kloc": "Test functions per 1000 LOC.",
    "bfr": "Bug-fix commit ratio: window commits matching the two-tier bug-fix "
    "keyword classifier / total. Per-repo, pre & post windows.",
    "median_churn_per_commit": "Median per-commit churn (insertions+deletions) over window commits, "
    "EXCLUDING lockfiles/vendored/generated files. Per-repo, pre & post.",
}


def _robust_primary(stats_df: pd.DataFrame, label: str) -> list[str]:
    """Metrics whose primary-contrast DiD 95% CI excludes 0 (robust effect)."""
    sub = stats_df[(stats_df.test == "wilcoxon") & (stats_df.contrast == label)]
    out = []
    for m in ALL_METRICS:
        row = sub[(sub.metric == m) & (sub.stratum == _stratum_for(m))]
        if row.empty:
            continue
        lo, hi = row.iloc[0].did_ci_low, row.iloc[0].did_ci_high
        if (
            not math.isnan(lo)
            and not math.isnan(hi)
            and lo != 0
            and hi != 0
            and (lo > 0) == (hi > 0)
        ):
            out.append(m)
    return out


def _age_balance(
    records: list[RepoRecord], repos_df: pd.DataFrame | None
) -> str:
    """Return a one-line treated-vs-control repo-age balance check."""
    if repos_df is None or "created_at" not in getattr(repos_df, "columns", []):
        return "Not computed (no created_at)."
    created = dict(zip(repos_df.full_name, repos_df.created_at, strict=False))

    def years(ctrl: bool) -> list[int]:
        return [
            int(str(created[r.repo_id])[:4])
            for r in records
            if r.is_control == ctrl and created.get(r.repo_id)
        ]

    t, c = years(False), years(True)
    if not t or not c:
        return "Not computed (insufficient data)."
    mt, mc = statistics.median(t), statistics.median(c)
    p = ""
    try:
        from scipy.stats import mannwhitneyu  # noqa: PLC0415

        p = f", Mann-Whitney p={mannwhitneyu(t, c).pvalue:.4f}"
    except Exception:  # noqa: BLE001, S110
        pass
    rel = "older" if mc < mt else ("younger" if mc > mt else "same age")
    return (
        f"treated median creation year {mt} vs control {mc}{p} "
        f"-> control is **{rel}**."
    )


def _paper_notes_md(  # noqa: PLR0913
    records: list[RepoRecord],
    stats_df: pd.DataFrame,
    repos_df: pd.DataFrame | None,
    cfg: StudyConfig,
    s1_stats: pd.DataFrame | None = None,
    placebo: list[dict] | None = None,
    mult: list[dict] | None = None,
) -> str:
    """Build the paper-writer orientation note (RQ->evidence, limitations)."""
    label = f"{cfg.stats.primary_contrast[0]}->{cfg.stats.primary_contrast[1]}"
    robust = _robust_primary(stats_df, label)
    confirmatory = {"avg_cyclomatic_complexity", "bfr"}
    exploratory = [m for m in robust if m not in confirmatory]
    expl_rows = (
        "\n".join(
            f"- **{METRIC_LABEL.get(m, m)}** (robust DiD)" for m in exploratory
        )
        or "- (none robust in this run)"
    )
    # Which exploratory findings survive the S1-only subset (drift-proof: any
    # main-robust metric whose S1-only DiD CI now includes 0 is fragile).
    frag_note = ""
    if s1_stats is not None:
        s1_robust = set(_robust_primary(s1_stats, label))
        fragile = [m for m in exploratory if m not in s1_robust]
        if fragile:

            def _s1_did(m: str) -> str:
                r = s1_stats[
                    (s1_stats.test == "wilcoxon")
                    & (s1_stats.contrast == label)
                    & (s1_stats.metric == m)
                    & (s1_stats.stratum == _stratum_for(m))
                ]
                if r.empty:
                    return ""
                rr = r.iloc[0]
                return (
                    f"{_fmt(rr.did)} {_fmt_ci(rr.did_ci_low, rr.did_ci_high)}"
                )

            items = "; ".join(
                f"{METRIC_LABEL.get(m, m)} ({_s1_did(m)})" for m in fragile
            )
            frag_note = (
                "\n\n**Robustness caveat (do not overstate):** these exploratory "
                "findings are robust in the main S1+S2 sample but **lose "
                f"significance under the S1-only subset** (DiD CI now includes 0): "
                f'{items}. Qualify any "stable across signal-tier" statement in '
                "the abstract/text accordingly; not all exploratory effects hold "
                "under S1-only."
            )
        else:
            frag_note = (
                "\n\nAll exploratory findings above also hold under the S1-only "
                "subset."
            )

    # Data-checked threats to validity (drift-proof, computed from this run).
    pt = {p["metric"]: p for p in (placebo or [])}
    expl_violate = [
        (m, pt[m]) for m in exploratory if pt.get(m, {}).get("violated")
    ]
    contrast = tuple(cfg.stats.primary_contrast)
    loc_did = _did_2x2(records, "loc_total", contrast)
    loc_lo, loc_hi = _did_bootstrap_ci(
        records,
        "loc_total",
        contrast,
        cfg.seed,
        cfg.stats.bootstrap_resamples,
    )
    t_loc = _paired_arrays(records, "loc_total", contrast, control=False)[1]
    c_loc = _paired_arrays(records, "loc_total", contrast, control=True)[1]
    loc_base = (
        f"baseline {contrast[0]} median LOC "
        f"{statistics.median(t_loc):.0f} treated / "
        f"{statistics.median(c_loc):.0f} control"
        if len(t_loc) and len(c_loc)
        else "baseline LOC unavailable"
    )
    cc10 = _primary_did(stats_df, "pct_functions_cc_gt10", label)
    if placebo is None:
        pt_line = "See PARALLEL_TRENDS.md."
    elif expl_violate:
        viol = "; ".join(
            f"{METRIC_LABEL.get(m, m)} (pre-trend "
            f"{_fmt(p['did'])} {_fmt_ci(p['lo'], p['hi'])})"
            for m, p in expl_violate
        )
        pt_line = (
            f"**Parallel trends fails for {len(expl_violate)} of the "
            f"{len(exploratory)} exploratory findings** (significant "
            f"pre-treatment T-6->T-1 placebo DiD; see PARALLEL_TRENDS.md): "
            f"{viol}. The arms were already diverging before adoption, so "
            "report these as associations, not established causal effects."
        )
    else:
        pt_line = (
            "No exploratory finding shows a significant pre-treatment placebo "
            "DiD (see PARALLEL_TRENDS.md)."
        )
    n_metrics = len(POINT_METRICS) + len(WINDOW_METRICS)
    if mult:
        n_rob = sum(r["robust"] for r in mult)
        n_bonf = sum(r["robust_bonf"] for r in mult)
        survivors = ", ".join(
            METRIC_LABEL.get(r["metric"], r["metric"])
            for r in mult
            if r["robust_bonf"]
        )
        mult_line = (
            f"all {n_bonf} of the {n_rob} nominally-robust effects still "
            f"exclude 0 ({survivors})."
            if n_bonf == n_rob
            else f"{n_bonf} of {n_rob} nominally-robust effects survive "
            f"({survivors})."
        )
    else:
        mult_line = "see MULTIPLICITY.md."
    threats = f"""
## Threats to validity (data-checked; state these in the paper)
- **Parallel trends (the DiD identifying assumption).** {pt_line}
- **Max-CC size artifact.** Max cyclomatic complexity is an *unnormalized order
  statistic*; treated codebases grow faster (loc_total DiD {_fmt(loc_did, 0)}
  [{_fmt(loc_lo, 0)}, {_fmt(loc_hi, 0)}]; {loc_base}),
  so the maximum rises mechanically with codebase size. The *normalized* tail
  share (% functions CC>10) is null (DiD {cc10}); the rise is not
  corroborated. Treat the max-CC increase as a likely size artifact.
- **Selection on treatment.** Adopting an AI marker file (S1) selects
  tooling-mature teams that may already mandate tests/docs; the pre-trends above
  are consistent with this. DiD removes *time-invariant* selection but not a
  differential *pre-existing trend*.
- **Multiplicity.** The DiD "CI excludes 0" rule is applied across {n_metrics}
  metrics without correction; some "robust" findings may be false positives.
  Bonferroni-corrected DiD CIs (alpha/{n_metrics}) are in `MULTIPLICITY.md` /
  `multiplicity.tex`: {mult_line}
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
"""
    return f"""# Paper notes (orientation for the writer)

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
  {label}); trajectory/forest/DiD figures.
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
{expl_rows}{frag_note}
{threats}
## Covariate balance (limitation)
Repo age: {_age_balance(records, repos_df)} The **DiD design itself** handles
this: differencing removes time-invariant confounders, incl. the age gap. Do
**not** claim the covariate-*adjusted* DiD remedies it; the covariates are
time-invariant, so Adj.DiD equals the 2x2 DiD to the digit (see METHODS.md), a
redundant robustness check rather than a distinct estimator. See
`fig_repo_age.png` (creation-year boxplot by arm) and
`fig_creation_scatter.png` (creation vs treatment date), ad-hoc figures in this
directory.

## Other limitations to state
- Cohort restricted to repos <= {cfg.tools.max_repo_size_kb // 1000} MB
  (measurement cost) -> skews from very large codebases.
- Observation window extended to {cfg.observation_window.end}; 2026 signals
  excluded (no post-history), the binding constraint on treated-arm size.
- Inclusion relaxed from the paper's created<2020/>=20-star rule to
  created<{cfg.inclusion.created_before}/>={cfg.inclusion.min_stars}-star. The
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
Pinned tool image `{cfg.tools.image_tag}` (read-only mount, --network=none);
seed {cfg.seed}; per-commit measurement cache. The exact run configuration is
snapshotted here as `config.used.yaml`. Published tables in `data/tables/`
(repos, snapshots, stats, stats_s1/s3/shift*); figures + tables in `data/out/`.
Validation sample in `validation_rater_A/B.csv`.
"""


def _methods_doc_md(
    cfg: StudyConfig, *, gate_excluded: int | None = None
) -> str:
    """Full, config-derived methods reference written to METHODS.md.

    Values are pulled live from config so this never drifts from the run.
    ``gate_excluded`` = how many measured repos the post-clone gates dropped
    (from the caller, which has the raw measured set); it makes the "excluded no
    repositories" statement data-backed rather than hardcoded.
    """
    inc = cfg.inclusion
    t = cfg.tools
    alpha = getattr(cfg.stats, "alpha", 0.05)
    pc, sc = cfg.stats.primary_contrast, cfg.stats.secondary_contrast
    quota = int(100 * getattr(cfg.discovery, "snowball_min_share", 0.10))
    langs = ", ".join(inc.languages)
    # Emit each optional gate only when it actually binds. In the production
    # config the fork, doc/config-only, and language-switch gates sit at
    # non-binding "min-keeps-all" boundaries (0 / 0.0 / 1.0 / false) and exclude
    # nobody, so claiming them would overstate what was enforced; non-code repos
    # are dropped by the primary-language requirement above.
    fork_min = getattr(inc, "fork_min_diverging_commits", 0)
    fork_line = (
        f"\n- Forks excluded unless >= {fork_min} diverging commits."
        if fork_min > 0
        else ""
    )
    drops = []
    if inc.doc_min_primary_share > 0 or inc.doc_max_non_code_ratio < 1.0:
        drops.append("doc/config-only")
    if getattr(inc, "exclude_language_switch", False):
        drops.append("language-switch")
    drop_clause = f"; {' and '.join(drops)} repos dropped" if drops else ""
    # Data-backed note on whether the (relaxed) post-clone gates actually bound.
    if gate_excluded == 0:
        gate_note = (
            " These sit at non-binding boundaries (paper-strict: LOC 1000, "
            "contributors 2, commits/month 1, which would tighten the cohort) "
            "and excluded no repositories."
        )
    elif gate_excluded:
        gate_note = f" These excluded {gate_excluded} repositories."
    else:
        gate_note = ""
    s3_kw = ", ".join(f"`{p.pattern}`" for p, _ in _S3_PATTERNS)
    metric_rows = "\n".join(
        f"| {METRIC_LABEL.get(m, m)} | {_METRIC_DOCS.get(m, '')} "
        f"| {'lower' if METRIC_LOWER_BETTER.get(m) else 'higher'} |"
        for m in ALL_METRICS
    )
    tools = ", ".join(f"{k} {v}" for k, v in _TOOL_VERSIONS.items())
    return f"""# Methods reference

Auto-generated from `config.yaml` + code constants, so it matches the run that
produced the results in this directory.

## Design
Interrupted Time Series + Difference-in-Differences on OSS repos, comparing
static code-quality metrics before vs after AI coding-tool adoption (treated)
against never-adopters (control). Per repo, four snapshots are taken relative
to the treatment date.

## Snapshots (offset = {cfg.snapshot.offset_days} d)
- **T-6** = last commit before (treatment - {cfg.snapshot.offset_days} d)
- **T-1** = last commit strictly before treatment
- **T+1** = first commit on/after treatment (the signal commit when known)
- **T+6** = first commit after (treatment + {cfg.snapshot.offset_days} d)

Primary paired contrast **{pc[0]}->{pc[1]}** (accumulated effect); secondary
**{sc[0]}->{sc[1]}** (immediate). Missing snapshot -> NaN, repo kept.

## AI adoption signals
- **S1** (strong): AI marker files/dirs added (e.g. CLAUDE.md, .cursor/rules,
  AGENTS.md). Treatment date = author date of the commit that added it.
- **S2** (medium): `Co-authored-by:` AI-tool trailer; date = first such commit.
- **S3** (weak): commit-message keywords (whole-word, case-insensitive; the
  authoritative set is `signal.py._S3_PATTERNS`): {s3_kw}. **Asymmetric policy**:
  S3 never defines treatment, but the control-contamination screen DOES use
  S1/S2/S3, so any AI-hinting repo is removed from controls. S3-only repos are
  reported only in the S3 sensitivity.
- Treatment must fall inside the observation window and not equal repo-creation
  date (no baseline). Earliest valid S1/S2 wins.

## Cohort: inclusion / exclusion
- Created before **{inc.created_before}**, **>= {inc.min_stars}** stars,
  primary language in **{{{langs}}}**, not archived.{fork_line}
- Post-clone gates: min LOC {getattr(inc, "min_loc", 0)}, min contributors
  {getattr(inc, "min_contributors", 0)}, min commits/month
  {getattr(inc, "min_commits_per_month", 0)} per window{drop_clause}.{gate_note}
- **Size caps**: measured only if <= {t.max_repo_size_kb // 1000} MB; blobless
  signal detection (classification only) runs up to
  {t.detect_max_repo_size_kb // 1000} MB, so larger repos are still classified
  treated/control (see the flow table) but excluded from N.
- Controls share all criteria but carry no AI signal; anchored at the
  per-language **median treated treatment date** (synthetic cutoff).
- Discovery via marker/trailer search + manual seed list + pip/fork/contributor
  snowball; target >= {quota}% snowball share per arm (reported, not enforced).

## Metrics (point-in-time unless noted)
| Metric | Definition | Better |
|---|---|---|
{metric_rows}

Window metrics (BFR, churn) are per-repo over two disjoint windows: pre =
T-6..T-1, post = T+1..T+6.

## Tools (pinned, containerised: `{t.image_tag}`)
{tools}. All run inside the image with the source mounted **read-only** and
**`--network=none`**, pointed at fixed configs, so the analysed repo's own
configs never influence a metric. lizard + the Python AST run in-process.
Per-commit results cached by (repo, commit, tool, image tag).

## Statistics (alpha = {alpha}, seed = {cfg.seed})
- **Paired Wilcoxon signed-rank** test per metric (treated pre vs post),
  pairwise-complete deletion; the reported **n** is the number of paired repos.
- **Cliff's delta**: nonparametric effect size = P(post>pre) - P(post<pre),
  range [-1, 1]. Magnitude (Romano): |d|<0.147 negligible, <0.33 small,
  <0.474 medium, else large. **[CI]** is its 95% bootstrap CI
  ({cfg.stats.bootstrap_resamples} resamples).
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
  -{"/".join(str(d) for d in cfg.signals.shifted_treatment_days)} days.

## Missing-value policy
Missing snapshot commit -> NaN (repo kept); tool parse error -> NaN +
parse_error flag; LOC=0 -> snapshot dropped; no test files -> ratios = 0.0
(valid). Paired tests use pairwise-complete deletion, so n varies by metric.
"""


def _placebo_results(records: list[RepoRecord], cfg: StudyConfig) -> list[dict]:
    """Pre-treatment placebo DiD (T-6 -> T-1) per point metric.

    A parallel-trends test: both snapshots precede treatment, so under the DiD
    assumption this DiD is ~0. A CI that excludes 0 means the arms were already
    diverging before treatment (assumption violated for that metric).
    """
    seed, nb = cfg.seed, cfg.stats.bootstrap_resamples
    out: list[dict] = []
    for m in POINT_METRICS:
        did = _did_2x2(records, m, ("T-6", "T-1"))
        lo, hi = _did_bootstrap_ci(records, m, ("T-6", "T-1"), seed, nb)
        t_post, _ = _paired_arrays(records, m, ("T-6", "T-1"), control=False)
        c_post, _ = _paired_arrays(records, m, ("T-6", "T-1"), control=True)
        violated = (
            not math.isnan(lo)
            and not math.isnan(hi)
            and lo != 0
            and hi != 0
            and (lo > 0) == (hi > 0)
        )
        out.append(
            {
                "metric": m,
                "did": did,
                "lo": lo,
                "hi": hi,
                "n": len(t_post) + len(c_post),
                "violated": violated,
            }
        )
    return out


def _parallel_trends_md(placebo: list[dict]) -> str:
    """PARALLEL_TRENDS.md: the pre-treatment placebo DiD table."""
    lines = [
        "# Parallel-trends check (pre-treatment placebo)",
        "",
        "DiD computed on the **pre-treatment** interval T-6 -> T-1 (both before "
        "adoption). Under parallel trends this should be ~0; a **95% CI "
        "excluding 0 means the arms were already diverging before treatment**, "
        "so the post-treatment DiD for that metric is not cleanly causal.",
        "",
        "**Caveats:** (1) non-rejection here is *failure to reject*, not proof of "
        "parallel trends. (2) Bootstrap CIs on order-statistic (max CC) and "
        "median (churn) metrics are unstable, so read those qualitatively.",
        "",
        "| Metric | n | Placebo DiD (T-6->T-1) [95% CI] | Parallel trends |",
        "|---|---|---|---|",
    ]
    for p in placebo:
        flag = "**VIOLATED**" if p["violated"] else "ok (CI incl. 0)"
        lines.append(
            f"| {METRIC_LABEL.get(p['metric'], p['metric'])} | {p['n']} | "
            f"{_fmt(p['did'])} {_fmt_ci(p['lo'], p['hi'])} | {flag} |"
        )
    return "\n".join(lines) + "\n"


def _multiplicity_results(
    records: list[RepoRecord], cfg: StudyConfig
) -> list[dict]:
    """Bonferroni-corrected primary-contrast DiD CIs over the metric family.

    The headline "robust = DiD 95% CI excludes 0" rule is applied across all
    metrics without correction. Here each primary-contrast DiD CI is recomputed
    at the Bonferroni family level (alpha / m, m = |ALL_METRICS|) using the same
    seeded bootstrap (only the percentile level changes), so a row whose
    corrected CI still excludes 0 is robust to multiplicity. Language-only
    metrics use the Python stratum, matching the headline table.
    """
    seed, nb = cfg.seed, cfg.stats.bootstrap_resamples
    contrast = tuple(cfg.stats.primary_contrast)
    alpha_bonf = cfg.stats.alpha / len(ALL_METRICS)
    out: list[dict] = []
    for metric in ALL_METRICS:
        recs = (
            [r for r in records if r.language.lower() == "python"]
            if metric in LANG_ONLY_METRICS
            else records
        )
        did = _did_2x2(recs, metric, contrast)
        lo, hi = _did_bootstrap_ci(recs, metric, contrast, seed, nb)
        blo, bhi = _did_bootstrap_ci(
            recs, metric, contrast, seed, nb, alpha=alpha_bonf
        )
        t_post, _ = _paired_arrays(recs, metric, contrast, control=False)
        out.append(
            {
                "metric": metric,
                "n": len(t_post),
                "did": did,
                "lo": lo,
                "hi": hi,
                "bonf_lo": blo,
                "bonf_hi": bhi,
                "robust": _ci_excludes_zero(lo, hi),
                "robust_bonf": _ci_excludes_zero(blo, bhi),
            }
        )
    return out


def _multiplicity_md(mult: list[dict], cfg: StudyConfig) -> str:
    """MULTIPLICITY.md: nominal vs Bonferroni-corrected DiD CIs."""
    m = len(ALL_METRICS)
    a = cfg.stats.alpha
    c0, c1 = cfg.stats.primary_contrast
    n_rob = sum(r["robust"] for r in mult)
    n_bonf = sum(r["robust_bonf"] for r in mult)
    lines = [
        "# Multiplicity-corrected DiD (Bonferroni)",
        "",
        f"The robust-effect rule (DiD 95% CI excludes 0) is applied across the "
        f"**{m}-metric family** without correction, so some robust findings "
        f"could be false positives. Below, each primary-contrast ({c0} -> {c1}) "
        f"DiD CI is recomputed at the **Bonferroni family level** "
        f"(alpha = {a}/{m} = {a / m:.4f}; the {100 * (1 - a / m):.2f}% "
        f"bootstrap interval), same seed-{cfg.seed}, "
        f"{cfg.stats.bootstrap_resamples}-resample bootstrap as the headline. A "
        "row whose corrected CI still excludes 0 is robust to multiplicity.",
        "",
        "| Metric | n | DiD | 95% CI | Bonferroni CI | robust | robust (Bonf.) |",
        "|---|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {METRIC_LABEL.get(r['metric'], r['metric'])} | {r['n']} | "
        f"{_fmt(r['did'])} | {_fmt_ci(r['lo'], r['hi'])} | "
        f"{_fmt_ci(r['bonf_lo'], r['bonf_hi'])} | "
        f"{'yes' if r['robust'] else 'no'} | "
        f"{'**yes**' if r['robust_bonf'] else 'no'} |"
        for r in mult
    )
    lines += [
        "",
        f"**{n_bonf} of the {n_rob}** nominally-robust effects survive "
        f"Bonferroni correction at alpha = {a}/{m}.",
    ]
    return "\n".join(lines) + "\n"


def _multiplicity_tex(mult: list[dict]) -> str:
    """multiplicity.tex: input-able Bonferroni DiD table (robust rows bold)."""
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Metric & DiD & 95\% CI & Bonferroni CI \\",
        r"\midrule",
    ]
    for r in mult:
        name = METRIC_LABEL.get(r["metric"], r["metric"])
        if r["robust_bonf"]:
            name = rf"\textbf{{{name}}}"
        lines.append(
            f"{name} & {_fmt(r['did'])} & {_fmt_ci(r['lo'], r['hi'])} & "
            f"{_fmt_ci(r['bonf_lo'], r['bonf_hi'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def generate_report(  # noqa: PLR0913
    records: list[RepoRecord],
    stats_df: pd.DataFrame,
    repos_df: pd.DataFrame | None,
    cfg: StudyConfig,
    *,
    sensitivity_s3: tuple[pd.DataFrame, int] | None = None,
    sensitivity_s1: tuple[pd.DataFrame, int] | None = None,
    shifted_treatment: dict[int, pd.DataFrame] | None = None,
    size_excluded: tuple[int, int] | None = None,
    flow_detect: tuple[int, int] | None = None,
    gate_excluded: int | None = None,
) -> None:
    """Write all LaTeX tables, figures, counts, and RESULTS.md to data/out.

    ``flow_detect`` = (signal-detected count, controls measured) lets the flow
    table close as the full targeted-measurement ledger; the remaining counts
    are derived from ``records`` + ``sensitivity_s3`` + ``size_excluded``.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    contrast = tuple(cfg.stats.primary_contrast)
    _write("results_main.tex", _results_main_tex(records, stats_df, contrast))
    _write("results_strata.tex", _results_strata_tex(stats_df))
    flow_ledger = None
    if flow_detect is not None:
        flow_ledger = {
            "n_treated": sum(1 for r in records if not r.is_control),
            "n_control": sum(1 for r in records if r.is_control),
            "n_s3": sensitivity_s3[1] if sensitivity_s3 else 0,
            "detected": flow_detect[0],
            "control_measured": flow_detect[1],
        }
    _write(
        "flow.tex",
        _flow_tex(
            repos_df,
            cfg.tools.max_repo_size_kb,
            size_excluded,
            ledger=flow_ledger,
        ),
    )
    _write("descriptives.tex", _descriptives_tex(records))
    _write("counts.tex", _counts_tex(records))
    _fig_trajectories(records)
    _fig_forest(stats_df, contrast)
    _fig_did(stats_df, contrast)
    _fig_age_balance(records, repos_df)
    _write("RESULTS.md", _results_md(records, stats_df, cfg))
    _write("METHODS.md", _methods_doc_md(cfg, gate_excluded=gate_excluded))
    placebo = _placebo_results(records, cfg)
    _write("PARALLEL_TRENDS.md", _parallel_trends_md(placebo))
    mult = _multiplicity_results(records, cfg)
    _write("MULTIPLICITY.md", _multiplicity_md(mult, cfg))
    _write("multiplicity.tex", _multiplicity_tex(mult))
    _write(
        "PAPER_NOTES.md",
        _paper_notes_md(
            records,
            stats_df,
            repos_df,
            cfg,
            s1_stats=sensitivity_s1[0] if sensitivity_s1 else None,
            placebo=placebo,
            mult=mult,
        ),
    )
    if sensitivity_s3 is not None:
        s3_stats, n_s3 = sensitivity_s3
        _write(
            "SENSITIVITY_S3.md",
            _sensitivity_s3_md(stats_df, s3_stats, n_s3, cfg),
        )
        _write(
            "sensitivity_s3.tex", _sensitivity_s3_tex(stats_df, s3_stats, cfg)
        )
    if sensitivity_s1 is not None:
        s1_stats, n_s1 = sensitivity_s1
        _write(
            "SENSITIVITY_S1.md",
            _sensitivity_s1_md(stats_df, s1_stats, n_s1, cfg),
        )
        _write(
            "sensitivity_s1.tex", _sensitivity_s1_tex(stats_df, s1_stats, cfg)
        )
    if shifted_treatment:
        _write(
            "SHIFTED_TREATMENT.md",
            _shifted_treatment_md(stats_df, shifted_treatment, cfg),
        )
        _write(
            "sensitivity_shifted.tex",
            _shifted_treatment_tex(stats_df, shifted_treatment, cfg),
        )
    _compile_pdf()
    # Snapshot the exact config that produced this bundle (reproducibility).
    if DEFAULT_CONFIG_PATH.exists():
        shutil.copy(DEFAULT_CONFIG_PATH, OUT_DIR / "config.used.yaml")
    logger.info("Report written to %s", OUT_DIR)
