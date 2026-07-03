"""Stage 7b: Manual bug-fix classifier validation (two-rater).

``sample`` draws a stratified random sample (half predicted bug-fix, half not)
of commits from the **cohort** repos and writes two independent rater CSVs
(``validation_rater_A.csv`` / ``_B.csv``) for blind hand-labelling (the
predicted label is withheld and rows are shuffled) plus a hidden
``validation_master.csv`` mapping each row id to the classifier's prediction.

The cohort clones are dropped after measurement, so commits are re-fetched via
fast blobless ``--no-checkout`` clones, restricted to each repo's snapshot date
range (the window BFR is computed over).

``score`` reads both rater files, reports inter-rater agreement (Cohen's κ),
and computes precision / recall / F1 of the two-tier classifier
(:func:`analysis.is_bug_fix`) on the labels the raters agree on.
"""

from __future__ import annotations

import csv
import logging
import math
import random
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import git

from ai_impact_code_quality_github.analysis import is_bug_fix
from ai_impact_code_quality_github.orchestrate import (
    CONTROL_NDJSON,
    TREATED_NDJSON,
    _is_treated,
    _is_valid_control,
    load_records,
)
from ai_impact_code_quality_github.report import OUT_DIR

logger = logging.getLogger(__name__)

MASTER_CSV = OUT_DIR / "validation_master.csv"
RATER_A_CSV = OUT_DIR / "validation_rater_A.csv"
RATER_B_CSV = OUT_DIR / "validation_rater_B.csv"
ADJUDICATION_CSV = OUT_DIR / "validation_adjudication.csv"
_TRUE_TOKENS = {"1", "true", "yes", "bug", "bugfix", "y"}
_RATER_FIELDS = ["id", "repo_id", "commit_url", "message", "true_label"]
_MASTER_FIELDS = ["id", "repo_id", "hash", "predicted_label"]
_CLONE_TIMEOUT = 120
_MAX_REPOS = 250  # cap repos cloned while filling the strata
_PER_REPO_CAP = 8  # max commits taken per repo (enforces diversity)


def _cohort_repos() -> list[tuple[str, datetime, datetime]]:
    """(repo_id, window_start, window_end) for every valid cohort repo.

    Window = earliest..latest snapshot date (brackets the BFR pre/post windows).
    """
    out: list[tuple[str, datetime, datetime]] = []
    treated = [r for r in load_records(TREATED_NDJSON) if _is_treated(r)]
    controls = [r for r in load_records(CONTROL_NDJSON) if _is_valid_control(r)]
    for r in treated + controls:
        dates = [s.commit_date for s in r.snapshots if s.commit_date]
        if dates:
            out.append((r.repo_id, min(dates), max(dates)))
    return out


def _blobless_clone(repo_id: str, dest: Path) -> git.Repo | None:
    """Fast metadata-only clone (no file blobs, no working tree)."""
    url = f"https://github.com/{repo_id}.git"
    try:
        subprocess.run(  # noqa: S603
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "--quiet",
                url,
                str(dest),
            ],
            check=True,
            timeout=_CLONE_TIMEOUT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return git.Repo(dest)
    except Exception as exc:  # noqa: BLE001
        logger.debug("clone failed %s: %s", repo_id, exc)
        return None


def _collect_candidates(seed: int, want_per_class: int) -> tuple[list, list]:
    """Clone cohort repos until each class has ~want_per_class commits."""
    rng = random.Random(seed)  # noqa: S311 (sampling, not cryptographic)
    repos = _cohort_repos()
    rng.shuffle(repos)
    pos: list[dict] = []
    neg: list[dict] = []
    visited = 0
    for repo_id, start, end in repos:
        if visited >= _MAX_REPOS or (
            len(pos) >= want_per_class and len(neg) >= want_per_class
        ):
            break
        tmp = Path(tempfile.mkdtemp(prefix="val_"))
        try:
            repo = _blobless_clone(repo_id, tmp)
            if repo is None:
                continue
            visited += 1
            in_window = []
            for commit in repo.iter_commits():
                cdate = datetime.fromtimestamp(commit.committed_date, tz=UTC)
                if start <= cdate <= end:
                    in_window.append(commit)
            # At most _PER_REPO_CAP commits per repo so no single repo's
            # message style dominates the labelled sample.
            rng.shuffle(in_window)
            for commit in in_window[:_PER_REPO_CAP]:
                message = str(commit.message)
                first = message.strip().splitlines()[0][:200] if message else ""
                row = {
                    "repo_id": repo_id,
                    "hash": commit.hexsha,
                    "message": first,
                    "predicted_label": int(is_bug_fix(message)),
                }
                (pos if row["predicted_label"] else neg).append(row)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    logger.info(
        "Collected %d pos / %d neg from %d repos", len(pos), len(neg), visited
    )
    return pos, neg


def sample(n: int = 200, seed: int = 42) -> int:
    """Write the two blind rater CSVs + the hidden master mapping."""
    half = n // 2
    pos, neg = _collect_candidates(seed, want_per_class=half * 3)
    rng = random.Random(seed)  # noqa: S311
    rng.shuffle(pos)
    rng.shuffle(neg)
    chosen = pos[:half] + neg[:half]
    rng.shuffle(chosen)
    for i, row in enumerate(chosen, 1):
        row["id"] = i

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with MASTER_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_MASTER_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(chosen)
    for path in (RATER_A_CSV, RATER_B_CSV):
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(
                fh, fieldnames=_RATER_FIELDS, extrasaction="ignore"
            )
            w.writeheader()
            for row in chosen:
                w.writerow(
                    {
                        "id": row["id"],
                        "repo_id": row["repo_id"],
                        "commit_url": f"https://github.com/{row['repo_id']}/commit/{row['hash']}",
                        "message": row["message"],
                        "true_label": "",
                    }
                )
    logger.info(
        "Wrote %d rows to %s and %s", len(chosen), RATER_A_CSV, RATER_B_CSV
    )
    return len(chosen)


def _read_labels(path: Path, col: str = "true_label") -> dict[int, int]:
    """Id -> 0/1 for rows with a non-empty label in *col*."""
    out: dict[int, int] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            raw = (row.get(col) or "").strip().lower()
            if raw:
                out[int(row["id"])] = 1 if raw in _TRUE_TOKENS else 0
    return out


def write_adjudication(
    rater_a: Path = RATER_A_CSV,
    rater_b: Path = RATER_B_CSV,
    master: Path = MASTER_CSV,
) -> int:
    """Write rater disagreements to validation_adjudication.csv for resolution.

    Each row gets a blank `final_label`; score() folds resolved labels into the
    truth set (agreed labels + adjudicated disagreements).
    """
    la, lb = _read_labels(rater_a), _read_labels(rater_b)
    meta = {
        int(r["id"]): r for r in csv.DictReader(rater_a.open(encoding="utf-8"))
    }
    pred = {
        int(r["id"]): int(r["predicted_label"])
        for r in csv.DictReader(master.open(encoding="utf-8"))
    }
    fields = [
        "id",
        "predicted_label",
        "rater_a",
        "rater_b",
        "commit_url",
        "message",
        "final_label",
    ]
    rows = [
        {
            "id": i,
            "predicted_label": pred.get(i, 0),
            "rater_a": la[i],
            "rater_b": lb[i],
            "commit_url": meta[i]["commit_url"],
            "message": meta[i]["message"],
            "final_label": "",
        }
        for i in sorted(set(la) & set(lb))
        if la[i] != lb[i]
    ]
    with ADJUDICATION_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    logger.info("Wrote %d disagreements to %s", len(rows), ADJUDICATION_CSV)
    return len(rows)


def cohort_base_rate() -> float | None:
    """P(predicted bug-fix) over the cohort's window commits, from stored data.

    = sum(bfr * commit_count) / sum(commit_count) across pre+post windows of
    every valid treated/control repo. Used to reweight recall (the validation
    sample is stratified 50/50, not at the population base rate).
    """
    recs = [r for r in load_records(TREATED_NDJSON) if _is_treated(r)]
    recs += [r for r in load_records(CONTROL_NDJSON) if _is_valid_control(r)]
    num = den = 0.0
    for r in recs:
        for w in (r.pre_window, r.post_window):
            if w and w.commit_count and w.bfr is not None:
                num += w.bfr * w.commit_count
                den += w.commit_count
    return num / den if den else None


def _cohen_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa = sum(a) / n
    pb = sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def score(
    rater_a: Path = RATER_A_CSV,
    rater_b: Path = RATER_B_CSV,
    master: Path = MASTER_CSV,
    base_rate: float | None = None,
) -> dict[str, float]:
    """Inter-rater κ + precision/recall/F1 on agreed labels; write tex.

    The sample is stratified 50/50 predicted-pos/neg, so raw recall/F1 are not
    population values. When *base_rate* p = P(predicted positive) in the cohort
    is given, recall is reweighted to the population:
    recall = p*prec / (p*prec + (1-p)*c), where c = false-omission rate among
    predicted-negatives. Precision is unbiased within its stratum (no reweight).
    """
    la, lb = _read_labels(rater_a), _read_labels(rater_b)
    pred = {}
    with master.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pred[int(row["id"])] = int(row["predicted_label"])

    both = sorted(set(la) & set(lb)) if lb else sorted(la)
    if lb:
        kappa = _cohen_kappa([la[i] for i in both], [lb[i] for i in both])
        agreed = {i: la[i] for i in both if la[i] == lb[i]}
        n_disagree = len(both) - len(agreed)
    else:  # single-rater fallback
        kappa = float("nan")
        agreed = dict(la)
        n_disagree = 0

    # Fold in human-adjudicated disagreements (final_label) so the truth set
    # can reach all labelled commits, not just the ones the raters agreed on.
    truth = dict(agreed)
    adj = _read_labels(ADJUDICATION_CSV, col="final_label")
    n_adjudicated = 0
    for i, lbl in adj.items():
        if i not in truth:
            truth[i] = lbl
            n_adjudicated += 1

    tp = fp = fn = tn = 0
    for i, true in truth.items():
        p = pred.get(i, 0)
        tp += p and true
        fp += p and not true
        fn += (not p) and true
        tn += (not p) and not true
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    reweighted = False
    if base_rate is not None and not math.isnan(precision) and (fn + tn):
        c = fn / (fn + tn)
        denom = base_rate * precision + (1 - base_rate) * c
        if denom:
            recall = base_rate * precision / denom
            reweighted = True
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision and recall and (precision + recall)
        else float("nan")
    )
    result = {
        "n_scored": len(truth),
        "n_agreed": len(agreed),
        "n_adjudicated": n_adjudicated,
        "n_disagree_open": n_disagree - n_adjudicated,
        "cohen_kappa": kappa,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "recall_reweighted": reweighted,
        "base_rate": base_rate if base_rate is not None else float("nan"),
    }
    _write_tex(result)
    logger.info("Validation %s", result)
    return result


def _write_tex(r: dict[str, float]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    content = "\n".join(
        [
            r"\begin{tabular}{lr}",
            r"\toprule",
            rf"Bug-fix classifier ($n={int(r['n_scored'])}$ scored) & Value \\",
            r"\midrule",
            rf"Cohen's $\kappa$ & {r['cohen_kappa']:.3f} \\",
            rf"Agreed / adjudicated & {int(r['n_agreed'])} / "
            rf"{int(r['n_adjudicated'])} \\",
            rf"Open disagreements & {int(r['n_disagree_open'])} \\",
            rf"Precision & {r['precision']:.3f} \\",
            (
                rf"Recall (base-rate reweighted) & {r['recall']:.3f} \\"
                if r.get("recall_reweighted")
                else rf"Recall & {r['recall']:.3f} \\"
            ),
            rf"F1 & {r['f1']:.3f} \\",
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    (OUT_DIR / "validation.tex").write_text(content, encoding="utf-8")
