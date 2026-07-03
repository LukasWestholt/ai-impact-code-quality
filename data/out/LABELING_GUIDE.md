# Bug-Fix Commit Labeling Guide (two-rater)

We are validating the automatic bug-fix classifier (a keyword rule used to
compute the Bug-Fix Ratio, BFR). Each rater independently labels the same 200
commits **blind** to the classifier's prediction, then we measure agreement
(Cohen's κ) and the classifier's precision/recall/F1 on the labels you agree on.

## Files
- `validation_rater_A.csv`: rater A fills the `true_label` column.
- `validation_rater_B.csv`: rater B fills the `true_label` column.
- Same 200 rows (`id` aligns them). **Do not look at each other's labels.**
- `validation_master.csv`: the hidden classifier predictions. **Do not open it
  while labeling** (it would bias you).

## How to label
For each row, open `commit_url` to read the **commit message and the diff**, then
put a value in `true_label`:

- `1` → the commit's **primary purpose is fixing a defect** (corrects wrong
  behavior, a crash, a regression, an incorrect result, a security/logic bug).
- `0` → anything else.

Judge from the actual change, not just the message wording.

## Decision rules (decide these consistently)
**Counts as a bug-fix (`1`):**
- Corrects faulty runtime behavior, wrong output, exceptions/crashes.
- Fixes a regression or an off-by-one / logic error.
- Security fix that corrects vulnerable behavior.

**Does NOT count (`0`):**
- New feature or enhancement.
- Refactor / rename / code movement with no behavior fix.
- Docs, comments, typos in non-code text.
- Formatting / lint / style only.
- Dependency bumps, build/CI/config changes.
- Adding or fixing **tests only** (no production-code fix).

**Edge cases (apply uniformly):**
- "Fix typo" in a **code identifier that was a real bug** → `1`; typo in docs/
  comment → `0`.
- "Fix flaky test" (test-only) → `0`.
- Performance change → `1` only if it fixes a performance **bug** (e.g. a hang),
  else `0`.
- Mixed commit (feature + incidental fix) → label by the **primary** purpose.
- Can't tell even from the diff → leave blank (excluded from scoring).

## After labeling
Hand both CSVs back. Scoring runs:

```
uv run ai-impact validate-bugfix --score
```

It reports Cohen's κ (inter-rater reliability), the number of disagreements
(to adjudicate by discussion if you want), and precision/recall/F1 of the
classifier on the agreed labels → `data/out/validation.tex`.

κ interpretation (Landis & Koch): <0.20 poor, 0.21-0.40 fair, 0.41-0.60
moderate, 0.61-0.80 substantial, >0.80 almost perfect.
