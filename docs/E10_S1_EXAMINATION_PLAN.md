# Plan for approval: the references-only examination (E10 stage S1, check A)

**Status: APPROVED by Michael on 4 December 2026, as written, with its five points; on point 4, if all twelve comparisons are inside, check B's arrays go in under the approved checks plan without a further yes, and the result is reported to him. Proposed the same day.**

Written by Claude (Fable) after the decision of 4 December ([`DECISIONS.md`](DECISIONS.md), top row, commit `e835a84`), which fixed the rule. It is copied here, not changed. Development data only. In all: 6,000 samples without the GP, about 2 CPU-hours on CERES, one small code change.

## The question and the rule

- **Question.** Check A is not met: ridge's mean over 300 samples with nothing planted is −0.071% per date against a band of 0.055%. Is that chance, or does the harness shift a book's result away from zero?
- **Rule (as fixed).** "One examination decides, rule fixed now: the three reference learners and the random-characteristic book, without the GP, on 2,000 further fresh samples per cell (runs 120–2,119 of the same three cells, nothing planted, the committed code unchanged, results kept per date); each of the four books in each of the three cells must lie within three standard errors of zero (12 comparisons; a sound harness misses at least one about 3% of the time)." And: "'The committed code unchanged' means the study's logic; a references-only mode that keeps results per date has to be added first."
- **What follows (as fixed).** "If all are inside, ridge's miss is read as chance, check A stays recorded as not met by its letter with the examination beside it, and the gate's first part is taken as satisfied by the examination; this changes the gate after a result was seen and the paper reports it so. If any is outside, the harness is examined before anything else runs, check B is not submitted and S2 pauses. No further samples are drawn on this question either way."
- **Cells and books.** P1 at IC 0 with 50, 300 and 700 stocks, 57 training dates, the last 24 as test. Each book is the top fifth of the tradable stocks by a score: the best single input, ridge, LightGBM, and the planted characteristic, which at IC 0 has no link with the returns. A full run records the last as `oracle_test_mean`; it is the row's random-characteristic book.
- **Three standard errors, exactly.** For one cell and one book, x is a sample's mean result over its 24 test dates (the `test_mean` of a full run). The standard error is the standard deviation of the 2,000 x (divisor 1,999) over √2,000, as check A computed it. Inside means |mean of x| ≤ 3 standard errors. Nothing is pooled across cells or with runs 0–119.
- **Per-date results do not enter the rule.** They are the 24 numbers behind each x, kept so that an examination of the harness, if one is needed, can start from them.
- **Fresh and independent.** A seed depends only on the stocks and the run number, so the 6,000 are distinct from each other and from runs 0–119; no record on this server has a run number above 119. As before, the samples are independent given the panel, and zero is the exact expectation.
- **To know in advance.** From check A's spreads, three standard errors will be about 0.05%, 0.02% and 0.012% per date at 50, 300 and 700 stocks. A real shift of the size check A showed (ridge −0.157% at 50 stocks and −0.048% at 700; LightGBM −0.049% at 700) would lie 9 to 12 standard errors out.

## The code change (one commit, built by Opus with tests)

Files: `dev/control.py`, `dev/__main__.py`, `tests/test_dev_control.py`. `scripts/ceres/control.sge`, `planted_data`, `_reference_scores`, `run_1a`, `report()`, `null_lines` and `rare_lines` are not edited.

1. **A third check name, `"nullref"`**, with `--selection score-rank` only, and its own branches in `jobs_1a`, `run_job_1a` and `report_check`. Records go to `1a-score-rank-nullref/P1/ic000/n<stocks>/t57/run<k>.json`.
2. **`run_nullref(stocks, run_number, write=True, *, ctx=None, train=57, test_start=TEST_START)`** calls `planted_data(ctx, "P1", 0.0, stocks, run)`, `_reference_scores`, `top_book`, `oracle_signal` and `BookMarket.gross` exactly as `run_1a` does. It never calls the GP or makes its generator.
3. **Record.** `check`, stocks, train, run, `lambda`, `n_tradable_mean`, the test dates, seconds, provenance; for `best_single`, `ridge`, `lightgbm` and `random` the `test_mean` (`float(gross.mean())`, as now) and `by_date` (24 values); `chosen` for the three learners.
4. **Jobs.** `("P1", 0.0, s, 57, k, "score-rank", None, "nullref")` for s in 50, 300, 700 and k from 120 to 2,119: 6,000, finished ones skipped. `--runs R` takes the first R of each cell.
5. **One JSON per sample, not one file per shard.** Skipping finished runs, whole-or-nothing writes, shards and the record reader are then the tested code of the other controls, unchanged. A file per shard would need a new writer, restart rule and reader, in the one run meant to check the harness. The cost is 6,000 files of a few kilobytes; the earlier controls hold 6,940 larger ones. The report makes the compact tables.
6. **Report.** `control-report --selection score-rank --check nullref`.
   - Printed: "n of 6,000 runs"; twelve lines (cell, book, mean, three standard errors, mean over standard error, inside or outside); a verdict line only with exactly runs 120–2,119 in each cell, otherwise "No verdict". The verdict says "all 12 inside" or names each comparison outside, and no consequence.
   - Written: `control_1a_score_rank_nullref.csv` (the 12 rows) and `..._nullref_dates.csv` (per cell and test date, each book's mean over the samples and its standard error: 72 rows). The second is not printed and is read only if a comparison is outside.
7. **Tests.** The existing tests pass unedited. New ones:
   - On the synthetic context, for three runs, `run_nullref` equals a full `run_1a` (`score-rank`, tiny budget) with `==` in each reference's `test_mean` and `chosen`, `oracle_test_mean`, `lambda` and the test dates; the mean of `by_date` equals `test_mean`.
   - It makes only the sample's generator and fails if the GP is called.
   - Paths and the job list: 6,000 distinct, runs 120–2,119 per cell, `--runs 2` gives 6.
   - The verdict on hand-made records: all inside; one comparison outside, named; the standard error taken over the samples' means; an incomplete set gives no verdict.
8. **Acceptance.**
   - The three committed reports reprint unchanged: `--selection score-rank` and `score-book` (`reports/e10-s1-control/`) and `--selection score-rank --check null` (`reports/e10-s1-checks/`).
   - On this server, `run_nullref` without writing, on runs 20–119 of the three cells (results already read), gives the four figures of all 300 check A records to within 1e-12. Nine were tried for this plan and agree with CERES's records to 3e-18.
   - No run from 120 up is computed before the test elements.
   - Only the three files are committed.

## CERES

The builder's commit on `main` is checked out with `git pull --ff-only` (code and tests are unchanged from `67bd0b7`, check A's commit, to `e835a84`). Its hash, `qstat -u mkampo` and the absence of `1a-score-rank-nullref` are recorded in `collection.md` before the first submission. Sonnet submits, once Michael has the VPN and `ssh ceres` open.

```
# two test elements (about 600 samples, 5-10 minutes each), checked, then the rest
qsub -t 1-2 -tc 2 -v N=20,ARGS="--selection score-rank --check nullref" scripts/ceres/control.sge
qsub -t 3-20 -tc 18 -v ARGS="--selection score-rank --check nullref" scripts/ceres/control.sge
```

| Array | Samples | Elements | CPU-hours | Wall-clock |
| --- | --- | --- | --- | --- |
| Examination | 6,000 | 20, of 260 to 337 samples | about 2 (4 at most) | about 15 minutes |

- **Timing.** The records hold a run's total seconds only (118, 151 and 171 at 50, 300 and 700 stocks). So nine references-only samples of runs 20–22 were timed on this server: 0.6, 0.9 and 1.4 seconds each, under 1% of a full run, plus about 40 seconds per element to load the data. That is 1.6 CPU-hours for the samples and 0.2 for loading; CERES's nodes may be up to twice as slow.
- **The 200 limit.** The array runs at most 18 elements at once. Another project's arrays may be running: each `qsub` goes in only if `qstat` shows the total would stay at or under 200; otherwise it waits.
- **Test elements.** Checked for exit status 0, a clean log, records in the new folder only, each with four books of 24 values and a run number from 120 to 2,119, and 300 and 1,720 records still in `1a-score-rank-null` and `1a-score-rank`. Their results are not read.

## What is reported

`reports/e10-s1-checks/`: `collection.md` (a new section: submissions, `qacct`, 2,000 records per cell with runs exactly 120–2,119), `control_report_score-rank-nullref.txt` and the two tables. The twelve figures are recomputed from the records with a separate script, as for check A. Opus applies the rule as written to the collected report: no reruns, no extra samples, no second reading. The result goes to Michael at once in either case, and he records it in `DECISIONS.md`. All inside: check B may then be submitted with the commands of [`E10_S1_CHECKS_PLAN.md`](E10_S1_CHECKS_PLAN.md). Any outside: nothing else is submitted.

## For Michael to approve or change

1. The rule read as above: the standard error over the 2,000 samples' means in each cell; per-date results kept but outside the rule.
2. The build: a references-only mode under `--check nullref`, one JSON per sample, its own folder.
3. One array of 20 elements on CERES, two test elements first.
4. On "all inside", check B's arrays go in under the approved checks plan without a further yes, the result reaching Michael at the same time. The row says check B "waits for its result"; he may prefer to see the result first.
5. The go-ahead to build (Opus) and, after review, to submit (Sonnet).
