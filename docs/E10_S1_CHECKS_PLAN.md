# Plan for approval: the two checks before WRDS (E10 stage S1)

**Status: APPROVED by Michael on 4 December 2026, as written, with all seven points below (including the two proposals in points 2 and 4). Proposed the same day.**

Written by Claude (Fable) after the decision of 4 December ([`DECISIONS.md`](DECISIONS.md), top row), which fixed both pass marks. They are copied here, not changed. Rank fitness (`--selection score-rank`) throughout, development data only. In all: 760 runs, about 90 CPU-hours on CERES, one small code change.

## Check A: nothing planted, 300 fresh samples

- **Question.** With nothing planted, does each learner's test result centre on zero? The learners are the GP, the best single input, ridge and LightGBM.
- **Pass mark (as fixed).** "Each learner's mean within two standard errors of zero", over the 300 runs pooled. The standard error is the runs' standard deviation over √300, as `conditions_1a` computes it now.
- **Samples.** IC 0; 50, 300 and 700 stocks; 57 training dates, the last 24 as test; runs 20–119 of each: 3 × 100 = 300. The first control's fourth cell (700 stocks, 36 training dates) is left out: it uses the same samples as the 700-stock cell with 57.
- **Fresh and independent: confirmed.** A sample's seed depends only on the number of stocks and the run number (`make_rng(base, "dev", "dev-control", "1a", stocks, run)`). The 300 seeds are distinct and none is a seed of runs 0–19; no control record on this server (6,640) has a run number above 19. One limit, as in the first control: every sample reshuffles the same real returns and is tested on the same 24 dates, so the samples are independent given the panel. Zero is the exact expectation: the shuffle is uniform among each date's tradable stocks and a book is measured against their mean.
- **The GP is rerun.** The rule says each learner, and one run gives all four results. Reference-only runs would need a new code path and save 12 CPU-hours at most.
- **What follows.**
  - All four inside: the check is met. It is reported beside the first control's miss, which stays as recorded.
  - Best single input outside: the harness is examined before anything else runs. Check B's arrays are not submitted and S2 pauses.
  - Only another learner outside: the row names no consequence. Proposed: reported as not met, nothing rerun, Michael decides.
  - To know in advance: with a sound harness one learner misses about 5% of the time, and at least one of the four up to about 17%.

## Check B: long samples with a rare state

- **Question.** Is a regime effect still found when the state is rare, as bear markets are?
- **Pass mark (as fixed).** "Found in at least 80% of runs at IC 0.05." "Found" is `detected`, as now: for P3 the rule uses both planted characteristics and the state; for P4 the characteristic and the state.
- **The state.** A two-state chain in place of the balanced one (which flips with probability 0.1 a date). On to off with probability 4/63 a date: an on-spell lasts 15.75 dates on average, about 15 months. Off to on with probability 1/63: an off-spell lasts 63 dates, about five years. The first date is on with probability 0.2. In the long run the state is on 20% of the time: 63 of 315 dates, in four spells.
- **Its spread** (20,000 simulated chains): 4.2 spells on average, 2 to 6 in four samples of five; on-share between 7% and 35% in four of five. The 220 training dates hold three spells on average and none in 2.5% of samples. Samples are used as drawn.
- **Coding.** On is +1 and off −1. P3: returns follow the first characteristic when on and the second when off. P4: returns rise with the characteristic when on and fall with it when off.
- **Seeds do not change.** The chain uses the same random draws as the balanced state, so run k differs from the balanced run k only in the state and what follows from it.
- **Cells.** All have 700 stocks and 315 dates (220 training, 95 test), with runs numbered from 0.

| Plant | IC | Runs | Use |
| --- | --- | --- | --- |
| P3 and P4 | 0.05 | 100 each | The pass mark |
| One set for both | 0 | 100 | Chance level |
| P3 and P4 | 0.03 and 0.10 | 40 each | Description only: the margin on a pass, the reach on a fail |

- **Chance level.** At IC 0 the two plants give the same data and the same GP run, so one set of 100 serves both: the share of those rules that would count as found for P3, and for P4. It is printed beside every detection rate. In the short samples it was 5–15% for P3 and 10–35% for P4.
- **Precision.** With 100 runs a rate near 80% has a standard error of 4 points. The rule is applied as written all the same.
- **150 dates: not run.** No decision rests on it; such a sample holds two on-spells and has no on-date in training in 15% of cases. Adding it at IC 0 and 0.05 would cost 300 runs and about 25 CPU-hours.
- **What follows** (read from the row and from [`E10_PLAN.md`](E10_PLAN.md)). The mark is applied to P3 and to P4 separately. Both at 80 of 100 or more: the history since 2001 holds enough episodes and the 1975–2000 regime test is dropped. Either below: that test is kept.

## The code change (one commit, built by Opus with tests)

Existing options cannot do either check. `--runs 120` would add the shared 700-stock cell and write into the first control's folder, changing its report; `--long` stops at 10 runs and has no rare state. Files: `dev/control.py`, `dev/__main__.py`, `tests/test_dev_control.py`. `scripts/ceres/control.sge` is not touched.

1. **A `check` argument** (none, `"null"` or `"rare"`) on `part_1a`, `path_1a`, `run_1a` and `jobs_1a`, and as an eighth element of a job that `run_job_1a` reads. Records go to `1a-score-rank-null` and `1a-score-rank-rare`. With no check, every path and result is as now. The check is never a seed key.
2. **Job lists.** Null: `("P1", 0.0, s, 57)` for 50, 300 and 700 stocks, runs 20–119. Rare: the seven cells above with `(700, 220, 315)`, IC 0 under P3 only, runs 0–99. `--plants` and `--ics` filter as now; `--runs R` takes the first R runs of the check; `--check` with `--long` is an error.
3. **`planted_data(..., state="balanced")`.** With `"rare"` it takes the same draws in the same order (`rng.random()`, then `rng.random(dates - 1)`): on at the first date if the first draw is under 0.2; then on to off if the date's draw is under 4/63, off to on if under 1/63. The balanced lines are left as they are.
4. **Record.** `check`; for rare runs also the on-share and number of on-spells over all dates and over the training dates, the number of on test dates, and the GP's and the oracle's mean test result on them (none if there are none). These show whether a rule that uses the state uses it well; they are not part of the pass mark.
5. **Report.** `control-report --selection score-rank --check null|rare`, a new function; `report()` is not changed.
   - Null: a verdict only with exactly the 300 records, otherwise "n of 300". For each learner the mean, two standard errors and inside or outside; one row per cell; the chance levels the 300 rules give for P1 to P4.
   - Rare: per plant and IC the runs, found, chance and median captured shares; a verdict line per plant at IC 0.05 only with 100 records; detection by number of on-spells in training.
6. **Tests and acceptance.** The existing tests pass unedited. New tests: folder names and job counts (300; 300 and 160 with the options below); a rare and a balanced sample of one run are equal in everything but the state; the chain's on-share and mean spell length on a long series; both verdicts on hand-made records, including incomplete sets. Then `control-report --selection score-rank` must print the committed `reports/e10-s1-control/control_report_score-rank.txt` unchanged. Only the three files are committed; the uncommitted edits in the working copy stay out.

## CERES

The builder's commit on `main`, on top of `f5b0ca5`, is checked out with `git pull` (code and tests are unchanged from `6abb1f7`, the commit of the S1 runs, to `f5b0ca5`). Its hash, `qstat` and the empty new folders are recorded in `collection.md` before the first submission. Sonnet submits, once Michael has the VPN and `ssh ceres` open.

```
# A: two test elements (about 10 runs, 25 minutes), checked, then the rest
qsub -t 1-2 -tc 2 -v N=60,ARGS="--selection score-rank --check null" scripts/ceres/control.sge
qsub -t 3-60 -tc 58 -v ARGS="--selection score-rank --check null" scripts/ceres/control.sge
# B: two test elements, alongside A's main array
qsub -t 1-2 -tc 2 -v N=60,ARGS="--selection score-rank --check rare --ics 0 0.05" scripts/ceres/control.sge
# B: only after A's verdict
qsub -t 3-60 -tc 58 -v ARGS="--selection score-rank --check rare --ics 0 0.05" scripts/ceres/control.sge
qsub -t 1-40 -tc 40 -v ARGS="--selection score-rank --check rare --ics 0.03 0.10 --runs 40" scripts/ceres/control.sge
```

| Array | Runs | Elements | CPU-hours | Wall-clock |
| --- | --- | --- | --- | --- |
| A | 300 | 60 | 12 | about 40 minutes |
| B, pass mark and chance | 300 | 60 | 49 | 1–2 hours |
| B, description | 160 | 40 | 26 | 1–2 hours |

At most 98 elements run at once. Times come from the S1 records: 118, 151 and 171 seconds a run for 50, 300 and 700 stocks at IC 0, and 585 seconds (912 at most) for 315 dates; IC 0 at 315 dates has not been timed. A test element is checked for exit status, a clean log, records in the new folders only and 1,720 records still in the old one. Its results are not read.

## What is reported

`reports/e10-s1-checks/`: `collection.md` (submissions, record counts, `qacct`), the two report texts and their tables. Opus applies each rule as written to the collected report: no reruns, no extra runs, no second reading. Anything unexpected comes back to Michael. Michael records the verdicts in `DECISIONS.md`; WRDS waits for both.

## For Michael to approve or change

1. Check A as set out: three cells, runs 20–119, the GP rerun, a folder of its own.
2. What happens if a learner other than the best single input misses (proposed: not met, nothing rerun, Michael decides).
3. Check B's state: on 20% of dates, probabilities 4/63 and 1/63, samples as drawn.
4. The mark applied to P3 and P4 separately; the 1975–2000 test dropped only if both pass.
5. IC 0.03 and 0.10 at 40 runs each; no 150-date samples.
6. The order: A's verdict before B's arrays.
7. The go-ahead to build (Opus) and, after review, to submit (Sonnet).
