# Plan for approval: the scoring GP on the small caps (E10 stage S2)

**Status: APPROVED by Michael on 5 December 2026, as written, with the proposal on each of the ten points below.**

Written by Claude (Fable) after the decisions of 4 December ([`DECISIONS.md`](DECISIONS.md), the top row and the gate row), which fixed S2's two pass marks. They are copied here, not changed. Development data only (small caps, to the end of 2018), rank fitness. In all: 300 GP runs, about 12 CPU-hours on CERES, one new module and one new job script. S2 is the third and last part of the gate before WRDS.

## The question and the pass marks

- **Question** ([`E10_PLAN.md`](E10_PLAN.md), rung D1). Does scoring with banded holdings bring the GP's trading down to the benchmarks' level, and its result after costs to within reach of banded ridge?
- **Pass marks (as fixed).** "In S2, D1's turnover is at most 0.17 a period and its net result no more than one point a year below banded ridge." Both must hold.
- **What follows (as fixed).** "If the gate fails, there is no WRDS work and S1 becomes the methods paper's cross-sectional section; if it passes, WRDS follows (about two weeks of build and runs, after MK's download and check of the licence)."

## Four things the row and the plan leave open

Each is settled here before any result, and each is a point for Michael below.

1. **Which book is "D1".** E9's figure of 0.25 was the mean over the runs' own books. E10's design table makes the reported result "one banded book of the 20 runs' mean rank score". Proposed: the marks apply to that ensemble book and to nothing else. The runs' own books are reported beside it.
2. **0.17 is a rounded figure.** It is the banded composite's turnover in E9, 0.1652 unrounded. Proposed: D1's unrounded mean turnover must be at most 0.1700.
3. **A failed mark: repair or stop.** `E10_PLAN.md`'s stage table says of S2 "Turnover not near the benchmarks': fix before going on". The gate row, which is later and takes precedence, says a failed gate ends the WRDS work. Proposed: the gate row governs. S2 runs once; there is no repair and second run on these dates. A repair would be a new experiment with its own plan and Michael's yes, reported as a change made after a result was seen.
4. **Which rungs run.** The gate names D1 only; the plan says S2 is "E10 on small caps" and also serves to check "that nothing is broken". Proposed: D1, D2 and D3 all run. D1 alone decides; D2 and D3 are described, with no rule, and their difference from D1 on these 49 dates is not cited for or against regimes (the control showed seven years cannot settle that). Running D1 alone would save about 8 CPU-hours.

## What runs

| Item | Setting |
| --- | --- |
| Data | The small-cap development panel (`e9.context("small")`): 694 stocks, 81 decision dates 20 sessions apart, July 2012 to 2018, cut at `period.development_end` |
| Returns and costs | As E9: hedged returns less the mean of the tradable stocks; assumed cost tiers by value traded (10 to 200 basis points a side) |
| Test years | 2015–2018 (49 dates) for the marks. 2014 (13 dates) is run so that books enter 2015 already invested, as the benchmarks do; it is reported apart |
| Training | For each test year, every earlier date except the last before it (`e9.folds`): 18, 31, 44, 56 and 69 dates |
| Inputs | The 11 fundamental and 6 technical factors as unsigned ranks (`e9.build_inputs`). D2 adds conditions on `rg:value_traded` and `rg:size`; D3 also on the three market-state percentiles |
| Rungs | D1: `evolve_score` with no IF. D2: `if_inputs` = E9's `CONTEXT`. D3: `CONTEXT + STATE` |
| GP | `score.evolve_score`, rank fitness, population 500, 20 generations, at most 15 nodes a branch and 7 in the fusion; the fittest model of the last generation |
| Runs | 20 per rung and test year, numbered 0–19: 3 × 5 × 20 = 300 |
| Seeds | `make_rng(base_seed, "dev", "dev-e10", "small", year, run)`. Never the rung, so the rungs are paired. Distinct from E9's and the control's |
| Reported book | Per rung and year, `ensemble_score` of the 20 models on the test dates; the five years joined; one banded book (enter top 20%, leave below top 40%), built without a break from the first test date of 2014 by `e9._evaluate_book`, the function that builds the benchmarks' books |
| Benchmark | "ridge, banded 20/40" as E9 built it: the same 17 factors, penalty 0.05, refitted each year on the same folds. Read from the saved `e9_benchmarks.csv` after a check that it is reproduced |

Not run: the large caps (E9's check for false positives; the gate does not ask for it, and it would add 300 runs), the book fitness, and any other band, budget or ensemble size.

**No look-ahead.** A model is evolved on dates before its test year; its score on a date uses that date's row only; the book trades on the session after. One convention is shared with E9 and every benchmark: a stock counts as tradable on a date when its return over the following period exists. It affects both sides alike and is removed with WRDS's delisting returns.

## How each mark is computed

Both use D1's ensemble book and the 49 test dates of 2015–2018; the report stops with "No verdict" if D1's dates and the benchmark's differ.

- **Turnover.** Per date, the sum over stocks of the absolute change in weight from the date before (buys plus sells, so replacing the whole book is 2). The mark: the mean over the 49 dates, unrounded, at most 0.1700. This is the `turnover` column of E9's report. The change of the 20 models at the start of each year is counted in it.
- **Net result.** Per date, the book's result after costs; a year's figure is the mean over the 49 dates times 12.6 (252/20), as in E9's report, not compounded. The mark: D1's figure less ridge's, unrounded, at least −1.00 point. Ridge stands at 5.263% a year (turnover 0.111), so D1 needs 4.263%.
- **No test is applied.** The row sets a point estimate, and it is applied as written.
- **A verdict is printed only with a complete set:** exactly runs 0–19 of D1 in each of the five years. Otherwise "No verdict", and the missing runs are completed with their own seeds.

## To know in advance

- **The net mark is within the noise of 49 dates.** Among E9's banded benchmarks, the difference from ridge has a standard error of 0.5 to 1.8 points a year; ridge's own net figure has one of 2.9. A sound D1 can miss by chance and a weak one can pass. The turnover mark is far more precise.
- **Where the benchmarks stand on the same marks.** Past-IC weights (0.089; −0.30) and the best single factor (0.144; +0.98) meet both. The composite meets turnover (0.165) and misses net (−2.52). LightGBM meets net (−0.63) and misses turnover (0.204). E9's C1 missed both (0.25; −2.39).
- **What has not been run before.** The control always offered IF, traded the top fifth without bands and charged no costs. D1's no-IF search and the banded, costed book of a scoring GP are covered by unit tests only until the test elements.
- **My expectation,** recorded now: turnover met about 70%, net met about 45%, both about 40%. One unit of turnover costs ridge about 9 points a year, so D1 at 0.14 with E9's gross of 5.4% would land near 4.1%, just short.
- **A limit.** These dates shaped the design (E9 was read on them), so a pass is not out-of-sample evidence. It says the trading problem E9 showed is repaired; no more.

## What follows from each outcome

| Outcome | Consequence |
| --- | --- |
| Both marks met | The gate's third part is met. With part 1 (satisfied by the examination, a change made after a result was seen) and part 2 (met), the gate passes and WRDS follows, as the row says |
| Turnover above 0.1700, or net more than one point below ridge, or both | The gate fails: no WRDS work; S1 becomes the methods paper's cross-sectional section, with S2 reported as it fell. Nothing is rerun |
| An element fails, or records are missing | No verdict. The same runs are completed (finished ones are skipped). The report is not run on a partial set |
| A fault in the code is found after the report | It comes to Michael before anything is rerun |

D2 and D3 change none of these.

## The code (one commit, built by Opus with tests)

**Exists and is not edited:** `dev/score.py` (the GP, `ensemble_score`, model records), `dev/e9.py` (panel, inputs, folds, `_evaluate_book`, benchmarks, `_row`, bootstrap), `dev/crosssection.py`, `dev/control.py`, `scripts/ceres/control.sge`. **Missing:** any way to run the scoring GP on real data, its ensemble book, a report and a job script (`control.sge` calls `control-1a` only).

New files: `dev/e10.py`, `tests/test_dev_e10.py`, `scripts/ceres/e10.sge`. Edited: `dev/__main__.py` (two commands added).

1. **`e10.run(universe, rung, year, run_number, write=True, *, ctx=None, budget=None)`.** Evolves on the fold's training dates with `evolve_score(..., fitness="rank", if_inputs=<the rung's>)` and costs of zero (the rank fitness does not use them). Record at `<small>/results/dev-e10/<rung>/<year>/run<NN>.json`: rung, year, run, budget, band, the model (`to_record` and text), training fitness, inputs used, node counts, training and test dates, a SHA-256 of the model's test-date scores, seconds, provenance.
2. **A record holds no test result.** Books need the year before, which would force the years to run in order; so every result is computed by the report from the stored models. A run is then independent of all others, and no verdict can be read from a partial set.
3. **Jobs.** `e10.jobs(universe, rungs, years, runs)`: 300 tuples, finished ones skipped; `--shard K/N` with `control.shard_of`.
4. **Report.** `e10-report --universe small`. It rebuilds each model's test scores and stops if a digest differs from the record's; builds the ensemble books and each run number's own book (run k's models over the five years) with `e9._evaluate_book`; prints E9's table (`e9._row`) for the three ensembles, the mean and range of the 20 own books, and every benchmark; then the two marks, each "met" or "not met", with no consequence. Tables go to `<small>/results/`.
5. **`scripts/ceres/e10.sge`:** `control.sge` with the last line calling `e10` and a job name of its own.
6. **Tests** (synthetic context, tiny budgets; the existing tests pass unedited):
   - a run repeats exactly; its record's model gives back the same scores and digest;
   - the seed is the same across rungs and differs from E9's and the control's for the same year and run;
   - D1 models hold no IFS or COND; D2's conditions use the two context inputs only;
   - training positions lie before the test year and leave out its last earlier date; changing inputs and returns after a test date leaves every score and book result up to that date unchanged (`check_no_lookahead` on the score);
   - the ensemble book equals `ScoreMarket` on the same score to 1e-12, and runs without a break across years;
   - the marks on hand-made frames: both met; turnover 0.1700 met and 0.1701 not; a difference of −1.00 met and −1.01 not; 99 records, or differing dates, give "No verdict";
   - job counts (300; 100 with `--rungs D1`), each run in exactly one shard.
7. **Acceptance.**
   - The five committed reports reprint unchanged: `control-report --selection score-rank` and `score-book`, and `--check null`, `nullref` and `rare`.
   - `e9-report --universe small` prints `data/logs/e9-small-report.txt` unchanged, and `e9.benchmarks("small")` gives the saved ridge rows to 1e-12.
   - No run on the real panel is computed before the test elements.
   - Only the four files are committed; the uncommitted edits in the working copy stay out.

## CERES

The builder's commit on `main` is checked out with `git pull --ff-only`. Its hash, `qstat -u mkampo` and the absence of `dev-e10` are recorded in `collection.md` before the first submission. Sonnet submits, once Michael has the VPN and `ssh ceres` open.

```
# two test elements (about 20 runs), checked, then the rest
qsub -t 1-2 -tc 2 -v N=30,ARGS="--universe small" scripts/ceres/e10.sge
qsub -t 3-30 -tc 28 -v ARGS="--universe small" scripts/ceres/e10.sge
```

| Array | Runs | Elements | CPU-hours | Wall-clock |
| --- | --- | --- | --- | --- |
| D1, D2, D3 | 300 | 30, of about 10 runs | about 12 (25 at most) | about 45 minutes |
| If D1 only (`--rungs D1`, N=10) | 100 | 10 | about 4 (8 at most) | about 45 minutes |

- **Timing.** From the control's records on CERES with the same GP, budget and about 650 tradable stocks: 97 seconds a run at 36 training dates, 171 at 57, about 350 at 105, references included; about 3 seconds a training date. For 18, 31, 44, 56 and 69 dates: about 60, 100, 140, 180 and 220 seconds, 700 for one run number over the five years, 11.7 hours for 300 runs, plus 40 seconds an element to load the panel. Real data have not been timed, hence the allowance of twice.
- **The 200 limit.** At most 28 elements run at once. layered-modular-gp's two arrays may hold 120; each `qsub` goes in only if `qstat` shows the total would stay at or under 200.
- **Test elements.** Checked for exit status 0, a clean log, records under `dev-e10` only, each with a rung, a year, a run from 0 to 19, a model within the size limits and a digest; D1 models without IF; and 1,720, 300, 6,000 and 460 records still in the four `1a-score-rank*` folders. The training fitness is not read.

## What is reported

`reports/e10-s2/`: `collection.md` (submissions, `qacct`, 20 records per rung and year), `e10_report_small.txt` and its tables.

- **The verdict lines:** D1's turnover against 0.1700; D1's net, ridge's and the difference against −1.00.
- **The table,** for the three ensembles and all benchmarks: result before and after costs, Sharpe ratio, turnover, share held, each year's net, 2014 apart.
- **Description, outside the marks:** the 20 own books per rung (mean, lowest, highest); turnover on the first date of a year against the other dates; D1 less ridge, D2 less D1 and D3 less D1 with a bootstrap p; E9's rules 1 and 2 on D1; inputs most used and three rules per rung.
- **Checks.** The two figures are recomputed from the records with a separate script. Opus applies the marks as written to the collected report: no reruns, no extra runs, no second reading. Anything unexpected comes back to Michael. The reading and the wording of the decision come from Fable; Michael records the verdict in `DECISIONS.md`. No WRDS work before it.

## For Michael to approve or change

1. The marks applied to D1's ensemble book of 20 runs, not to the mean of the runs' own books.
2. Turnover unrounded, at most 0.1700; net as the mean per date times 12.6, D1 less ridge at least −1.00 point, on the 49 dates of 2015–2018; no significance test.
3. One run of S2 decides. The gate row replaces `E10_PLAN.md`'s "fix before going on"; no repair and rerun on these dates.
4. D2 and D3 run as description only (or D1 alone: 100 runs, about 4 CPU-hours).
5. Small caps only; test years 2015–2018 with 2014 as the starting year; training from July 2012; 20 runs; population 500, 20 generations; band 20/40; rank fitness.
6. Banded ridge as E9 built it and saved it, after a check that it is reproduced.
7. The build: a new `dev/e10.py`, records without test results, the report computing everything, a new `scripts/ceres/e10.sge`.
8. The acceptance checks, in particular the five control reports and E9's report unchanged.
9. One array of 30 elements, two test elements first.
10. The go-ahead to build (Opus) and, after review, to submit (Sonnet).
