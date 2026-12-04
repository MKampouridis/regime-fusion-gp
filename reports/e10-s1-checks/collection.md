# E10 S1 checks before WRDS: collection

Plan: `docs/E10_S1_CHECKS_PLAN.md` (approved 4 December 2026). Facts only.

## Submissions

All from ~/regime-fusion-gp on CERES, after `git pull --ff-only` (6abb1f7..67bd0b7, a fast-forward; before it `git status` showed only the untracked `logs/`). Before each submission `qstat -u mkampo` showed no jobs and the check's results folder did not exist.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871749 | `qsub -t 1-2 -tc 2 -v N=60,ARGS="--selection score-rank --check null" scripts/ceres/control.sge` (check A, test elements) | 2026-12-04 09:50:27 | 67bd0b7 | Claude, Sonnet helper |

Test elements (2871749): both ended with `failed` 0 and `exit_status` 0 on compute-1-29 (245 s and 904 s); 11 records under `1a-score-rank-null/P1/ic000/` (n50: 3, n300: 5, n700: 3); no `Traceback`, `Error` or `Killed` in the logs. Records carry `check` "null", selection score-rank, commit 67bd0b7 and `dirty` true (as for the S1 records, `git status` on CERES shows only the untracked `logs/`).

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871756 | `qsub -t 3-60 -tc 58 -v ARGS="--selection score-rank --check null" scripts/ceres/control.sge` (check A, main array) | 2026-12-04 11:13:30 | 67bd0b7 | Claude, Sonnet helper |

Before 2871756: `qstat -u mkampo` showed no jobs; 11 records under `1a-score-rank-null` (the test elements').

## Check A: collection

- 2871756 had left the queue by the 5-minute check after its last element; `qacct`: 58 tasks, all `failed` 0 and `exit_status` 0, wall-clock 17 s to 2,195 s. Logs: 2 (2871749) and 58 (2871756); none contains `Traceback`, `Error` or `Killed`.
- Records: 100 in each of `n50`, `n300` and `n700` under `1a-score-rank-null/P1/ic000/…/t57/`, run numbers exactly 20–119 in each; 300 in all, the same on CERES and after the rsync to this server.
- `python -m regime_fusion.dev control-report --selection score-rank --check null` ran on this server (about 2 s, exit 0, nothing on stderr); its whole output is `control_report_score-rank-null.txt`, its table `control_1a_score_rank_null.csv`.
- I recomputed each learner's mean and two standard errors over the 300 records with a separate script; the figures equal the report's (GP −0.021% per date, 2 SE 0.049%; best single input +0.012%, 0.051%; LightGBM −0.044%, 0.051%; ridge −0.071%, 0.055%).

## Check A: the rule as written

The rule (plan and DECISIONS, 4 December): each learner's mean within two standard errors of zero. Ridge is outside (−0.071% against 0.055%); the other three are inside. The report prints "Verdict: not met; outside two standard errors of zero: ridge." The best single input, the learner that missed on 11 November and 4 December, is inside. By the approved plan, when a learner other than the best single input misses, the check is reported as not met, nothing is rerun and Michael decides; check B's arrays are not submitted until he has.

## Examination of check A (references only)

Plan: `docs/E10_S1_EXAMINATION_PLAN.md` (approved 4 December 2026). Before the first submission: `git pull --ff-only` on CERES (67bd0b7..fa01bbe, a fast-forward; before it `git status` showed only the untracked `logs/`); `qstat -u mkampo` showed the layered-modular-gp arrays 2871760 and 2871761 (118 elements running); `1a-score-rank-nullref` did not exist; 300 records under `1a-score-rank-null` and 1,720 under `1a-score-rank`.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871764 | `qsub -t 1-2 -tc 2 -v N=20,ARGS="--selection score-rank --check nullref" scripts/ceres/control.sge` (test elements) | 2026-12-04 13:02:11 | fa01bbe | Claude, Sonnet helper |

Test elements (2871764): both on compute-0-38, `failed` 0 and `exit_status` 0, 385 s and 393 s, peak memory about 1 GB; 617 records under `1a-score-rank-nullref` (n50 225, n300 205, n700 187), 307 and 310 as the plan states; about 1.6 s a sample at 700 stocks; no `Traceback`, `Error` or `Killed` in the logs; `1a-score-rank-null` still 300 records and `1a-score-rank` 1,720. Their results were not read.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871765 | `qsub -t 3-20 -tc 18 -v ARGS="--selection score-rank --check nullref" scripts/ceres/control.sge` (main array) | 2026-12-04 13:10:52 | fa01bbe | Claude, Sonnet helper |

Before 2871765: 118 layered-modular-gp elements running, none pending (136 with this array); 617 records under `1a-score-rank-nullref`.

### Examination: collection and the rule as written

- 2871765 had left the queue by the 2-minute check after its last element; `qacct`: 18 tasks, all `failed` 0 and `exit_status` 0, wall-clock 288–427 s, peak memory 0.96–1.02 GB. Logs: 2 (2871764) and 18 (2871765); none contains `Traceback`, `Error` or `Killed`.
- Records: 2,000 in each of `n50`, `n300` and `n700` under `1a-score-rank-nullref/P1/ic000/…/t57/`, run numbers exactly 120–2,119 in each; the same on CERES and after the rsync. `1a-score-rank-null` still 300 records, `1a-score-rank` 1,720.
- `python -m regime_fusion.dev control-report --selection score-rank --check nullref` (about 2 s, exit 0, nothing on stderr); its whole output is `control_report_score-rank-nullref.txt`; tables `control_1a_score_rank_nullref.csv` and `…_dates.csv`.
- I recomputed the twelve means and standard errors from the 6,000 records with a separate script; they equal the report's to the printed digits.
- The rule (DECISIONS, 4 December): each of the four books in each of the three cells within three standard errors of zero. All twelve are inside (largest |mean/SE| 1.51: ridge at 300 stocks). The report prints "Verdict: all 12 inside three standard errors of zero." By the approved rule, ridge's miss in check A is read as chance, check A stays recorded as not met by its letter with this examination beside it, and the gate's first part is taken as satisfied; check B's arrays go in under the approved checks plan without a further yes, and the result is reported to MK.

## Check B

Before the first submission: `git pull --ff-only` on CERES (fa01bbe..75fbbc4, a fast-forward; only files under `reports/e10-s1-checks/` changed); `qstat -u mkampo` showed 113 layered-modular-gp elements running, none pending; `1a-score-rank-rare` did not exist.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871784 | `qsub -t 1-2 -tc 2 -v N=60,ARGS="--selection score-rank --check rare --ics 0 0.05" scripts/ceres/control.sge` (test elements) | 2026-12-04 13:20:34 | 75fbbc4 | Claude, Sonnet helper |
| 2871792 | `qsub -t 3-60 -tc 58 -v ARGS="--selection score-rank --check rare --ics 0 0.05" scripts/ceres/control.sge` | 2026-12-04 15:06:59 | 75fbbc4 | Claude (Opus) |
| 2871793 | `qsub -t 1-40 -tc 40 -v ARGS="--selection score-rank --check rare --ics 0.03 0.10 --runs 40" scripts/ceres/control.sge` | 2026-12-04 15:06:59 | 75fbbc4 | Claude (Opus) |

Test elements (2871784): both `failed` 0 and `exit_status` 0; element 1 on compute-3-16 (3,075 s, 6 runs), element 2 on compute-0-27 (6,218 s, 9 runs; IC 0 runs at 315 dates took about 820 s each, against 585 s planned for IC 0.05); no `Traceback`, `Error` or `Killed` in the logs; 15 records, all under `1a-score-rank-rare` (P3/ic000 5, P3/ic005 4, P4/ic005 6), carrying `check` "rare", selection score-rank, commit 75fbbc4 and `dirty` true (`git status` on CERES shows only the untracked `logs/`); `1a-score-rank` still 1,720 records and `1a-score-rank-null` 300. Their results were not read.

Before 2871792 and 2871793: `qstat -u mkampo` showed 7 layered-modular-gp elements (2871761) running; 15 records under `1a-score-rank-rare` (the test elements'). After: 105 check B elements running.

Main and descriptive arrays: 2871792 (58 elements, last ended 17:30:23 UTC) and 2871793 (40 elements, last ended 16:59:03 UTC); `qacct`: all 98 `failed` 0 and `exit_status` 0; 98 logs, none with `Traceback`, `Error` or `Killed`. Records under `1a-score-rank-rare` on CERES: 460, as planned (P3 IC 0: 100; P3 and P4 at IC 0.05: 100 each; P3 and P4 at IC 0.03 and 0.10: 40 each); `1a-score-rank` still 1,720 and `1a-score-rank-null` 300. The rsync brought the 460 records to this server.

- `python -m regime_fusion.dev control-report --selection score-rank --check rare` ran on this server (exit 0, nothing on stderr); its whole output is `control_report_score-rank-rare.txt`, its tables `control_1a_score_rank_rare.csv` and `control_1a_score_rank_rare_spells.csv`.
- The rule as written (found in at least 80 of 100 runs at IC 0.05, P3 and P4 separately), applied by Claude (Opus): P3 91 of 100 (chance 6%), met; P4 98 of 100 (chance 14%), met. Check B is met for both plants.
