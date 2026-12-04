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
