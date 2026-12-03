# E10 stage S1 positive control: collection

Collected 3 December 2026 from CERES (`~/rfgp-small/results/dev-control/1a-score-book` and `1a-score-rank`). Facts only.

## Submissions

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871702 | test job, 4 elements; ARGS not recorded here; 8 records written under ~/rfgp-small/results/dev-control/1a-score-book | 3 December 2026 (time not recorded) | not recorded | Michael |
| 2871706 | `qsub -t 1-60 -tc 60 -v ARGS="--selection score-book --plants P1 P2 P3 P4" scripts/ceres/control.sge` | 2026-12-03 19:45:57 | 6abb1f7 | Claude, Sonnet helper |
| 2871707 | `qsub -t 1-60 -tc 60 -v ARGS="--selection score-rank --plants P1 P2 P3 P4" scripts/ceres/control.sge` | 2026-12-03 19:46:04 | 6abb1f7 | Claude, Sonnet helper |
| 2871708 | `qsub -t 1-20 -tc 20 -v ARGS="--selection score-book --long" scripts/ceres/control.sge` | 2026-12-03 19:46:04 | 6abb1f7 | Claude, Sonnet helper |
| 2871709 | `qsub -t 1-20 -tc 20 -v ARGS="--selection score-rank --long" scripts/ceres/control.sge` | 2026-12-03 19:46:05 | 6abb1f7 | Claude, Sonnet helper |

## Runs

- All four arrays had left the queue by 21:27 UTC (10-minute `qstat` checks; the last check that showed them was at 21:17).
- Logs: 60, 60, 20 and 20 files (`logs/rfgp-control.o<job>.<task>`); none contains `Traceback`, `Error` or `Killed`.
- `qacct`: every task of the four jobs has `failed` 0 and `exit_status` 0.
- Records (`run*.json`), on CERES and after the copy to this server:

| Selection | P1 | P2 | P3 | P4 | Total | of which long samples (d150, d315) |
|---|---|---|---|---|---|---|
| score-book | 400 | 400 | 460 | 460 | 1,720 | 120 (P3 60, P4 60) |
| score-rank | 400 | 400 | 460 | 460 | 1,720 | 120 (P3 60, P4 60) |

  These are the counts `control.jobs_1a` gives for the submitted arguments (1,600 short-sample runs on P1–P4, 120 long-sample runs on P3–P4).
- The checkout on CERES is 6abb1f7 with no changes to tracked files (`git status` shows only the untracked `logs/`).

## Reports

- `python -m regime_fusion.dev control-report --selection score-book` and `--selection score-rank` ran on this server, each in about 2 s, exit 0, nothing on stderr. Their whole output is `control_report_score-book.txt` and `control_report_score-rank.txt`.
- The tables they wrote to `~/rfgp-small/results/` are copied here: `control_1a_score_book.csv`, `control_1a_score_rank.csv` and the long-sample tables `control_1a_score_book_long.csv`, `control_1a_score_rank_long.csv`.
- The section "Control 1B" at the end of each report comes from older runs (`$RFGP_DATA_DIR/results/dev-control/1b`), not from these jobs.
