# E10 stage S2: collection

Plan: `docs/E10_S2_PLAN.md` (approved by Michael on 5 December 2026; `docs/DECISIONS.md`, row of 2026-12-05). Built by Claude (Opus), reviewed independently (no blocking findings; the two "should fix" items and the nits applied before any submission).

## Before the first submission

- Commit CERES runs: b978b4e, from `git pull --ff-only` in ~/regime-fusion-gp (75fbbc4..b978b4e, a fast-forward); `git status --short` afterwards: only the untracked `logs/`.
- `qstat -u mkampo`: 2 elements running (llm-primitives-stgp 2871902).
- `~/rfgp-small/results/dev-e10` did not exist.
- Records in the four control folders: `1a-score-rank` 1,720, `-null` 300, `-nullref` 6,000, `-rare` 460.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871903 | `qsub -t 1-2 -tc 2 -v N=30,ARGS="--universe small" scripts/ceres/e10.sge` (two test elements, 24 runs, 8 of them D1) | 2026-12-05 11:57:42 | b978b4e | Claude (Opus) |

Test elements (2871903): element 1 on compute-1-39 (708 s, 8 runs), element 2 on compute-0-23 (1,602 s, 16 runs); both `failed` 0 and `exit_status` 0, peak memory 1,010 and 986 MB; logs end with the last run, no `Traceback`, `Error` or `Killed`. 24 records, all under `dev-e10` (8 D1, 8 D2, 8 D3); each with the rung, year and run of its path, run from 0 to 19, campaign `dev-e10`, universe `small`, rank fitness, budget population 500 and 20 generations, band 0.2/0.4, a 64-character `test_scores_sha256`, and no test result; no D1 model with IF or conditions. Size limits are checked by the report (`check_record`). Control folders unchanged: 1,720, 300, 6,000 and 460 records. The training fitness was not read (it appears in the logs). Before the rest: 61 llm-primitives-stgp elements in `qstat` (60 running); 28 more makes at most 88.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871911 | `qsub -t 3-30 -tc 28 -v ARGS="--universe small" scripts/ceres/e10.sge` | 2026-12-05 12:28:43 | b978b4e | Claude (Opus) |
