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
