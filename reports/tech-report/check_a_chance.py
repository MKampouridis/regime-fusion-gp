"""Chance levels of check A by cell size (tech report, Table 5 chance column).

Share of the 300 check-A runs (nothing planted, score-rank, 57 training dates)
counted as finding each plant, by number of stocks. Run from the repo root:
  PYTHONPATH=src .venv/bin/python reports/tech-report/check_a_chance.py
Written by Claude (Opus) from the figure check of docs/tech-report/DRAFT.md.
"""
import pandas as pd
from regime_fusion.dev import control as c, small

base = small.SMALL_DIR / "results" / c.CAMPAIGN
f = pd.DataFrame([c._flat_check(r) for r in c._records(base / c.part_1a("score-rank", "null"))])
cols = [f"found_{p}" for p in c.PLANTS]
print(f"check A records: {len(f)}")
print("runs by stocks:", f.groupby("stocks").size().to_dict())
print("share found, by stocks:")
print(f.groupby("stocks")[cols].mean().round(3).to_string())
print("share found, all:")
print(f[cols].mean().round(4).to_string())
