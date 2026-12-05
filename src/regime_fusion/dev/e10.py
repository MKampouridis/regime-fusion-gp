"""E10, stage S2: the scoring GP on the small caps, traded with banded holdings (docs/E10_S2_PLAN.md).

Three rungs of ``score.evolve_score`` with the rank fitness: D1 without IF, D2 with IF on E9's two stock-context
inputs (``e9.CONTEXT``), D3 also on the three market-state percentiles (``e9.CONTEXT + e9.STATE``). Inputs are E9's
17 factors as unsigned ranks (``e9.build_inputs``); folds are E9's (``e9.folds``): for each test year 2014-2018,
training is every earlier date except the last one before the year. Population 500, 20 generations; the model is
the fittest of the last generation. The rank fitness does not use costs, so the GP is given zero costs.

A run's record holds its model and no test result: books need the year before, which would force the years to
run in order, so every result is computed by ``report`` from the stored models, and a run is independent of every
other. The record keeps a SHA-256 digest of the model's scores on its test dates (``scores_digest``); the report
rebuilds the scores and stops if a digest differs.

The reported book of a rung: per test year, ``score.ensemble_score`` of the year's models on its test dates; the
five years joined; one banded book (enter in the top 20%, leave below the top 40%) built without a break from the
first test date of 2014 by ``e9._evaluate_book``, the function that builds E9's benchmark books. Each run number's
own book (run k's models over the five years) is built the same way. The two marks (``marks``) are applied to D1's
ensemble book on the dates of 2015-2018 against "ridge, banded 20/40" as E9 saved it (``e9_benchmarks.csv``).

Seeds: ``make_rng(base_seed, "dev", "dev-e10", universe, year, run)``, never the rung, so the rungs are paired.
Records go to ``<universe dir>/results/dev-e10/<rung>/<year>/run<NN>.json``. Development data only.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from regime_fusion import provenance
from regime_fusion.config import load_config
from regime_fusion.dev import crosssection as C
from regime_fusion.dev import e9
from regime_fusion.dev import score as S
from regime_fusion.seeds import make_rng

CAMPAIGN = "dev-e10"
RUNGS = {"D1": (), "D2": e9.CONTEXT, "D3": e9.CONTEXT + e9.STATE}      # rung -> the IF inputs
FITNESS = "rank"
BUDGET = e9.BUDGET
ENTER, LEAVE = 0.2, 0.4
RUNS = 20
TEST_YEARS = e9.TEST_YEARS
MAIN_YEARS = e9.MAIN_YEARS
DECIDING_RUNG = "D1"
RIDGE = "ridge, banded 20/40"
TURNOVER_MARK = 0.17              # D1's mean turnover a period, unrounded, at most this
NET_MARK = -0.01                  # D1's net result a year less ridge's, at least this (one point)
TOLERANCE = 1e-12                 # floating-point slack in applying the marks (a mean of 0.17s is not always 0.17)
PER_YEAR = 252 / C.H


# ---------------------------------------------------------------------------------------------- runs
def groups() -> dict[str, list[str]]:
    """The branches' inputs: the 11 fundamental and the 6 technical factors."""
    return {"FA": [f"fa:{f}" for f in e9.FA_FACTORS], "TA": [f"ta:{f}" for f in e9.TA_FACTORS]}


def input_names(rung: str) -> list[str]:
    return [n for g in groups().values() for n in g] + list(RUNGS[rung])


def path(universe: str, rung: str, year: int, run_number: int) -> Path:
    return e9.universe_dir(universe) / "results" / CAMPAIGN / rung / str(year) / f"run{run_number:02d}.json"


def seed_keys(universe: str, year: int, run_number: int) -> tuple:
    """The keys of a run's seed after the base seed: never the rung."""
    return ("dev", CAMPAIGN, universe, year, run_number)


def scores_digest(scores: np.ndarray) -> str:
    """SHA-256 of a date x stock score array: its shape, where it is finite, and its finite values exactly
    (every NaN counts alike, whatever its bit pattern)."""
    a = np.ascontiguousarray(scores, dtype=np.float64)
    finite = np.isfinite(a)
    h = hashlib.sha256()
    h.update(repr(a.shape).encode())
    h.update(np.ascontiguousarray(finite).tobytes())
    h.update(np.ascontiguousarray(np.where(finite, a, 0.0)).tobytes())
    return h.hexdigest()


def _test_scores(model: S.ScoreModel, ctx: e9.Context, test: np.ndarray, rung: str) -> np.ndarray:
    names = input_names(rung)
    return model.score({n: ctx.inputs[n][test] for n in names}, np.isfinite(ctx.hedged[test]))


def run(universe: str, rung: str, year: int, run_number: int, write: bool = True, *,
        ctx: e9.Context | None = None, budget: dict[str, int] | None = None) -> dict[str, Any]:
    """Evolve one rung's model on the fold's training dates (rank fitness, zero costs) and record it, with the
    digest of its scores on the test dates. ``ctx`` and ``budget`` are for tests."""
    if rung not in RUNGS:
        raise ValueError(f"unknown rung {rung!r}")
    if year not in TEST_YEARS:
        raise ValueError(f"unknown test year {year}")
    started = time.perf_counter()
    config = load_config()
    ctx = e9.context(universe) if ctx is None else ctx
    budget = dict(BUDGET if budget is None else budget)
    train, test = e9.folds(ctx.dates)[year]
    names = input_names(rung)
    hedged = ctx.hedged[train]
    rng = make_rng(config.base_seed, *seed_keys(universe, year, run_number))
    best = S.evolve_score({n: ctx.inputs[n][train] for n in names}, groups(), hedged, np.zeros_like(hedged),
                          fitness=FITNESS, if_inputs=RUNGS[rung], budget=budget, rng=rng, enter=ENTER, leave=LEAVE)
    scores = _test_scores(best, ctx, test, rung)
    record = {
        "campaign": CAMPAIGN, "universe": universe, "rung": rung, "year": year, "run": run_number,
        "budget": budget, "band": {"enter": ENTER, "leave": LEAVE}, "fitness_kind": FITNESS,
        "if_inputs": list(RUNGS[rung]),
        "model": best.describe(), "tree": best.to_record(), "fitness": float(best.fitness),
        "inputs_used": best.inputs_used(),
        "nodes": {"fusion": len(best.fusion), **{s: len(t) for s, t in best.branches.items()}},
        "train_dates": [d.strftime("%Y-%m-%d") for d in ctx.dates[train]],
        "test_dates": [d.strftime("%Y-%m-%d") for d in ctx.dates[test]],
        "test_scores_sha256": scores_digest(scores),
        "seconds": round(time.perf_counter() - started, 2),
    }
    record["provenance"] = provenance.collect(
        config, experiment=CAMPAIGN, universe=universe, e10_rung=rung, year=year, run=run_number, budget=budget,
        fitness=FITNESS, if_inputs=list(RUNGS[rung]), enter=ENTER, leave=LEAVE,
        seed_keys=list(seed_keys(universe, year, run_number)))
    if write:
        provenance.write(path(universe, rung, year, run_number), record)
    return record


def run_job(job: tuple) -> str:
    record = run(*job)
    return f"{job}: fitness {record['fitness']:.3f}, {record['seconds']:.0f} s"


def jobs(universe: str, rungs=tuple(RUNGS), years=TEST_YEARS, runs: int = RUNS) -> list[tuple]:
    """Unfinished runs as (universe, rung, year, run) tuples. Every run is independent of the others."""
    return [(universe, r, y, k) for y in sorted(set(years)) for r in rungs for k in range(runs)
            if not path(universe, r, y, k).exists()]


# ---------------------------------------------------------------------------------------------- books
def test_rows(ctx: e9.Context, years=TEST_YEARS) -> np.ndarray:
    """The panel positions of the test dates of ``years``, in order."""
    fold_map = e9.folds(ctx.dates, years)
    return np.concatenate([fold_map[y][1] for y in sorted(fold_map)])


def book(score: np.ndarray, ctx: e9.Context, rows: np.ndarray) -> pd.DataFrame:
    """The banded long book (20/40) of a score given on the panel positions ``rows`` (one row each), built
    without a break from zero holdings at the first row by ``e9._evaluate_book``, as E9's benchmark books."""
    index, columns = ctx.dates[rows], ctx.panel.forward.columns
    frame = pd.DataFrame(np.asarray(score, dtype=float), index=index, columns=columns)
    resid = pd.DataFrame(ctx.hedged[rows], index=index, columns=columns)
    costs = pd.DataFrame(ctx.cost[rows], index=index, columns=columns)
    return e9._evaluate_book(frame, resid, costs, banded=True)


def ensemble_scores(models_by_year: dict[int, list[S.ScoreModel]], ctx: e9.Context) -> tuple[np.ndarray, np.ndarray]:
    """Per year, ``ensemble_score`` of the year's models on its test dates; the years joined in order. Returns
    the panel positions and the scores on them."""
    fold_map = e9.folds(ctx.dates)
    names = sorted({n for r in RUNGS for n in input_names(r)})
    rows, parts = [], []
    for year in sorted(models_by_year):
        test = fold_map[year][1]
        parts.append(S.ensemble_score(models_by_year[year], {n: ctx.inputs[n][test] for n in names},
                                      np.isfinite(ctx.hedged[test])))
        rows.append(test)
    return np.concatenate(rows), np.vstack(parts)


def ensemble_book(models_by_year: dict[int, list[S.ScoreModel]], ctx: e9.Context) -> pd.DataFrame:
    rows, scores = ensemble_scores(models_by_year, ctx)
    return book(scores, ctx, rows)


# ---------------------------------------------------------------------------------------------- records
def load_records(universe: str, rungs=tuple(RUNGS)) -> dict[str, list[dict]]:
    """Per rung folder, its records, each with ``_where``: the (universe, rung, year, run) its path names."""
    out = {}
    for rung in rungs:
        files = sorted((e9.universe_dir(universe) / "results" / CAMPAIGN / rung).glob("*/run*.json"))
        recs = []
        for p in files:
            if p.name.endswith(".provenance.json"):
                continue
            rec = json.loads(p.read_text())
            rec["_where"] = (universe, rung, int(p.parent.name), int(p.stem[3:]))
            recs.append(rec)
        if recs:
            out[rung] = recs
    return out


def _dates(ctx: e9.Context, positions: np.ndarray) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in ctx.dates[positions]]


def check_record(record: dict, ctx: e9.Context) -> S.ScoreModel:
    """The record's model, after checking (a ValueError otherwise) that the record is what its place says
    (``_where``, set by ``load_records``: universe, rung, year and run), that it was made with the plan's
    settings (campaign, budget, rank fitness, band 20/40, the rung's IF inputs), that its training and test
    dates are the fold's, that the model is within the size limits (and has no IF in D1), and that the model's
    rebuilt test scores have the record's digest. The digest is written by the same process that writes the
    model, so it guards against accidental edits and code drift (a model that no longer scores as it did),
    not against deliberate changes."""
    rung, year, number = record.get("rung"), int(record.get("year", -1)), int(record.get("run", -1))
    label = f"E10 {rung} {year} run {number}"
    where = record.get("_where")
    if where is not None and tuple(where) != (record.get("universe"), rung, year, number):
        raise ValueError(f"{label}: the record does not match its place {tuple(where)}")
    if rung not in RUNGS or year not in TEST_YEARS or not 0 <= number < RUNS:
        raise ValueError(f"{label}: not a run of the plan")
    expected = {"campaign": CAMPAIGN, "budget": dict(BUDGET), "fitness_kind": FITNESS,
                "band": {"enter": ENTER, "leave": LEAVE}, "if_inputs": list(RUNGS[rung])}
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"{label}: {key} is {record.get(key)!r}, not the plan's {value!r}")
    train, test = e9.folds(ctx.dates)[year]
    if _dates(ctx, train) != record.get("train_dates"):
        raise ValueError(f"{label}: the record's training dates are not the fold's")
    if _dates(ctx, test) != record.get("test_dates"):
        raise ValueError(f"{label}: the record's test dates are not the fold's")
    model = S.ScoreModel.from_record(record["tree"])
    if not S.within_limits(model):
        raise ValueError(f"{label}: the model breaks the size limits")
    if not RUNGS[rung] and any(n[0] in ("IFS", "COND") for t in (model.fusion, *model.branches.values()) for n in t):
        raise ValueError(f"{label}: a {rung} model holds IF")
    if scores_digest(_test_scores(model, ctx, test, rung)) != record["test_scores_sha256"]:
        raise ValueError(f"{label}: the rebuilt test scores differ from the record's digest")
    return model


def completeness(records: list[dict], runs: int = RUNS, years=TEST_YEARS) -> tuple[bool, str]:
    """Whether the records are exactly runs 0 to ``runs`` - 1 in each of ``years``, and if not, why."""
    problems = []
    for year in years:
        numbers = sorted(int(r["run"]) for r in records if int(r["year"]) == year)
        if numbers != list(range(runs)):
            missing = sorted(set(range(runs)) - set(numbers))
            extra = sorted(set(numbers) - set(range(runs))) + sorted({n for n in numbers if numbers.count(n) > 1})
            problems.append(f"{year}: {len(numbers)} records" + (f", missing {missing}" if missing else "")
                            + (f", unexpected {extra}" if extra else ""))
    others = sorted({int(r["year"]) for r in records} - set(years))
    if others:
        problems.append(f"records of other years {others}")
    return (not problems), "; ".join(problems)


def ridge_check(fresh: pd.DataFrame | None, saved: pd.DataFrame | None) -> str | None:
    """None if the recomputed banded ridge book equals the saved one (same dates, columns and missing entries,
    every value within 1e-12); otherwise why not."""
    if fresh is None or saved is None:
        return "banded ridge is missing"
    if not fresh.index.equals(saved.index):
        return "the recomputed banded ridge has other dates than the saved one"
    if list(fresh.columns) != list(saved.columns):
        return "the recomputed banded ridge has other columns than the saved one"
    a, b = fresh.to_numpy(dtype=float), saved.to_numpy(dtype=float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return "the recomputed and the saved banded ridge have missing values in different places"
    worst = float(np.nanmax(np.abs(a - b))) if np.isfinite(a).any() else 0.0
    if not worst <= 1e-12:
        return f"the recomputed banded ridge differs from the saved one by up to {worst:.2e}"
    return None


# ---------------------------------------------------------------------------------------------- the marks
def marks(d1: pd.DataFrame | None, ridge: pd.DataFrame | None, complete: bool, reason: str = "",
          ridge_problem: str | None = None) -> dict[str, Any]:
    """The plan's two marks on D1's ensemble book and banded ridge, over the dates of 2015-2018. Turnover: the
    mean per date, at most 0.1700. Net: D1's mean net per date times 12.6 less ridge's, at least -1.00 point.
    Both are compared with a slack of ``TOLERANCE`` (1e-12) for floating-point rounding only (the mean of a
    hundred 0.17s is 0.17000000000000004). A verdict needs a complete set of D1 records and the same dates on
    both sides; otherwise "No verdict" (``verdict`` False). If banded ridge as saved is not reproduced
    (``ridge_problem``, from ``ridge_check``), the net mark has no verdict (``net_met`` None, why in
    ``net_reason``)."""
    out: dict[str, Any] = {"verdict": False, "reason": "", "dates": np.nan, "turnover": np.nan,
                           "turnover_met": None, "d1_net": np.nan, "ridge_net": np.nan, "difference": np.nan,
                           "net_met": None, "net_reason": ""}
    if not complete:
        out["reason"] = f"D1's records are not exactly runs 0-{RUNS - 1} in each test year ({reason})"
        return out
    if d1 is None or ridge is None:
        out["reason"] = "D1's book or banded ridge is missing"
        return out
    a = d1[d1.index.year.isin(MAIN_YEARS)]
    b = ridge[ridge.index.year.isin(MAIN_YEARS)]
    if not a.index.equals(b.index):
        out["reason"] = "D1's dates and banded ridge's differ"
        return out
    turnover = float(a["turnover"].mean())
    d1_net, ridge_net = float(a["net"].mean() * PER_YEAR), float(b["net"].mean() * PER_YEAR)
    out.update(verdict=True, dates=int(len(a)), turnover=turnover, turnover_met=bool(turnover <= TURNOVER_MARK + TOLERANCE),
               d1_net=d1_net, ridge_net=ridge_net, difference=d1_net - ridge_net,
               net_met=bool(d1_net - ridge_net >= NET_MARK - TOLERANCE))
    if ridge_problem is not None:
        out.update(net_met=None, net_reason=f"banded ridge as saved is not reproduced ({ridge_problem})")
    return out


def mark_lines(m: dict[str, Any]) -> list[str]:
    if not m["verdict"]:
        return [f"  No verdict: {m['reason']}."]

    def word(flag):
        return "met" if flag else "not met"

    net = (f"  Net: D1 {100 * m['d1_net']:.4f}% a year, banded ridge {100 * m['ridge_net']:.4f}%, difference "
           f"{100 * m['difference']:+.4f} points (mark: at least {100 * NET_MARK:+.2f}): {word(m['net_met'])}.")
    if m["net_met"] is None:
        net = f"  Net: No verdict: {m['net_reason']}."
    return [f"  (both marks are compared with a slack of {TOLERANCE:g}, for floating-point rounding only)",
            f"  Turnover: D1's mean turnover over the {m['dates']} dates of 2015-2018 is {m['turnover']:.6f} "
            f"(mark: at most {TURNOVER_MARK:.4f}): {word(m['turnover_met'])}.", net]


# ---------------------------------------------------------------------------------------------- report
def _saved_benchmarks(universe: str) -> dict[str, pd.DataFrame]:
    """E9's benchmark books as E9 saved them (``e9_benchmarks.csv``); never recomputed here."""
    file = e9.universe_dir(universe) / "results" / "e9_benchmarks.csv"
    if not file.exists():
        raise FileNotFoundError(f"{file} is missing: the benchmarks are read as E9 saved them")
    return e9._load_benchmarks(universe)


def _shown(table: pd.DataFrame) -> pd.DataFrame:
    shown = table.assign(**{c: 100 * table[c] for c in ("gross_return", "net_return")})
    shown = shown.rename(columns={"gross_return": "gross %/yr", "net_return": "net %/yr"})
    for c in [f"net_{y}" for y in MAIN_YEARS] + ["net_2014_extra"]:
        shown[c] = 100 * shown[c]
    return shown


def report(universe: str) -> pd.DataFrame:
    """Check every record (``check_record``: its place, the plan's settings, its dates and its digest; the
    report stops at the first that fails), build each rung's ensemble book and each run number's own book
    (none of D1's unless its set is complete), print E9's table for them and every benchmark, the check that
    banded ridge as saved is reproduced, the two marks, and the description outside the marks; write the
    tables to ``<dir>/results/``."""
    config = load_config()
    ctx = e9.context(universe)
    records = load_records(universe)
    bench = _saved_benchmarks(universe)
    out_dir = e9.universe_dir(universe) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    models: dict[str, dict[int, dict[int, S.ScoreModel]]] = {}
    for rung, recs in records.items():
        models[rung] = {}
        for rec in recs:
            models[rung].setdefault(int(rec["year"]), {})[int(rec["run"])] = check_record(rec, ctx)

    complete, reason = completeness(records.get(DECIDING_RUNG, []))
    ensembles, own_rows, notes = {}, [], []
    for rung, by_year in models.items():
        missing = [y for y in TEST_YEARS if y not in by_year]
        if rung == DECIDING_RUNG and not complete:
            # nothing of D1's results is built or shown from a partial set
            notes.append(f"{rung}: not exactly runs 0-{RUNS - 1} in each test year ({reason}), so no book "
                         f"is built or shown")
            continue
        if missing:
            notes.append(f"{rung}: no records for {missing}, so no book")
            continue
        ensembles[rung] = ensemble_book({y: [by_year[y][k] for k in sorted(by_year[y])] for y in TEST_YEARS}, ctx)
        for k in sorted(set.intersection(*(set(by_year[y]) for y in TEST_YEARS))):
            row = e9._row(f"GP {rung} run {k}", ensemble_book({y: [by_year[y][k]] for y in TEST_YEARS}, ctx))
            own_rows.append({"rung": rung, "run": k, **row})
    own = pd.DataFrame(own_rows)

    rows = []
    for rung, frame in ensembles.items():
        sizes = sorted({len(models[rung][y]) for y in TEST_YEARS})
        rows.append(e9._row(f"GP {rung} ensemble of {'/'.join(map(str, sizes))} runs", frame))
        part = own[own["rung"] == rung].drop(columns=["rung", "run", "line"]) if len(own) else pd.DataFrame()
        if len(part):
            for what, values in (("mean", part.mean()), ("lowest", part.min()), ("highest", part.max())):
                rows.append({"line": f"GP {rung} own books, {what} of {len(part)}", **values.to_dict()})
    rows += [e9._row(k, v) for k, v in bench.items()]
    table = pd.DataFrame(rows)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"E10 S2, {universe} caps: the scoring GP (rank fitness), banded 20/40 books, hedged, tiered costs, "
          f"test years 2015-2018 (by-year net sums in %; 2014 is an extra year)")
    for rung in RUNGS:
        recs = records.get(rung, [])
        counts = ", ".join(f"{y}: {sum(int(r['year']) == y for r in recs)}" for y in TEST_YEARS)
        print(f"  {rung} records ({len(recs)}): {counts}")
    for note in notes:
        print(f"  {note}")
    print(_shown(table).round(2).to_string(index=False))

    problem = ridge_check(e9.benchmarks(universe, ctx).get(RIDGE), bench.get(RIDGE))
    print(f"\nBanded ridge recomputed (e9.benchmarks) against the saved e9_benchmarks.csv: "
          f"{'reproduced (same dates and missing values, every value within 1e-12)' if problem is None else 'NOT reproduced: ' + problem}")
    m = marks(ensembles.get(DECIDING_RUNG), bench.get(RIDGE), complete, reason, problem)
    m["ridge_reproduced"] = problem is None
    print("\nThe two marks (D1's ensemble book, 2015-2018; no consequence is drawn here):")
    for line in mark_lines(m):
        print(line)

    print("\nDescription, outside the marks")

    def main_part(frame):
        return frame[frame.index.year.isin(MAIN_YEARS)]

    def rng_for(name):
        return make_rng(config.base_seed, "dev", CAMPAIGN, "report", universe, name)

    firsts = {y: e9.folds(ctx.dates)[y][1][0] for y in MAIN_YEARS}
    first_dates = pd.DatetimeIndex([ctx.dates[p] for p in firsts.values()])
    print("  Turnover on the first test date of each year (the models change) against the other dates, 2015-2018:")
    for rung, frame in ensembles.items():
        main = main_part(frame)["turnover"]
        on = main[main.index.isin(first_dates)]
        print(f"    {rung}: first dates {on.mean():.4f} ({len(on)} dates), other dates "
              f"{main[~main.index.isin(first_dates)].mean():.4f} ({int((~main.index.isin(first_dates)).sum())} dates)")
    pairs = [("D1", RIDGE), ("D2", "D1"), ("D3", "D1")]
    print("  Net differences, 2015-2018 (one-sided block-bootstrap p that the first is ahead; mean block 3, "
          "10,000 resamples):")
    for a, b in pairs:
        fa = ensembles.get(a)
        fb = bench.get(b) if b == RIDGE else ensembles.get(b)
        if fa is None or fb is None:
            print(f"    {a} less {b}: not available")
            continue
        diff = (main_part(fa)["net"] - main_part(fb)["net"].reindex(main_part(fa).index)).dropna()
        p = e9.bootstrap_mean_p(diff.to_numpy(), rng_for(f"{a}-less-{b}")) if len(diff) >= 2 else np.nan
        print(f"    {a} less {b}: {100 * diff.mean() * PER_YEAR:+.2f}% a year over {len(diff)} dates, p = {p:.4f}")
    if DECIDING_RUNG in ensembles:
        d1 = main_part(ensembles[DECIDING_RUNG])
        p1 = e9.bootstrap_mean_p(d1["gross"].to_numpy(), rng_for("rule1"))
        print(f"  E9's rule 1 on D1 (skill): result before costs {100 * d1['gross'].mean() * PER_YEAR:.2f}% a year; "
              f"one-sided p = {p1:.4f}: {'holds' if p1 < 0.05 else 'does not hold'}.")
        by_year = d1["net"].groupby(d1.index.year).sum()
        total, positive = float(d1["net"].sum()), int((by_year > 0).sum())
        print(f"  E9's rule 2 on D1 (profit): net sum over 2015-2018 {100 * total:.1f}%, positive in {positive} of "
              f"{len(by_year)} years ({', '.join(f'{y}: {100 * v:.1f}%' for y, v in by_year.items())}): "
              f"{'holds' if total > 0 and positive >= 3 else 'does not hold'}.")
    for rung, recs in records.items():
        counts = pd.Series([n for r in recs for n in r["inputs_used"]]).value_counts()
        print(f"\n{rung}: inputs most often used in the {len(recs)} final models: "
              + ", ".join(f"{n} ({c})" for n, c in counts.head(8).items()))
        print(f"  three {rung} models with the best training fitness:")
        for r in sorted(recs, key=lambda r: r["fitness"], reverse=True)[:3]:
            print(f"    test {r['year']}, run {r['run']}, fitness {r['fitness']:.3f}\n      "
                  + r["model"].replace("\n", "\n      "))

    table.to_csv(out_dir / "e10_report.csv", index=False)
    own.to_csv(out_dir / "e10_own_books.csv", index=False)
    pd.DataFrame([m]).to_csv(out_dir / "e10_marks.csv", index=False)
    long = (pd.concat({r: f.rename_axis("date") for r, f in ensembles.items()}, names=["rung"]).reset_index()
            if ensembles else pd.DataFrame(columns=["rung", "date", "gross", "net", "turnover", "share"]))
    long.to_csv(out_dir / "e10_books.csv", index=False)
    return table


__all__ = ["run", "run_job", "jobs", "path", "seed_keys", "scores_digest", "book", "ensemble_scores", "ensemble_book",
           "load_records", "check_record", "completeness", "marks", "mark_lines", "report"]
