import json

import numpy as np
import pandas as pd
import pytest

from regime_fusion.config import load_config
from regime_fusion.dev import __main__ as cli
from regime_fusion.dev import control
from regime_fusion.dev import crosssection as C
from regime_fusion.dev import e9, e10
from regime_fusion.dev import factors as F
from regime_fusion.dev import score as S
from regime_fusion.seeds import derive_seed
from regime_fusion.testing import check_no_lookahead

NAN = np.nan
TINY = {"population": 16, "generations": 1}


def long_panel(stocks=30, dates=81, seed=0):
    """81 decision dates 20 sessions apart from July 2012, as the small-cap panel."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2012-07-02", periods=dates * 20)[::20][:dates]
    columns = [f"S{i}" for i in range(stocks)]

    def frame(values):
        return pd.DataFrame(values, index=index, columns=columns)

    member = frame(np.ones((dates, stocks), dtype=bool))
    member.iloc[:5, 0] = False
    factors = {}
    for name in F.SIGNS:
        values = rng.normal(0, 1, (dates, stocks))
        values[rng.random(values.shape) < 0.1] = NAN
        factors[name] = frame(values).where(member)
    forward = frame(rng.normal(0.01, 0.1, (dates, stocks))).where(member)
    value = frame(rng.lognormal(15, 1, (dates, stocks))).where(member)
    beta = frame(rng.uniform(0.5, 1.5, (dates, stocks)))
    return C.Panel(index, factors, forward, member, beta, value, forward.mean(axis=1))


def long_context(seed=0):
    panel = long_panel(seed=seed)
    rng = np.random.default_rng(seed + 1)
    shape = panel.member.shape
    names = [f"fa:{f}" for f in e9.FA_FACTORS] + [f"ta:{f}" for f in e9.TA_FACTORS] + list(e9.CONTEXT) + list(e9.STATE)
    inputs = {n: rng.uniform(-1, 1, shape) for n in names}
    for n in names:
        inputs[n][rng.random(shape) < 0.05] = NAN
    for n in e9.STATE:                                  # one value per date, as the market state
        inputs[n] = np.repeat(rng.uniform(-1, 1, (shape[0], 1)), shape[1], axis=1)
    hedged = rng.normal(0, 0.05, shape)
    hedged[rng.random(shape) < 0.08] = NAN              # some stocks cannot be traded on some dates
    cost = rng.choice([0.001, 0.0035, 0.01, 0.02], size=shape)
    cost[rng.random(shape) < 0.05] = NAN                # a missing cost counts as COST_BELOW
    return e9.Context(panel, inputs, hedged, cost, rng.normal(0, 0.2, shape[0]))


@pytest.fixture
def ctx_in(tmp_path, monkeypatch):
    ctx = long_context()
    monkeypatch.setattr(e9.small, "SMALL_DIR", tmp_path)
    monkeypatch.setitem(e9._CONTEXTS, "small", ctx)
    return ctx


def same_except_time(a, b):
    skip = {"seconds", "provenance"}
    return {k: v for k, v in a.items() if k not in skip} == {k: v for k, v in b.items() if k not in skip}


# ------------------------------------------------------------------------------------------ runs
def test_the_synthetic_panel_has_the_five_test_years():
    ctx = long_context()
    folds = e9.folds(ctx.dates)
    assert sorted(folds) == list(e10.TEST_YEARS)
    assert len(e10.test_rows(ctx)) == sum(len(t) for _, t in folds.values())


def test_a_run_repeats_exactly_and_its_model_gives_back_the_same_scores(monkeypatch):
    monkeypatch.setattr(e10, "BUDGET", TINY)       # check_record wants the plan's budget: here the tiny one
    ctx = long_context()
    a = e10.run("small", "D3", 2016, 4, write=False, ctx=ctx)
    b = e10.run("small", "D3", 2016, 4, write=False, ctx=ctx)
    assert same_except_time(a, b)
    for key in ("rung", "year", "run", "budget", "band", "model", "tree", "fitness", "inputs_used", "nodes",
                "train_dates", "test_dates", "test_scores_sha256", "seconds", "provenance"):
        assert key in a, key
    assert a["band"] == {"enter": 0.2, "leave": 0.4} and a["budget"] == TINY and a["fitness_kind"] == "rank"
    assert not any(k.startswith("test_net") or k.startswith("test_gross") or k == "final_weights" for k in a)
    # the stored model gives back exactly the scores the digest was taken of
    model = e10.check_record(json.loads(json.dumps(a)), ctx)
    test = e9.folds(ctx.dates)[2016][1]
    scores = model.score({n: ctx.inputs[n][test] for n in e10.input_names("D3")}, np.isfinite(ctx.hedged[test]))
    assert e10.scores_digest(scores) == a["test_scores_sha256"]
    assert a["nodes"]["fusion"] <= S.FUSION_NODES and a["nodes"]["FA"] <= S.BRANCH_NODES
    assert a["nodes"]["TA"] <= S.BRANCH_NODES
    # an accidentally edited model (or code that no longer scores it as it did) and shifted dates are caught;
    # the digest is written by the same process, so this is no guard against deliberate changes
    caught = 0
    for fa in ([["VAR", "fa:roe"]], [["NEG", None], ["VAR", "fa:roe"]]):     # opposite scores: one must differ
        edited = json.loads(json.dumps(a))
        edited["tree"] = {"fusion": [["LEAF", "FA"]], "branches": {"FA": fa, "TA": [["VAR", "ta:size"]]},
                          "fitness": None}
        other = S.ScoreModel.from_record(edited["tree"]).score(
            {n: ctx.inputs[n][test] for n in e10.input_names("D3")}, np.isfinite(ctx.hedged[test]))
        if e10.scores_digest(other) != a["test_scores_sha256"]:
            caught += 1
            with pytest.raises(ValueError, match="digest"):
                e10.check_record(edited, ctx)
    assert caught >= 1
    moved = dict(a, test_dates=a["test_dates"][1:])
    with pytest.raises(ValueError, match="test dates"):
        e10.check_record(moved, ctx)
    with pytest.raises(ValueError, match="training dates"):
        e10.check_record(dict(a, train_dates=a["train_dates"][:-1]), ctx)


def test_a_record_is_checked_against_its_place_and_the_plans_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(e9.small, "SMALL_DIR", tmp_path)
    ctx = long_context()
    monkeypatch.setattr(e10, "BUDGET", TINY)
    d2 = e10.run("small", "D2", 2016, 5, ctx=ctx)
    assert e10.check_record(e10.load_records("small")["D2"][0], ctx).to_record() == d2["tree"]
    # the same record moved into D1's folder (or under another run number) is refused
    for rung, name in (("D1", "run05.json"), ("D2", "run06.json")):
        target = e10.path("small", rung, 2016, int(name[3:5]))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(e10.path("small", "D2", 2016, 5).read_text())
    loaded = e10.load_records("small")
    with pytest.raises(ValueError, match="does not match its place"):
        e10.check_record(loaded["D1"][0], ctx)
    with pytest.raises(ValueError, match="does not match its place"):
        e10.check_record([r for r in loaded["D2"] if r["_where"][3] == 6][0], ctx)
    # relabelled as D1 in place, its IF inputs are not D1's
    relabelled = dict(d2, rung="D1")
    with pytest.raises(ValueError, match="if_inputs"):
        e10.check_record(relabelled, ctx)
    # a record made with another budget, fitness or band is refused
    monkeypatch.setattr(e10, "BUDGET", e9.BUDGET)
    with pytest.raises(ValueError, match="budget"):
        e10.check_record(d2, ctx)
    monkeypatch.setattr(e10, "BUDGET", TINY)
    for key, value in (("fitness_kind", "book"), ("band", {"enter": 0.2, "leave": 0.5}), ("campaign", "dev-e9")):
        with pytest.raises(ValueError, match=key):
            e10.check_record(dict(d2, **{key: value}), ctx)
    with pytest.raises(ValueError, match="not a run of the plan"):
        e10.check_record(dict(d2, run=20), ctx)
    # a D1 record whose model holds IF, or a model over the size limits, is refused
    d1 = e10.run("small", "D1", 2016, 5, write=False, ctx=ctx)
    with_if = json.loads(json.dumps(d1))
    with_if["tree"]["fusion"] = [["IFS", None], ["COND", ["GT", "rg:size", 0.0]], ["LEAF", "FA"], ["LEAF", "TA"]]
    with pytest.raises(ValueError, match="holds IF"):
        e10.check_record(with_if, ctx)
    too_big = json.loads(json.dumps(d1))
    too_big["tree"]["branches"]["FA"] = [["NEG", None]] * 15 + [["VAR", "fa:roe"]]
    with pytest.raises(ValueError, match="size limits"):
        e10.check_record(too_big, ctx)


def test_the_digest_sees_values_and_missing_entries_but_not_nan_bit_patterns():
    x = np.array([[0.5, -1.0, NAN], [1.0, 0.0, -0.5]])
    y = x.copy()
    y[0, 2] = -np.nan
    assert e10.scores_digest(x) == e10.scores_digest(y)
    z = x.copy()
    z[1, 2] = np.nextafter(-0.5, 0)
    assert e10.scores_digest(x) != e10.scores_digest(z)
    w = x.copy()
    w[0, 2] = 0.0
    assert e10.scores_digest(x) != e10.scores_digest(w)


def test_the_seed_is_shared_by_the_rungs_and_differs_from_e9s_and_the_controls(monkeypatch):
    base = load_config().base_seed
    seen = []
    original = S.evolve_score

    def spy(*args, **kwargs):
        seen.append(kwargs["rng"].bit_generator.state)
        return original(*args, **kwargs)

    monkeypatch.setattr(e10.S, "evolve_score", spy)
    ctx = long_context()
    for rung in e10.RUNGS:
        e10.run("small", rung, 2015, 7, write=False, ctx=ctx, budget={"population": 6, "generations": 0})
    e10.run("small", "D1", 2015, 8, write=False, ctx=ctx, budget={"population": 6, "generations": 0})
    e10.run("small", "D1", 2016, 7, write=False, ctx=ctx, budget={"population": 6, "generations": 0})
    assert seen[0] == seen[1] == seen[2]
    assert seen[3] != seen[0] and seen[4] != seen[0]
    assert e10.seed_keys("small", 2015, 7) == ("dev", "dev-e10", "small", 2015, 7)
    for year in e10.TEST_YEARS:
        for k in range(e10.RUNS):
            ours = derive_seed(base, *e10.seed_keys("small", year, k))
            assert ours != derive_seed(base, "dev", e9.CAMPAIGN, "small", year, k)
            for stocks in control.SIZES:
                assert ours != derive_seed(base, "dev", control.CAMPAIGN, "1a-gp", stocks, 57, k)


def capture_final(monkeypatch):
    finals = []
    original = S.evolve_score

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        finals.append(result)
        return result

    monkeypatch.setattr(e10.S, "evolve_score", spy)
    return finals


def conditions(model):
    trees = [model.fusion, *model.branches.values()]
    return [n for t in trees for n in t if n[0] == "COND"], [n for t in trees for n in t if n[0] == "IFS"]


def test_d1_has_no_if_and_d2s_conditions_use_the_two_context_inputs_only(monkeypatch):
    ctx = long_context()
    finals = capture_final(monkeypatch)
    budget = {"population": 40, "generations": 2}
    for rung in ("D1", "D2", "D3"):
        e10.run("small", rung, 2015, 0, write=False, ctx=ctx, budget=budget)
    d1, d2, d3 = finals
    for model in (d1, *d1.final):
        conds, ifs = conditions(model)
        assert not conds and not ifs
    d2_conds = [c for m in (d2, *d2.final) for c in conditions(m)[0]]
    assert d2_conds, "the whole last population should hold some conditions"
    assert {c[1][1] for c in d2_conds} <= set(e9.CONTEXT)
    d3_conds = [c for m in (d3, *d3.final) for c in conditions(m)[0]]
    assert {c[1][1] for c in d3_conds} <= set(e9.CONTEXT + e9.STATE)
    # the branches only ever read the 17 factors
    for model in (d1, d2, d3):
        for source, tree in model.branches.items():
            assert all(n[1].startswith(source.lower() + ":") for n in tree if n[0] == "VAR")


# ------------------------------------------------------------------------------------------ look-ahead
def test_training_lies_before_the_test_year_and_leaves_out_its_last_earlier_date():
    ctx = long_context()
    for year in e10.TEST_YEARS:
        record = e10.run("small", "D1", year, 0, write=False, ctx=ctx, budget={"population": 6, "generations": 0})
        train = pd.DatetimeIndex(record["train_dates"])
        test = pd.DatetimeIndex(record["test_dates"])
        before = ctx.dates[ctx.dates < pd.Timestamp(f"{year}-01-01")]
        assert (train.year < year).all() and (test.year == year).all()
        assert train.equals(before[:-1])                 # every earlier date but the last
        assert len(test) == int((ctx.dates.year == year).sum())


def test_changing_later_data_leaves_earlier_scores_and_book_results_unchanged(monkeypatch):
    ctx = long_context()
    finals = capture_final(monkeypatch)
    e10.run("small", "D3", 2015, 0, write=False, ctx=ctx, budget={"population": 30, "generations": 1})
    model = finals[0]
    names = e10.input_names("D3")
    tradable = np.isfinite(ctx.hedged)

    def compute(idx):
        return pd.DataFrame(model.score({n: ctx.inputs[n][idx] for n in names}, tradable[idx]))

    check_no_lookahead(compute, np.arange(len(ctx.dates)), range(0, len(ctx.dates), 7))

    models = {y: [S.ScoreModel.from_record(model.to_record()), *finals[0].final[:3]] for y in e10.TEST_YEARS}
    rows = e10.test_rows(ctx)
    before = e10.ensemble_book(models, ctx)
    cut = int(rows[30])                                   # a date in 2016: every later row is changed
    rng = np.random.default_rng(5)
    later = np.arange(len(ctx.dates)) > cut
    inputs = {n: np.where(later[:, None], rng.uniform(-1, 1, v.shape), v) for n, v in ctx.inputs.items()}
    hedged = np.where(later[:, None], rng.normal(0, 0.2, ctx.hedged.shape), ctx.hedged)
    cost = np.where(later[:, None], 0.05, ctx.cost)
    changed = e9.Context(ctx.panel, inputs, hedged, cost, ctx.market_return_250)
    after = e10.ensemble_book(models, changed)
    upto = before.index <= ctx.dates[cut]
    pd.testing.assert_frame_equal(before[upto], after[upto], check_exact=True)
    assert not before[~upto].equals(after[~upto])


# ------------------------------------------------------------------------------------------ books
def test_the_ensemble_book_equals_score_market_and_runs_without_a_break_across_years():
    ctx = long_context()
    rng = np.random.default_rng(3)
    space = S._Space(e10.groups(), e9.CONTEXT)
    models = {y: S._ramped(space, 4, 2, rng) for y in e10.TEST_YEARS}
    rows, scores = e10.ensemble_scores(models, ctx)
    assert np.array_equal(rows, e10.test_rows(ctx))
    frame = e10.book(scores, ctx, rows)
    assert frame.equals(e10.ensemble_book(models, ctx))
    market = S.ScoreMarket(ctx.hedged[rows], ctx.cost[rows], e10.ENTER, e10.LEAVE)
    net, _, _ = market.simulate(scores)
    np.testing.assert_allclose(frame["net"].to_numpy(), net, rtol=0, atol=1e-12)
    np.testing.assert_allclose(frame["gross"].to_numpy(), market.gross(scores), rtol=0, atol=1e-12)
    np.testing.assert_allclose(frame["turnover"].to_numpy(), market.turnover(scores), rtol=0, atol=1e-12)
    np.testing.assert_allclose(frame["share"].to_numpy(), market.share(scores), rtol=0, atol=1e-12)
    # each year's scores are that year's ensemble
    fold_map = e9.folds(ctx.dates)
    names = sorted(set(ctx.inputs))
    test = fold_map[2017][1]
    expected = S.ensemble_score(models[2017], {n: ctx.inputs[n][test] for n in names}, np.isfinite(ctx.hedged[test]))
    np.testing.assert_array_equal(scores[np.isin(rows, test)], expected)
    # no break: the first date of 2015 trades from the last 2014 holdings, not from nothing
    first = int(np.flatnonzero(np.isin(rows, fold_map[2015][1]))[0])
    weights = market.weights(scores)
    assert frame["turnover"].iloc[first] == pytest.approx(np.abs(weights[first] - weights[first - 1]).sum(), abs=1e-12)
    alone = e10.book(scores[first:], ctx, rows[first:])
    assert alone["turnover"].iloc[0] == pytest.approx(np.abs(weights[first]).sum() if weights[first].any() else 0.0)
    assert alone["turnover"].iloc[0] != pytest.approx(frame["turnover"].iloc[first])
    assert frame["turnover"].iloc[0] == pytest.approx(1.0)        # only the first 2014 date starts from zero


# ------------------------------------------------------------------------------------------ the marks
def frames(turnover=0.15, d1_net=0.06, ridge_net=0.05, years=(2014, 2015, 2016, 2017, 2018), per=12):
    index = pd.DatetimeIndex([pd.Timestamp(y, 1, 2) + pd.Timedelta(days=14 * i) for y in years for i in range(per)])
    d1 = pd.DataFrame({"gross": d1_net / e10.PER_YEAR + 0.001, "net": d1_net / e10.PER_YEAR, "turnover": turnover,
                       "share": 0.3}, index=index)
    ridge = pd.DataFrame({"gross": ridge_net / e10.PER_YEAR, "net": ridge_net / e10.PER_YEAR, "turnover": 0.11,
                          "share": 0.29}, index=index)
    return d1, ridge


def test_both_marks_met():
    d1, ridge = frames()
    m = e10.marks(d1, ridge, True)
    assert m["verdict"] and m["turnover_met"] and m["net_met"] and m["dates"] == 48
    assert m["difference"] == pytest.approx(0.01)
    lines = "\n".join(e10.mark_lines(m))
    assert lines.count(": met.") == 2


def test_turnover_mark_at_and_just_above_0_17():
    d1, ridge = frames(turnover=0.17)
    assert e10.marks(d1, ridge, True)["turnover_met"] is True
    d1, ridge = frames(turnover=0.1701)
    m = e10.marks(d1, ridge, True)
    assert m["turnover_met"] is False and m["net_met"] is True
    assert "not met" in e10.mark_lines(m)[1] and "slack of 1e-12" in e10.mark_lines(m)[0]
    # only the main years count: a high turnover in 2014 does not
    d1, ridge = frames(turnover=0.16)
    d1.loc[d1.index.year == 2014, "turnover"] = 0.9
    assert e10.marks(d1, ridge, True)["turnover_met"] is True
    # why the slack: over 100 dates the mean of 0.17s is 0.17000000000000004, which is 0.1700 unrounded
    d1, ridge = frames(turnover=0.17, per=25)
    assert d1[d1.index.year >= 2015]["turnover"].mean() > 0.17
    assert e10.marks(d1, ridge, True)["turnover_met"] is True


def test_an_unreproduced_ridge_gives_no_verdict_on_the_net_mark():
    d1, ridge = frames()
    assert e10.ridge_check(ridge, ridge.copy()) is None
    shifted = ridge.copy()
    shifted.iloc[3, 1] += 1e-11
    problem = e10.ridge_check(shifted, ridge)
    assert problem is not None and "differs" in problem
    assert e10.ridge_check(ridge.iloc[1:], ridge) is not None
    holed = ridge.copy()
    holed.iloc[2, 0] = NAN
    assert "missing" in e10.ridge_check(holed, ridge)
    assert e10.ridge_check(None, ridge) is not None
    m = e10.marks(d1, ridge, True, "", problem)
    assert m["verdict"] and m["turnover_met"] is True and m["net_met"] is None
    assert e10.mark_lines(m)[2].startswith("  Net: No verdict: banded ridge as saved is not reproduced")


def test_net_mark_at_and_just_below_minus_one_point():
    d1, ridge = frames(d1_net=0.04263, ridge_net=0.05263)
    m = e10.marks(d1, ridge, True)
    assert m["difference"] == pytest.approx(-0.01) and m["net_met"] is True
    d1, ridge = frames(d1_net=0.04253, ridge_net=0.05263)
    m = e10.marks(d1, ridge, True)
    assert m["difference"] == pytest.approx(-0.0101) and m["net_met"] is False and m["turnover_met"] is True


def test_an_incomplete_set_or_differing_dates_give_no_verdict():
    records = [{"year": y, "run": k} for y in e10.TEST_YEARS for k in range(20)]
    assert e10.completeness(records) == (True, "")
    short = records[:-1]                                  # 99 records
    ok, reason = e10.completeness(short)
    assert not ok and "2018: 19 records" in reason and "missing [19]" in reason
    d1, ridge = frames()
    m = e10.marks(d1, ridge, ok, reason)
    assert not m["verdict"] and m["turnover_met"] is None and m["net_met"] is None
    assert e10.mark_lines(m)[0].startswith("  No verdict")
    ok, reason = e10.completeness(records + [{"year": 2016, "run": 20}])
    assert not ok and "unexpected [20]" in reason
    ok, reason = e10.completeness(records + [{"year": 2016, "run": 3}])
    assert not ok and "unexpected [3]" in reason
    m = e10.marks(d1, ridge.drop(ridge.index[20]), True)  # one 2015 date fewer on one side
    assert not m["verdict"] and "dates" in m["reason"]
    assert e10.marks(d1, ridge.iloc[1:], True)["verdict"]  # a 2014 date does not count
    m = e10.marks(d1.iloc[:-1], ridge, True)
    assert not m["verdict"]
    assert not e10.marks(None, ridge, True)["verdict"]


# ------------------------------------------------------------------------------------------ jobs
def test_job_counts_and_shards(tmp_path, monkeypatch):
    monkeypatch.setattr(e9.small, "SMALL_DIR", tmp_path)
    todo = e10.jobs("small")
    assert len(todo) == 300 and len(set(todo)) == 300
    assert len(e10.jobs("small", ["D1"])) == 100
    assert e10.path("small", "D2", 2016, 3) == tmp_path / "results" / "dev-e10" / "D2" / "2016" / "run03.json"
    for n in (30, 10, 7):
        parts = [[j for j in todo if control.shard_of(j, n) == k] for k in range(1, n + 1)]
        assert sum(len(p) for p in parts) == 300
        assert sorted(j for p in parts for j in p) == sorted(todo)
    target = e10.path("small", "D1", 2015, 4)
    target.parent.mkdir(parents=True)
    target.write_text("{}")
    assert len(e10.jobs("small")) == 299 and ("small", "D1", 2015, 4) not in e10.jobs("small")


def test_the_command_skips_finished_runs_and_takes_a_shard(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(e9.small, "SMALL_DIR", tmp_path)
    for job in e10.jobs("small", ["D1"], [2015], 2):
        target = e10.path(*job)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}")
    caplog.set_level("INFO")
    assert cli.main(["e10", "--universe", "small", "--rungs", "D1", "--years", "2015", "--runs", "2",
                     "--shard", "1/3"]) == 0
    assert "E10: 0 runs to do" in caplog.text


# ------------------------------------------------------------------------------------------ report
def fast_bootstrap(monkeypatch):
    original = e9.bootstrap_mean_p
    monkeypatch.setattr(e9, "bootstrap_mean_p",
                        lambda x, rng, mean_block=3, resamples=10_000: original(x, rng, mean_block, 200))


def test_the_report_on_a_partial_set_gives_no_verdict_and_shows_nothing_of_d1(ctx_in, tmp_path, monkeypatch, capsys):
    e9.save_benchmarks("small")
    fast_bootstrap(monkeypatch)
    monkeypatch.setattr(e10, "BUDGET", TINY)
    for year in e10.TEST_YEARS:
        for k in (0, 1):
            e10.run("small", "D1", year, k, ctx=ctx_in)
        e10.run("small", "D2", year, 0, ctx=ctx_in)
    e10.run("small", "D3", 2015, 0, ctx=ctx_in)       # a rung without every year has no book
    table = e10.report("small")
    out = capsys.readouterr().out
    assert "No verdict" in out and "D3: no records for [2014, 2016, 2017, 2018], so no book" in out
    assert "D1 records (10): 2014: 2, 2015: 2, 2016: 2, 2017: 2, 2018: 2" in out
    assert "D1: not exactly runs 0-19 in each test year" in out
    assert "GP D2 ensemble of 1 runs" in set(table["line"]) and e10.RIDGE in set(table["line"])
    assert not any(line.startswith("GP D1") for line in table["line"])
    for text in ("E9's rule 1 on D1", "E9's rule 2 on D1", "    D1: first dates"):
        assert text not in out, text
    assert "D1 less ridge, banded 20/40: not available" in out and "D2 less D1: not available" in out
    assert "Banded ridge recomputed (e9.benchmarks) against the saved e9_benchmarks.csv: reproduced" in out
    for name in ("e10_report.csv", "e10_own_books.csv", "e10_marks.csv", "e10_books.csv"):
        assert (tmp_path / "results" / name).exists(), name
    own = pd.read_csv(tmp_path / "results" / "e10_own_books.csv")
    assert sorted(zip(own["rung"], own["run"])) == [("D2", 0)]
    assert set(pd.read_csv(tmp_path / "results" / "e10_books.csv")["rung"]) == {"D2"}
    # a record whose model no longer gives its digest stops the report
    file = e10.path("small", "D1", 2016, 1)
    record = json.loads(file.read_text())
    record["test_scores_sha256"] = "0" * 64
    file.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="digest"):
        e10.report("small")


def test_the_report_on_a_complete_set_applies_the_marks(ctx_in, tmp_path, monkeypatch, capsys):
    e9.save_benchmarks("small")
    fast_bootstrap(monkeypatch)
    monkeypatch.setattr(e10, "BUDGET", {"population": 6, "generations": 0})   # the "plan's" budget in this test
    for year in e10.TEST_YEARS:
        for k in range(e10.RUNS):
            e10.run("small", "D1", year, k, ctx=ctx_in)
    table = e10.report("small")
    out = capsys.readouterr().out
    assert "No verdict" not in out and "Turnover: D1's mean turnover over the" in out and "Net: D1" in out
    assert "against the saved e9_benchmarks.csv: reproduced" in out
    assert "GP D1 ensemble of 20 runs" in set(table["line"])
    saved = pd.read_csv(tmp_path / "results" / "e10_marks.csv")
    assert bool(saved["verdict"].iloc[0])
    # the marks are those of the ensemble book of the 20 runs against the saved banded ridge
    books = pd.read_csv(tmp_path / "results" / "e10_books.csv", parse_dates=["date"])
    d1 = books[books["rung"] == "D1"].drop(columns="rung").set_index("date")
    ridge = e9._load_benchmarks("small")[e10.RIDGE]
    m = e10.marks(d1, ridge, True)
    assert saved["turnover"].iloc[0] == pytest.approx(m["turnover"], abs=1e-12)
    assert saved["difference"].iloc[0] == pytest.approx(m["difference"], abs=1e-12)
    main = d1[d1.index.year.isin(e10.MAIN_YEARS)]
    assert m["turnover"] == pytest.approx(main["turnover"].mean()) and m["dates"] == len(main)
    for text in ("E9's rule 1 on D1", "E9's rule 2 on D1", "D1 less ridge, banded 20/40", "first dates",
                 "inputs most often used", "three D1 models"):
        assert text in out, text
    # records made with another budget stop the report
    monkeypatch.setattr(e10, "BUDGET", e9.BUDGET)
    with pytest.raises(ValueError, match="budget"):
        e10.report("small")
    # a saved banded ridge that the code no longer reproduces leaves the net mark without a verdict
    monkeypatch.setattr(e10, "BUDGET", {"population": 6, "generations": 0})
    file = tmp_path / "results" / "e9_benchmarks.csv"
    saved_bench = pd.read_csv(file)
    rows = saved_bench["benchmark"] == e10.RIDGE
    saved_bench.loc[rows, "net"] = saved_bench.loc[rows, "net"] + 1e-6
    saved_bench.to_csv(file, index=False)
    e10.report("small")
    out = capsys.readouterr().out
    assert "NOT reproduced: the recomputed banded ridge differs from the saved one" in out
    assert "Net: No verdict: banded ridge as saved is not reproduced" in out and "Turnover: D1's" in out
    marks_saved = pd.read_csv(tmp_path / "results" / "e10_marks.csv")
    assert not bool(marks_saved["ridge_reproduced"].iloc[0]) and pd.isna(marks_saved["net_met"].iloc[0])


def test_the_report_needs_the_saved_benchmarks(ctx_in):
    with pytest.raises(FileNotFoundError, match="e9_benchmarks.csv"):
        e10.report("small")
