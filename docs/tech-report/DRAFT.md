# Could it have found one? A control protocol for GP trading-rule search, with two worked cases

**DRAFT of 6 December 2026, written by Claude (Fable). No figure here has been checked yet: Opus checks each one against its source tag before this goes to Michael. Title, authors and any posting are Michael's (see the end).**

Source tags are in square brackets: [file, table or row]. The short file names are expanded in the list at the end. A figure tagged "derived" is computed here from the tagged figures and needs recomputing by the checker.

## Summary

A genetic-programming (GP) search for trading rules that finds nothing on market data has told us little until we know whether it could have found an edge of the size we hoped for. We describe six checks to run on synthetic data before real data are read, and report what they showed in two designs of our own.

- **Timing design** (one long-or-short rule per instrument, 6 instruments, 6 years). An edge of Sharpe 0.5 per instrument was found by the planted rule itself, tested alone, in 75% of worlds, by the best rule from a fixed list of 920 in 9%, by ridge in 0% and by the GP in 5% [e5x.md, Verdicts, row 6i6y]. The design was underpowered for any learner. With 15 years the list finds the edge in 50–75% of worlds and the GP in 25–41% [e5x.md, Verdicts, rows 6i15y and 30i15y].
- **Ranking design** (a score that ranks 700 stocks). A single planted factor of information coefficient (IC) 0.05 is used by the GP's rule in 100% of runs [1A, row P1 0.05 700 57]. On that plain factor the GP earns less than the single best input in 15 of 16 cells (derived from [1A, P1 rows, IC above 0]). It is ahead only when the factor reverses between market states, where the best single input and ridge capture about nothing, LightGBM 0.25–0.72 and the GP 0.87–0.91 of the oracle's return [1A, rows P4 0.05 and 0.10, 700 57].
- **The controls themselves needed controlling.** One null check failed by its letter (ridge at 2.55 standard errors from zero over 300 samples [RF-dec, 2026-12-04 check A]) and was resolved by a larger examination whose rule was fixed after that result was seen. We report this, and four other departures, in section 5.

Everything here is synthetic or shuffled data. No claim is made about any market.

## 1. The question and the protocol

A rule search can fail on market data for two reasons: the data hold no edge the search can express, or the search cannot detect an edge of realistic size with the data it has. The two cannot be told apart from the market result. They can be told apart beforehand, on data where the truth is known.

The protocol has six parts. Each answers one question, and each has a number that is printed beside every detection rate.

| # | Part | Question it answers |
| --- | --- | --- |
| 1 | **Null control.** The whole pipeline on data with nothing planted | What training score does the search reach on noise? Do out-of-sample results centre on zero? |
| 2 | **Planted signal.** A known rule or factor at several strengths, around the size hoped for | How strong must an edge be before it is found? |
| 3 | **Oracle.** The planted rule itself, tested alone by the same gate | Is the limit the data, or the learner? No learner can beat it |
| 4 | **Simple references.** A fixed list of one-step rules, ridge, a boosted-tree model, on the same samples | Is the limit search in general, or this GP? |
| 5 | **Chance level.** The share of null-data rules that would count as "found" | How much of a detection rate is luck? |
| 6 | **Power at the real sample size.** Parts 1–5 at the number of instruments and years the real study has, and at larger sizes | Could the real study have shown the edge? What would have to grow? |

Pass marks and the reading rule are fixed before the runs. Where we did not manage that, section 5 says so.

## 2. Worked case 1: the timing design

### 2.1 Set-up

- **Worlds.** Daily returns with Student-t shocks (6 degrees of freedom), correlated 0.5 across instruments through one common factor, GARCH(1,1) volatility, cost 2 basis points [LP-dec, D-101, Noise].
- **Plant.** The return gains a drift in the direction the planted rule chose two bars earlier (the execution lag), scaled to a target Sharpe ratio per instrument before costs [LP-dec, D-101, The planted edge].
- **Planted rules,** written in the GP's own grammar: *trend* (50-day average above the 200-day), about one change of side a year; *revert* (RSI(14) below its 120-bar median), about 37 changes a year; and in the first control *combo*, the AND of the two [LP-dec, D-101, Planted rules].
- **The GP.** A typed technical-analysis GP, one rule applied to all instruments, long or short, sized to a volatility target, fitness the training Sharpe ratio [LP-dec, D-101, Runs]. A run scored between 1,297 and 4,521 distinct rules (median 1,844) [e5x-plan, section 4, "Where the figures come from"].
- **Match.** The correlation between the signs of a rule's positions and the planted rule's on fresh data: 1 for the planted rule, 0 for an unrelated or constant one [LP-dec, D-101, Measure].

### 2.2 First control: the GP alone

6 instruments, 6-year fit, 13 conditions, 8 worlds each, 10 runs a world: 1,040 runs [LP-dec, D-101, Conditions and Runs; e5-coll, Runs]. Pass marks fixed before the runs: median match at least 0.5; a gate (training Sharpe above the expected maximum Sharpe ratio of N skill-free rules, N being the number of distinct rules the run scored; the False Strategy Theorem) that passes at most 5% of null runs [LP-dec, D-101, Pass marks].

**Table 1.** Medians over worlds [e5.md, main table; the row is named in the first two columns].

| Planted rule | Planted Sharpe | Planted rule's own training Sharpe | GP's training Sharpe | Match | Runs through the gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 0 | n/a | 0.75 | n/a | 0% |
| trend | 0.5 | 0.41 | 0.86 | 0.24 | 0% |
| trend | 1 | 0.98 | 1.14 | 0.83 | 12% |
| trend | 2 | 1.91 | 1.92 | 0.94 | 100% |
| revert | 0.5 | 0.38 | 0.86 | 0.33 | 0% |
| revert | 1 | 0.95 | 1.04 | 0.57 | 0% |
| revert | 2 | 1.71 | 1.63 | 0.74 | 95% |
| combo | 1 | 0.75 | 0.87 | 0.26 | 0% |
| combo | 2 | 1.83 | 1.76 | 0.42 | 88% |

What it showed:

- **The noise level is high.** On pure noise the best rule of a run has a training Sharpe of 0.75 [e5.md, row none]. A true edge of 0.5 scores about 0.4 in training [e5.md, rows trend 0.5 and revert 0.5], so in sample it sits below what noise produces.
- **The null control held:** 0 of 80 null runs passed the gate [LP-dec, D-103].
- **Detection was near-certain only at Sharpe 2** (100%, 95% and 88% of runs through the gate [e5.md, rows trend 2, revert 2, combo 2]). By the match mark, trend and revert were "recovered" from Sharpe 1 [e5.md, lines under the table]. But at 1 the gate passed 12%, 0% and 0% of runs for the three rules [e5.md, rows trend 1, revert 1, combo 1]. The two-part rule was not recovered at any strength [e5.md, row combo 2, match 0.42].
- **What it could not say.** It had no oracle and no reference learner, so it could not tell a weak GP from a weak design. Its grid had nothing between 0.5 and 1. Each planted rule's fresh Sharpe came from one sample (0.22 and 0.21 at a nominal 0.5 [e5.md, rows trend 0.5 and revert 0.5, "fresh"]). The report's printed verdict, "the machinery is sound" [e5.md, Verdict], is stronger than these figures.

### 2.3 Extended control: oracle, references, larger samples

- **Design.** 500 worlds (100 null; 40 for each of two rules at Sharpe 0.25, 0.5, 0.75, 1 and 1.5), each generated once with 30 instruments. Four nested sizes: the first 6 instruments or all 30, a 6-year or a 15-year fit. One GP run per world and size [e5x.md, header; e5x-plan, section 2]. 2,320 GP runs, 160 of them rerun after a file-name fault before anything was read [e5x-coll; LP-dec, D-109]; 8,720 of 8,720 evaluation rows [e5x.md, Rows].
- **Learners.** The oracle; the *best single rule* from a fixed list of 460 one-comparison conditions, each long and short (920 rules), which contains both planted rules [e5x-coll, "dry counts"; e5x-plan, Reference 1]; ridge on the 23 terminals [e5x-plan, Reference 2]; the GP.
- **Found, one definition for all.** A learner's rule must score above that learner's own *null bar* in training (the 95th percentile of the same score over the 100 null worlds of that size) and match the planted rule at 0.5 or more on fresh data [e5x.md, header].
- **Controls.** Null worlds split in halves, each judged by the other's bar (at most 13 of 100 may pass); null-world rules on fresh null data before costs; chance level of a match; no learner may beat the oracle by more than 15 points [e5x.md, Controls; e5x-amend, sections 1 and 2]. All held: halves 3 to 12 of 100, no breach of the ceiling [e5x.md, Controls].
- **Reading rule,** fixed before the runs: at 6 instruments, 6 years and Sharpe 0.5 (80 worlds; a rate near 50% has a standard error of 6 points), a table of five verdicts with marks 50%, 20 points and 80% for the oracle [e5x-plan, section 1].

**Table 2.** Share of worlds in which the edge of Sharpe 0.5 was found (two rules pooled, 80 worlds), and in brackets the detection threshold: the lowest planted Sharpe from which the rate is at least 50% at every level upwards [e5x.md, Verdicts; e5x.md, Detection thresholds, column pooled]. Last column: the GP's null bar [e5x.md, Controls, rows gp].

| Size (instruments × years) | Oracle | Best single rule | Ridge | GP | GP's null bar (training Sharpe) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 × 6 | 75% (0.5) | 9% (1) | 0% (1.5) | 5% (1.5) | 1.00 |
| 6 × 15 | 95% (0.25) | 50% (0.5) | 14% (0.75) | 25% (0.75) | 0.61 |
| 30 × 6 | 81% (0.5) | 24% (0.75) | 1% (1) | 5% (1) | 0.72 |
| 30 × 15 | 100% (0.25) | 75% (0.5) | 26% (0.75) | 41% (0.75) | 0.46 |

What it showed:

- **Verdict at the size of the real study (6 × 6): underpowered for any learner** [e5x.md, Verdict]. Even the oracle is below its 80% mark. The GP must exceed a training Sharpe of 1.00 before its result differs from noise [e5x.md, Controls, row gp 6i6y]; the oracle, which tried one rule, needs 0.33 or 0.30 [e5x.md, Controls, rows oracle:trend and oracle:revert, 6i6y].
- **Searching costs more than the data limit.** At 30 × 6 the oracle is at 81% and every learner that searches is at 24% or less [e5x.md, Verdicts, row 30i6y].
- **Years helped more than instruments.** The GP goes from 5% to 25% with 2.5 times the years and stays at 5% with 5 times the instruments [e5x.md, Verdicts, rows 6i6y, 6i15y, 30i6y]. The instruments share half their noise.
- **With 15 years the GP is behind the fixed list** (25% against 50%; 41% against 75%; paired one-sided sign test, p = 0.00002 and p < 0.000001 [e5x.json, verdicts, sign_p_dictionary, 6i15y and 30i15y]). The list holds both planted rules by construction, so this is the price of the GP's larger search space, not a fault in it [LP-dec, D-111]. The GP is ahead of ridge at every size [e5x.md, Verdicts].
- **The shortfall is mostly selection, not search.** A second GP run was given the planted rule in its first population (Table 3). At 6 × 6 it kept it in 5% and 2% of worlds, and dropped it for a rule of higher training fitness in 38 and 39 of 40. No better search would help there: noise beats the true rule in sample. At Sharpe 1 the seeded run kept the rule in 30% and 12% of worlds at 6 × 6 and in 98% and 90% at 30 × 15 [e5x.md, The seeded run, rows at level 1].
- **A gate can be too strict to be useful.** The first control's gate, reported beside, passed 0–2% of GP runs at Sharpe 0.5 at every size, and 2% and 0% at Sharpe 1 with 30 × 6 [e5x.md, Cells, column D-098 gate, gp rows].
- **The plant was weaker than its label.** On 8 fresh samples the rule planted at 0.5 earned 0.43 (trend, standard error 0.050) and 0.39 (revert, 0.041); revert is below its label at every level [e5x.md, The planted rule on fresh data].
- **One chance level is not near zero.** For the best single rule on revert with 6 instruments, 20% of the null-world rules that pass the gate match the planted rule [e5x.md, Controls, rows dictionary 6i6y and 6i15y, chance revert]. That share is 1 of the 5 null rules above the bar at each size, so it is rough; the revert rates of that learner at those two sizes should be read against it.

**Table 3.** The seeded run at planted Sharpe 0.5, 40 worlds a row [e5x.md, The seeded run, rows at level 0.5].

| Size | Rule | Kept the planted rule | Dropped it for a rule of higher training fitness |
| --- | --- | ---: | ---: |
| 6 × 6 | trend | 5% | 38 of 40 |
| 6 × 6 | revert | 2% | 39 of 40 |
| 30 × 15 | trend | 55% | 18 of 40 |
| 30 × 15 | revert | 15% | 34 of 40 |

## 3. Worked case 2: the ranking design

### 3.1 Set-up

- **Base data.** A panel of small-cap stocks at 81 decision dates (July 2012 to November 2018). Each date's market-hedged returns are shuffled across its stocks, which keeps each date's spread of returns and removes any real link with the 17 real factors; these stay among the inputs as decoys [E9-plan, 1A, Base data]. So the data are shuffled real returns, not simulated ones.
- **Plant.** A new slow-moving characteristic per stock, and a return component proportional to it, scaled to a target IC of 0, 0.02, 0.03, 0.05 or 0.10 [E9-plan, 1A]. For scale, the plan put a real composite factor's IC at 0.03 to 0.10 depending on liquidity [E9-plan, 1A, Strengths].
- **Four plants.** P1: returns rise with one characteristic. P2: returns are higher only when two characteristics are both high. P3: returns follow one characteristic in one market state and another in the other state. P4: returns rise with a characteristic in one state and fall with it in the other [E9-plan, 1A, table; E10-plan, "P4, reversal"].
- **Sizes.** 50, 300 or 700 stocks; training on the first 57 dates, test on the last 24 [E9-plan, 1A, Sample sizes]. Long samples resample the 81 dates in blocks to 150 or 315 dates (about 12 and 25 years) [E10-plan, Long samples].
- **Learners.** A GP whose score combines a fundamental and a technical branch through a fusion tree, with if-then conditions on state inputs (in the control, the planted market state and each stock's size and trading value); the best single input by training IC; ridge; LightGBM. Every learner's book is the top fifth of the tradable stocks by its score [E9-plan, 1A, Learners; exam-plan, Cells and books]. The oracle is the book that knows the plant [E9-plan, 1A, Measures].
- **Fitness.** The one-sided lower 95% bound of a Sharpe-type ratio of the per-date rank correlation between score and next return [E10-plan, Fitness]. It was chosen over a fitness on the traded book by a rule fixed in advance: mean detection over the eight P1 cells at IC 0.02 and 0.03, 83.1% against 72.5% [RF-dec, 2026-12-04 S1 control].
- **Measures.** *Detection*: the final rule uses what the plant needs (P1 the characteristic; P2 both; P3 both and the state; P4 the characteristic and the state) [E9-plan, 1A, Measures; checks-plan, Check B, Pass mark]. *Captured*: the test return of the learner's book as a share of the oracle's, before costs [1A, header].

### 3.2 Nothing planted

Three rounds were needed (Table 4).

**Table 4.** Mean test result in % per date with nothing planted. Rounds 1 and 2: mean and, in brackets, two standard errors [1A, condition (1)] [A, lines 3–6]. Round 3: the largest |mean / standard error| over the three cells, 2,000 samples a cell [X, the twelve lines].

| Learner | Round 1: 80 runs | Round 2: 300 fresh samples | Round 3: 6,000 samples, no GP |
| --- | ---: | ---: | ---: |
| GP | +0.007 (0.075) | −0.021 (0.049) | not run |
| Best single input | **−0.090 (0.086)** | +0.012 (0.051) | 1.18 |
| Ridge | −0.047 (0.072) | **−0.071 (0.055)** | 1.51 |
| LightGBM | −0.026 (0.075) | −0.044 (0.051) | 1.38 |
| Book on a random characteristic | n/a | n/a | 1.22 |

- **Round 1** (the control's own null cells). The rule was "every learner within two standard errors of zero". The best single input missed, narrowly [1A, condition (1): "does not hold"]. The GP was centred. The check was weak as coded: two of its four cells shared their samples, and four learners were each tested at two standard errors [RF-dec, 2026-12-04 S1 control].
- **Round 2** (300 fresh samples, rule fixed before: each learner within two standard errors). The best single input was now inside, and ridge was outside, at 2.55 standard errors [A, Verdict; RF-dec, 2026-12-04 check A]. By the rule the check was **not met**. Against reading it as chance: ridge was also below zero in round 1 (−0.068% over all 360 samples of the three cells, 2.8 standard errors), and at 700 stocks ridge and LightGBM were both outside their cell's band [RF-dec, 2026-12-04 check A; A, per-cell table, row 700]. For chance: zero is the exact expectation by construction, no fault was found in the code, and a miss this large by at least one of four learners is expected in about 4% of sound harnesses, if the four are taken as independent [RF-dec, 2026-12-04 check A].
- **Round 3** (references only, 2,000 further samples in each of three cells; rule fixed before it ran, but after round 2 was seen: all 12 comparisons within three standard errors). All 12 were inside; the largest was ridge at 300 stocks, 1.51 [X, Verdict and line "300 stocks, ridge"]. A real shift of the size round 2 showed would have been 9 to 12 standard errors out [exam-plan, "To know in advance"]. Ridge's miss is read as chance. Round 2 stays recorded as not met.
- **Noise level and chance level.** With nothing planted the GP's mean training fitness was 0.54–0.57 [A, per-cell table, fitness_mean], and its rules used a planted input in 74–86% of runs [A, per-cell table, uses_planted]. The share that would count as detected by chance was 32% for P1, 15% for P2, 7% for P3 and 13% for P4 [A, Chance levels]. A detection rate for P1 means little below about a third.

### 3.3 Planted factors

1,720 runs: 1,600 in 80 cells of 20 (the IC 0 cells are one set of 80 samples scored against each plant), plus 120 long-sample runs, 10 a cell [s1-coll, Runs; 1A, header]. A rate from a cell of 20 has a standard error of up to 11 points (derived: √(0.25/20)).

**Table 5.** 700 stocks, 57 training dates, 20 runs a row [1A, main table, the rows named in the first two columns with stocks 700 and train 57]. Chance is the share of rules that would count as detected for that plant with nothing planted, over the 100 runs of the 300-sample null check that have 700 stocks and 57 training dates [`reports/tech-report/check_a_chance.txt`, row 700]. The control's own IC 0 cells, 20 runs each, give 35%, 5%, 5% and 25% [1A, rows IC 0.00, 700 57].

| Plant | IC | GP detection | Chance | Captured: GP | Best single input | Ridge | LightGBM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 one factor | 0.02 | 100% | 38% | 0.27 | 1.00 | 0.34 | 0.08 |
| P1 one factor | 0.05 | 100% | 38% | 0.75 | 1.00 | 0.84 | 0.68 |
| P2 both high | 0.05 | 90% | 14% | 0.45 | 0.25 | 0.46 | 0.52 |
| P3 switch | 0.05 | 95% | 8% | 0.83 | 0.60 | 0.63 | 0.38 |
| P4 reversal | 0.05 | 95% | 17% | 0.87 | −0.16 | 0.01 | 0.25 |
| P4 reversal | 0.10 | 95% | 17% | 0.91 | 0.02 | 0.07 | 0.72 |

- **The pass marks.** P1 at IC 0.05 with 700 stocks was detected in 100% of runs (80% needed), and in no P1 cell was the GP more than 20 points below the best reference (16 of 16 cells) [1A, conditions (2) and (3)].
- **Detecting is not earning.** On the plain factor the GP uses the right input in every run and still captures 0.27 of the oracle's return at IC 0.02 and 0.75 at IC 0.05, where the best single input captures 1.00 [Table 5]. Over the 16 P1 cells the best single input's median captured share is above the GP's in 15; the exception is 50 stocks at IC 0.03, 0.28 against 0.18 (derived from [1A, P1 rows]).
- **Where the GP is ahead.** On the reversal plant the best single input and ridge capture about nothing, as they must, and LightGBM 0.25 to 0.72; the GP captures 0.87 to 0.91 [Table 5]. On P2 it is level with ridge and LightGBM.
- **So the case for this GP rests on state-dependent effects existing in real returns.** These controls cannot show that they do.

### 3.4 Power when the state is rare

The first long samples used a balanced state that changes about every ten dates. Both state plants were detected in 60 of 60 runs at 315 dates [1A, Long samples, rows 315; RF-dec, 2026-12-04 S1 control]. That was 10 runs a cell with no pass mark fixed, and bear markets are not balanced. So a second check used a state that is on for 20% of dates in spells of about 16 dates, four spells in 315 dates on average [checks-plan, Check B, The state]. 700 stocks, 220 training and 95 test dates; pass mark fixed before: detected in at least 80 of 100 runs at IC 0.05, each plant separately [checks-plan, Check B].

**Table 6.** Rare state [B, "Per plant and strength"].

| Plant | IC | Runs | Detected | Chance | Captured: GP | Best single input | Ridge | LightGBM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P3 | 0 | 100 | 6% | 6% | n/a | n/a | n/a | n/a |
| P3 | 0.03 | 40 | 82.5% | 6% | 0.95 | 0.84 | 0.73 | 0.63 |
| P3 | 0.05 | 100 | 91% | 6% | 0.99 | 0.82 | 0.78 | 0.82 |
| P3 | 0.10 | 40 | 97.5% | 6% | 1.00 | 0.84 | 0.84 | 0.94 |
| P4 | 0.03 | 40 | 97.5% | 14% | 0.99 | 0.58 | 0.51 | 0.60 |
| P4 | 0.05 | 100 | 98% | 14% | 0.94 | 0.62 | 0.57 | 0.77 |
| P4 | 0.10 | 40 | 100% | 14% | 0.98 | 0.71 | 0.67 | 0.95 |

- **Met for both plants:** 91 of 100 and 98 of 100, against chance levels of 6% and 14% [B, lines 2–4].
- **The GP's lead shrinks when the state is rare.** A learner that ignores the state is right 80% of the time, so on the reversal plant the best single input now captures 0.62 where it captured about nothing with a balanced state [Table 6, row P4 0.05; Table 5, row P4 0.05].
- **With no on-spell in training, detection is chance.** In the 3 of 100 samples with none, P3 was detected in 0 of 3 and P4 in 1 of 3 [B, spells table, rows IC 0.05, 0 spells].
- **Limits.** The planted state is given to the learners without error; a real market state must be estimated. Detection counts the inputs a rule uses, not whether it uses them well [RF-dec, 2026-12-04 check B].

## 4. What the protocol showed

1. **Report the training score reached on noise.** It was a Sharpe of 0.75 in the first timing control and a bar of 1.00 in the extended one, at the size of the real study [e5.md, row none; e5x.md, Controls, row gp 6i6y]. A training result below that level is not evidence.
2. **An oracle separates the data from the learner.** Without it, the first timing control was read as "the GP's threshold is Sharpe 1". With it: the design could not show Sharpe 0.5 to anyone, the planted rule included.
3. **Simple references change the reading in both directions.** In the timing design a fixed list of 920 rules found the edge about twice as often as the GP. In the ranking design one input beat the GP on a plain factor, and nothing simple matched it on a reversal.
4. **Detection needs a chance level, and is not the same as earning.** Chance was 32% for the simplest plant [A, Chance levels]. A rule that used the right input captured as little as 0.27 of the available return [Table 5].
5. **A seeded run separates search from selection.** Here the loss was mainly selection: in-sample noise outscores the true rule, which more search would make worse, not better.
6. **Power depends on which dimension grows.** In the timing design, years helped and correlated instruments did not. In the ranking design, the number of spells of the state in training mattered, not the number of dates as such.
7. **Null controls need power and a false-alarm rate of their own.** Two of ours failed by their letter and were then judged to be chance. A null check with four learners at two standard errors each misses in up to about 17% of sound harnesses [checks-plan, Check A, "To know in advance"]. The out-of-sample null control of the extended timing study, as first written (after costs), would have failed with certainty, since any rule that trades loses its costs on null data; it was rewritten before any run [e5x-amend, section 1].

## 5. Departures from the plan, and limits

Departures, each made after a result was seen unless stated:

1. **The ranking null condition was not met by its letter in round 1** (best single input −0.090% against 0.086%), on the same samples as an earlier run of 11 November; it was read as a check of the harness and the stop rule was not applied [RF-dec, 2026-12-04 S1 control; RF-dec, 2026-11-11 control accepted].
2. **Round 2 was not met by its letter; round 3 and its rule were added after that result,** and the gate that followed was taken as satisfied by round 3 [RF-dec, 2026-12-04 check A; RF-dec, 2026-12-04 check B].
3. **The rank fitness replaced the fitness first approved** after an earlier control failed in November. The repair was chosen on control data only, but after its results [RF-dec, 2026-11-11, three rows].
4. **The first long samples** had 10 runs a cell, left out the planned 630 dates, had no pass mark, and the recorded prediction (under half at IC 0.05 with 150 dates) was wrong [RF-dec, 2026-12-04 S1 control].
5. **The first timing control's verdict was too strong** (section 2.2). The extended control replaced its gate with each learner's own null bar, and two of its null controls were amended, both before any result [LP-dec, D-106, D-107].

Predictions written before the extended timing control: the verdict at 6 × 6 was predicted correctly ("underpowered for any learner", given 7 chances in 10); the oracle's rate was not (near 50% predicted, 75% found) [e5x-plan, section 6; e5x.md, Verdicts].

Limits:

- **One noise model and stationary plants** in the timing worlds; shuffled returns from one seven-year panel in the ranking design, where samples are independent only given that panel [LP-dec, D-101, Limits; checks-plan, Check A, "Fresh and independent"]. Real edges drift and real noise has more structure, so every rate here is an upper bound on detection in markets.
- **Three definitions of "found"** across the studies: match of 0.5 (first timing control); null bar and match (extended); inputs used (ranking). They are not comparable across the two designs.
- **Small cells** in the ranking control: 20 runs, or 10 in the long samples.
- **Planted rules were expressible** in the GP's grammar and, in the timing design, present in the reference list. An edge outside the grammar is a different question.
- **The ranking panel cannot be redistributed,** so that half can be reproduced only from code and build scripts. The timing worlds are generated from seeds.
- **Costs** enter the timing results (2 basis points) and not the ranking results, which are before costs.

## 6. Conclusion

At the size of our own timing study, 6 instruments and 6 years, an edge of Sharpe 0.5 could not have been shown by any learner, and the earlier null results from that design say nothing about edges of that size. With 15 years a short fixed list of rules finds it and the GP finds it about half as often. In the ranking design the GP detects realistic factors, earns less than one input on a plain factor, and is ahead only on effects that reverse with a market state. We would not read a GP finance result, ours or another's, without the six numbers of section 1 beside it.

---

## A. Every figure and its source

Short names. LP = `~/code/llm-primitives-stgp`, RF = `~/code/regime-fusion-gp`.

| Tag | File |
| --- | --- |
| e5.md | LP `reports/gpdev/e5.md` |
| e5-coll | LP `reports/gpdev/e5_collection.md` |
| e5x.md | LP `reports/gpdev-e5x/e5x.md` (code version ce83eed) |
| e5x.json | LP `reports/gpdev-e5x/e5x.json` |
| e5x-coll | LP `reports/gpdev-e5x/collection.md` |
| e5x-plan | LP `docs/e5_extension_plan.md` |
| e5x-amend | LP `docs/e5_extension_plan_amendment.md` |
| LP-dec | LP `docs/decisions.md` (D-101, D-103, D-106, D-107, D-109, D-111) |
| 1A | RF `reports/e10-s1-control/control_report_score-rank.txt` (table in `control_1a_score_rank.csv`) |
| s1-coll | RF `reports/e10-s1-control/collection.md` |
| A | RF `reports/e10-s1-checks/control_report_score-rank-null.txt` (table in `control_1a_score_rank_null.csv`) |
| X | RF `reports/e10-s1-checks/control_report_score-rank-nullref.txt` (table in `control_1a_score_rank_nullref.csv`) |
| B | RF `reports/e10-s1-checks/control_report_score-rank-rare.txt` (tables in `control_1a_score_rank_rare.csv`, `..._rare_spells.csv`) |
| RF-dec | RF `docs/DECISIONS.md`, row by date and subject |
| E9-plan, E10-plan, checks-plan, exam-plan | RF `docs/E9_PLAN.md`, `E10_PLAN.md`, `E10_S1_CHECKS_PLAN.md`, `E10_S1_EXAMINATION_PLAN.md` |

Figures, in the order of the text. "Sec." is the section of this draft.

| # | Sec. | Figure | Source |
| ---: | --- | --- | --- |
| 1 | Summary, 2.3, T2 | Sharpe 0.5 at 6 × 6: oracle 75%, best single rule 9%, ridge 0%, GP 5% | e5x.md, Verdicts, row 6i6y (unrounded in e5x.json, verdicts: 0.75, 0.0875, 0.0, 0.05) |
| 2 | Summary, T2 | 6 × 15: 95%, 50%, 14%, 25%. 30 × 6: 81%, 24%, 1%, 5%. 30 × 15: 100%, 75%, 26%, 41% | e5x.md, Verdicts, rows 6i15y, 30i6y, 30i15y |
| 3 | Summary, 2.3 | 920 rules; 460 conditions | e5x-coll, "dry counts" line |
| 4 | Summary, 3.3 | P1, IC 0.05, 700 stocks, 57 dates: detection 100% | 1A, row P1 0.05 700 57; 1A, condition (2) |
| 5 | Summary, 3.3 | Best single input above the GP in 15 of 16 P1 cells; exception 50 stocks, IC 0.03: 0.28 against 0.18 | **Derived** from 1A, the 16 rows P1 with IC above 0, columns gp_captured_median and best_single_captured_median (0.281, 0.182) |
| 6 | Summary, T5 | P4, 700 57: GP captured 0.87 (IC 0.05) and 0.91 (IC 0.10) | 1A, rows P4 0.05 700 57 (0.872) and P4 0.10 700 57 (0.905) |
| 7 | Summary, 3.2 | Ridge at 2.55 standard errors over 300 samples | RF-dec, 2026-12-04 check A (not printed in A); recomputed from the 300 records by the figure checker: mean −0.07054%, SE 0.02769%, ratio 2.547 |
| 8 | 2.1 | Student-t 6 d.f.; correlation 0.5; GARCH(1,1); cost 2 bps; lag two bars | LP-dec, D-101, Noise and The planted edge |
| 9 | 2.1 | Trend about one change of side a year; revert about 37; RSI(14), 120-bar median; 50- and 200-day averages | LP-dec, D-101, Planted rules |
| 10 | 2.1 | 1,297 to 4,521 distinct rules a run, median 1,844 | e5x-plan, section 4, "Where the figures come from" (from the first control's 1,040 records) |
| 11 | 2.2 | 6 instruments, 6-year fit, 13 conditions, 8 worlds, 10 runs, 1,040 runs | LP-dec, D-101, Conditions and Runs; e5-coll, Runs; e5.md, header |
| 12 | 2.2 | Pass marks: match 0.5; gate at most 5% of null runs | LP-dec, D-101, Pass marks; e5.md, header |
| 13 | T1 | Row none: GP training 0.75, gate 0% | e5.md, row "none (null)" |
| 14 | T1 | Trend 0.5: 0.41, 0.86, 0.24, 0%. Trend 1: 0.98, 1.14, 0.83, 12%. Trend 2: 1.91, 1.92, 0.94, 100% | e5.md, rows trend 0.5, 1, 2 (columns "planted rule: fit", "GP: fit", match, runs through the gate) |
| 15 | T1 | Revert 0.5: 0.38, 0.86, 0.33, 0%. Revert 1: 0.95, 1.04, 0.57, 0%. Revert 2: 1.71, 1.63, 0.74, 95% | e5.md, rows revert 0.5, 1, 2 |
| 16 | T1 | Combo 1: 0.75, 0.87, 0.26, 0%. Combo 2: 1.83, 1.76, 0.42, 88% | e5.md, rows combo 1, 2 |
| 17 | 2.2 | "About 0.4 in training" for a true edge of 0.5 | e5.md, rows trend 0.5 (0.41) and revert 0.5 (0.38) |
| 18 | 2.2 | 0 of 80 null runs through the gate | LP-dec, D-103; e5.md, row none (0%); e5-coll (null 80) |
| 19 | 2.2 | Fresh Sharpe of the rule planted at 0.5, one sample: 0.22 (trend), 0.21 (revert) | e5.md, rows trend 0.5 and revert 0.5, third figure of "planted rule: fit / val / fresh" |
| 20 | 2.3 | 500 worlds: 100 null, 40 per rule and level; levels 0.25, 0.5, 0.75, 1, 1.5; 30 instruments; sizes 6 or 30, 6 or 15 years | e5x.md, header; e5x-plan, section 2 |
| 21 | 2.3 | 2,320 GP runs; 160 rerun; 8,720 of 8,720 rows | e5x-coll (plan job; rerun section; last paragraph); LP-dec, D-109; e5x.md, Rows |
| 22 | 2.3 | Ridge on 23 terminals | e5x-plan, section 2, Reference 2 |
| 23 | 2.3 | Null bar = 95th percentile over 100 null worlds; match 0.5; 8 fresh samples | e5x.md, header |
| 24 | 2.3 | Halves gate at most 13 of 100; ceiling 15 points; halves passed 3 to 12 of 100; all controls hold; no breach | e5x.md, Controls (column "halves pass": lowest 3/100 ridge 6i15y, highest 12/100 oracle:trend 30i15y) and "Oracle's ceiling" line; e5x-amend, section 2 |
| 25 | 2.3 | 80 worlds; standard error 6 points near 50%; marks 50%, 20 points, 80% | e5x-plan, section 1 |
| 26 | T2 | Thresholds, pooled. Oracle 0.5, 0.25, 0.5, 0.25. Best single rule 1, 0.5, 0.75, 0.5. Ridge 1.5, 0.75, 1, 0.75. GP 1.5, 0.75, 1, 0.75 (sizes in the order 6i6y, 6i15y, 30i6y, 30i15y) | e5x.md, Detection thresholds, column pooled |
| 27 | T2, 2.3, 4 | GP null bar 1.00, 0.61, 0.72, 0.46 | e5x.md, Controls, rows gp, column null bar |
| 28 | 2.3 | Oracle's null bars at 6 × 6: 0.33 (trend), 0.30 (revert) | e5x.md, Controls, rows oracle:trend 6i6y, oracle:revert 6i6y |
| 29 | 2.3 | Sign test, best single rule against GP: p = 0.00002 (6 × 15), p < 0.000001 (30 × 15) | e5x.json, verdicts, sign_p_dictionary: 1.79e-05 and 5.59e-08 (one-sided, over the discordant worlds) |
| 30 | 2.3, T3 | Seeded, Sharpe 0.5: kept 5%, 2% (6 × 6), 55%, 15% (30 × 15); dropped for higher fitness 38, 39, 18, 34 of 40 | e5x.md, The seeded run, rows level 0.5, columns kept and "dropped for higher fitness" |
| 31 | 2.3 | Seeded, Sharpe 1: kept 30%, 12% (6 × 6), 98%, 90% (30 × 15) | e5x.md, The seeded run, rows level 1 |
| 32 | 2.3 | D-098 gate for the GP at Sharpe 0.5: 0–2% at every size; at Sharpe 1 with 30 × 6: 2% (trend), 0% (revert) | e5x.md, Cells, gp rows at level 0.5 (0, 2, 0, 0; 0, 0, 0, 0) and 30i6y level 1 |
| 33 | 2.3 | Planted at 0.5, fresh: 0.43 (SE 0.050) trend; 0.39 (SE 0.041) revert; revert below its label at every level (0.14, 0.39, 0.59, 0.90, 1.37) | e5x.md, The planted rule on fresh data |
| 34 | 2.3 | Chance 20% for the best single rule on revert at 6 × 6 and 6 × 15 | e5x.md, Controls, rows dictionary 6i6y and 6i15y, "chance revert (all / gate)": 10% / 20%, 12% / 20% |
| 35 | 2.3 | 5 times the instruments, 2.5 times the years | **Derived**: 30 / 6 and 15 / 6 |
| 36 | 3.1 | 81 dates, July 2012 to November 2018; 17 real factors; IC 0, 0.02, 0.03, 0.05, 0.10; real composite IC 0.03 to 0.10; 50, 300, 700 stocks; 57 training and 24 test dates | E9-plan, section 1A |
| 37 | 3.1 | Long samples 150 and 315 dates, about 12 and 25 years | E10-plan, "Long samples" |
| 38 | 3.1 | Top fifth of tradable stocks | exam-plan, "Cells and books" |
| 39 | 3.1 | Fitness chosen: 83.1% against 72.5% over eight P1 cells at IC 0.02 and 0.03 | RF-dec, 2026-12-04 S1 control |
| 40 | T4 | Round 1 (80 runs): GP +0.007 (0.075); best single −0.090 (0.086); ridge −0.047 (0.072); LightGBM −0.026 (0.075) | 1A, "The plan's conditions", (1) |
| 41 | T4 | Round 2 (300): GP −0.021 (0.049); best single +0.012 (0.051); ridge −0.071 (0.055); LightGBM −0.044 (0.051) | A, lines 3–6 |
| 42 | T4 | Round 3: largest abs(mean/SE) per book: best single 1.18 (50 stocks); ridge 1.51 (300); LightGBM 1.38 (700); random 1.22 (300) | X, the twelve lines, column mean/SE |
| 43 | 3.2 | Round 1 weak: two of four cells share samples | RF-dec, 2026-12-04 S1 control |
| 44 | 3.2 | Ridge −0.068% over 360 samples, 2.8 SE; "about 4% of sound harnesses" | RF-dec, 2026-12-04 check A; recomputed from records by the figure checker: 360 runs (60 round-1 runs of the three 57-date cells and 300 of round 2), mean −0.06752%, SE 0.02428%, 2.78 SE; 4.2% = 1 − (1 − 2(1 − Φ(2.55)))^4, taking the four learners as independent |
| 45 | 3.2 | At 700 stocks, ridge and LightGBM both outside their cell's band (−0.048 against 0.035; −0.049 against 0.040) | A, per-cell table, row 700 |
| 46 | 3.2 | Round 3: 2,000 samples a cell, 6,000 in all; 12 comparisons; three standard errors; all inside | X, lines 1–2 and Verdict |
| 47 | 3.2 | A real shift would be 9 to 12 standard errors out | exam-plan, "To know in advance" |
| 48 | 3.2 | Null training fitness 0.54–0.57; uses a planted input 74–86% | A, per-cell table: fitness_mean 0.542, 0.570, 0.557; uses_planted 74, 75, 86 |
| 49 | 3.2, 4 | Chance levels P1 32%, P2 15%, P3 7%, P4 13% | A, "Chance levels" line |
| 50 | 3.3 | 1,720 runs: 1,600 short-sample runs in 80 cells of 20, the IC 0 cells being one set of 80 samples scored against each plant; 120 long-sample runs, 10 a cell; SE up to 11 points | s1-coll, Runs (table row score-rank and the sentence under it); 1A, header and runs column; `dev/control.py` (at IC 0 the plants give the same data and the same GP run); **derived** √(0.25/20) = 0.112 |
| 51 | T5 | P1 0.02: 100%, 0.27, 1.00, 0.34, 0.08 | 1A, row P1 0.02 700 57 (0.273, 1.000, 0.339, 0.079) |
| 52 | T5 | P1 0.05: 100%, 0.75, 1.00, 0.84, 0.68 | 1A, row P1 0.05 700 57 (0.750, 1.000, 0.841, 0.683) |
| 53 | T5 | P2 0.05: 90%, 0.45, 0.25, 0.46, 0.52 | 1A, row P2 0.05 700 57 (0.452, 0.254, 0.460, 0.524) |
| 54 | T5 | P3 0.05: 95%, 0.83, 0.60, 0.63, 0.38 | 1A, row P3 0.05 700 57 (0.830, 0.598, 0.626, 0.383) |
| 55 | T5 | P4 0.05: 95%, 0.87, −0.16, 0.01, 0.25 | 1A, row P4 0.05 700 57 (0.872, −0.157, 0.005, 0.253) |
| 56 | T5 | P4 0.10: 95%, 0.91, 0.02, 0.07, 0.72 | 1A, row P4 0.10 700 57 (0.905, 0.024, 0.070, 0.717) |
| 57 | T5 | Chance at 700 stocks, 57 dates, 100 runs: P1 38%, P2 14%, P3 8%, P4 17%. In the caption, the control's own 20-run cells: 35%, 5%, 5%, 25% | First set: `reports/tech-report/check_a_chance.txt` (from `check_a_chance.py` over the 300 check A records), row 700. Second set: 1A, rows IC 0.00 700 57 of each plant, gp_detection |
| 58 | 3.3 | 80% needed; 20 points; 16 of 16 cells | 1A, conditions (2) and (3) |
| 59 | 3.4 | Balanced state: 60 of 60 at 315 dates; 10 runs a cell; state changes about every ten dates | 1A, Long samples, rows 315 (6 cells × 10 runs, all 100%); RF-dec, 2026-12-04 S1 control |
| 60 | 3.4 | Rare state: on 20% of dates, spells about 16 dates (15.75), four spells in 315; 700 stocks, 220 and 95 dates; 80 of 100 | checks-plan, Check B |
| 61 | T6 | P3: 6% at IC 0 (100 runs); 82.5%, 91%, 97.5% at 0.03, 0.05, 0.10 (40, 100, 40 runs); captured GP 0.95, 0.99, 1.00; best single 0.84, 0.82, 0.84; ridge 0.73, 0.78, 0.84; LightGBM 0.63, 0.82, 0.94 | B, "Per plant and strength", rows P3 |
| 62 | T6 | P4: 97.5%, 98%, 100%; chance 14%; captured GP 0.99, 0.94, 0.98; best single 0.58, 0.62, 0.71; ridge 0.51, 0.57, 0.67; LightGBM 0.60, 0.77, 0.95 | B, "Per plant and strength", rows P4 |
| 63 | 3.4 | 91 of 100 and 98 of 100; chance 6% and 14% | B, lines 2–4 (chance levels on line 2, verdicts on lines 3–4) |
| 64 | 3.4 | No on-spell in training in 3 of 100 samples: P3 0 of 3, P4 1 of 3 | B, spells table, rows P3 0.05 0 (3 runs, 0%) and P4 0.05 0 (3 runs, 33.3%) |
| 65 | 3.4 | "Right 80% of the time" | **Derived** from the state being off 80% of dates (checks-plan) |
| 66 | 4 | "About twice as often as the GP" (fixed list against GP, 15 years) | **Derived** from figure 2: 50 / 25 and 75 / 41 |
| 67 | 4 | Up to about 17% for at least one of four learners | checks-plan, Check A, "To know in advance" |
| 68 | 4 | First out-of-sample control would fail with certainty | e5x-amend, section 1; LP-dec, D-107 |
| 69 | 5 | −0.090% against 0.086%, the same figure as on 11 November | RF-dec, 2026-12-04 S1 control; RF-dec, 2026-11-11 |
| 70 | 5 | Long samples: 630 dates not run; prediction "under half at IC 0.05 with 150 dates" wrong | RF-dec, 2026-12-04 S1 control |
| 71 | 5 | Prediction: "about 7 chances in 10"; oracle "near 50%" | e5x-plan, section 6 |
| 72 | 6 | "About half as often" (GP against the fixed list at 15 years) | **Derived** from figure 2 |

## B. Open checks

For Opus (figures):

1. Every row of list A against its source, including the rounding of Tables 5 and 6 from the CSV values. Checked by the figure checker on 6 December 2026: 70 of 72 OK, figure 50 corrected; all rounding of Tables 1–6 OK.
2. The six derived figures (5, 35, 50, 65, 66, 72), recomputed. Figure 5 is a count over 16 rows and the easiest to get wrong. Checked by the figure checker on 6 December 2026: all six OK (figure 5 recounted over the 16 P1 rows: 15 of 16, the exception P1 0.03 at 50 stocks, GP 0.281 against 0.182).
3. Figure 7: settled. The checker recomputed 2.547 standard errors from the 300 records, so 2.55 stands.
4. Figure 44: settled. Recomputed from the records by the checker (2.78 standard errors over 360 runs; 4.2% under independence of the four learners).
5. Figure 10: settled. Recomputed by the checker from the 1,040 records; the median is 1,843.5, printed as 1,844.
6. Figure 24: settled. The checker found the lowest and highest "halves pass" counts over all 20 rows are 3/100 (ridge 6i15y) and 12/100 (oracle:trend 30i15y).
7. Figure 34: settled. The 20% is 1 of the 5 null rules above the bar at each of the two sizes (checker); the text now says so.
8. Figure 57: settled. Table 5's chance column uses the 700-stock cell of the 300-sample null check (100 runs: 38%, 14%, 8%, 17%), decided by Fable in place of the 20-run IC 0 cells, whose standard error is about 11 points. Committed in `reports/tech-report/check_a_chance.py` and `.txt` (Opus re-ran it: row 700 gives 0.38, 0.14, 0.08, 0.17).
9. Section 2.2's description of the first gate: settled, reworded as the checker suggested after reading D-098. The False Strategy Theorem needs its citation when related work is added (item 14).
10. Section 3.1's description of the GP and the fitness: settled, reworded from the checker's reading of the code.

For Fable or Michael (content):

11. **Scale figures from real data.** Section 3.1 quotes a real composite's IC (0.03 to 0.10) to show that IC 0.05 is realistic. It is the only figure here that comes from market data. Keep it, or replace it with a citation from the literature.
12. **The timing control on one stock (control 1B)** is left out. Its 499 runs are older, its records are not committed under `reports/`, and it uses real prices. Say if it should come in.
13. **The book-fitness version** of the ranking control (1,720 further runs, `control_report_score-book.txt`) is used only for the choice of fitness. Not reported further.
14. **No related work yet.** The list in `docs/methods-paper/OUTLINE.md` (Chen and Navet 2007 first) is from memory and unverified. A report that proposes a protocol needs at least that paragraph before it is posted, and none of it may be written from memory.
15. **Names.** Internal labels (E5, E5x, check A, check B) appear only in source tags. The two repositories are not named in the text. Say if a code and data statement should name them.
16. **"Realistic"** is used for Sharpe 0.5 per instrument and IC 0.05. The first rests on the size the real study was looking for [e5x-plan, section 1], the second on point 11. A referee will ask for outside support.
17. **Length.** About 5,000 words before the appendices, counting the cells of the six tables (`wc -w`). That is at the upper end of the 6–10 page target; not measured in a typeset form. First candidates to cut: Table 3 (its figures are in the text) and section 4, which repeats sections 2 and 3.

## C. Title and authorship: left for Michael

- **Suggested title:** *Could it have found one? A control protocol for genetic-programming trading-rule search, with two worked cases.* Plainer alternative: *Null control, planted signal, oracle: measuring what a GP trading-rule search can detect before reading market data.*
- **Authors and order:** Michael's decision. This draft was written by Claude (Fable) from the two repositories' committed reports and decision logs; the experiments were planned, built and run with Claude models under Michael's approval, as the decision logs record. A statement on the use of AI tools will be needed and should be Michael's wording.
- **Scope kept as decided on 5 December:** synthetic and shuffled-data controls only; no earlier published system is named; none of `theory.tex` is used; separate from the layered-modular-gp write-up.
- **Posting anywhere is Michael's act.** Nothing here has been sent or posted.
- **Not committed.** This file is new and untracked. Opus commits it after the figure check, leaving Michael's uncommitted edits in this repository out of the commit.
