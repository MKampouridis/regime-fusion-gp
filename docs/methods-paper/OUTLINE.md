# Outline: the combined methods paper

Draft by Claude (Fable), 5 December 2026, for Michael. Basis: `DECISIONS.md` rows of 3 and 4 December, `~/code/GP_REVIEW_2026-12-04.md`. Nothing here is decided. "RF" is this repo, "LP" is llm-primitives-stgp.

## Title, argument, venue

**Working title.** *Could it have found one? Positive controls and detection power for genetic programming on financial data.*

**Argument.** Published GP trading results, our own ActTrade among them, can arise with no predictive skill, and we show how with eight short propositions. Two pre-registered programmes on different data and code (RF's frozen campaign; LP's E1–E4) then found no skill. A null like that says little until one knows whether the design could have found an edge, so we plant signals of known strength and measure how often the GP and simple reference learners find them. In the timing design the search fits pure noise to the same training score as market data, and detection needs edges far above any realistic one. In the ranking design the GP finds planted factors of realistic strength, loses to a single input on a plain linear factor, and wins only when the factor reverses between market states. We propose the protocol (null control, planted signal, reference learners, chance level) as a condition for reading any GP finance result.

**Venues (my estimates, not measured).**
- *Applied Soft Computing*: about 40%. It published ActTrade, so the paper answers work in the same journal. Needs the co-author's agreement first.
- *Genetic Programming and Evolvable Machines*: about 40%. The natural home for a methods paper about GP.
- *IEEE TEVC* or *Evolutionary Computation*: about 10%. A stretch: no new algorithm and no positive result.
- Risks at any venue: "negative results", "known from Bailey and López de Prado", and a synthetic world that referees may call too simple.

## Sections

| # | Section and claim | Evidence | Status |
| --- | --- | --- | --- |
| 1 | Introduction: a null needs a positive control | The argument above | Not written |
| 2 | How success appears without skill: eight propositions | `theory.tex`, simulations in `checks.py` (for example: no-skill median per-trade Sharpe 6.0 with three overlapping trades; best of 1,000–10,000 noise rules reaches 1.9–2.2 in training) | Written (draft of 4 November). Needs fitting to the combined framing |
| 3 | Null 1: the frozen RF campaign, 2019–2025. No confirmatory comparison significant; nothing beats buy-and-hold; 7% of 179 runs above the random-date 95th percentile (p = 0.11) | `DECISIONS.md` 4 November; `theory.tex` remarks; `PROTOCOL.md` | Results in hand, but no table is committed under `reports/` |
| 4 | Null 2: LP E1–E4. Evolution never improved on its own random first population out of sample (gain −0.07 to +0.03 in E1); rules trail the trend rule by 0.50–0.68 (E2, E3); 0 of 140 runs pass the gate (E4) | LP `reports/gpdev/e1.md`–`e4.md`; D-091 to D-099 | Results in hand |
| 5 | Detection power, timing design. On pure noise the search reaches training Sharpe 0.75 (market data 0.77–0.81). At planted Sharpe 1 the gate passes 12%, 0%, 0% of runs; only at 2 does it pass 88–100%. RF control 1B: found in 9% of runs with nothing planted, 15%, 37%, 58% at IC 0.10, 0.20, 0.30, where Proposition 7 says timing needs 0.07–0.14 | LP `e5.md`, D-101, D-103; RF `control_report_score-rank.txt` (section 1B, 499 older runs) | E5 and 1B in hand. **E5x verdict (LP D-111, `reports/gpdev-e5x/e5x.md`, ce83eed):** at 6 × 6, planted Sharpe 0.5, underpowered for any learner (oracle 75%, best single rule 9%, ridge 0%, GP 5%); at 15 years the best single rule finds it (50% at 6 × 15, 75% at 30 × 15) and the GP at about half (25%, 41%), mainly through selection under noise (seeded run kept the true rule in 5%/2% at 6 × 6, 55%/15% at 30 × 15) |
| 6 | Detection power, ranking design (control 1A, 1,720 runs). Single factor of IC 0.05 among 700 stocks: found in 100% of runs. Plain linear factor at IC 0.02: GP captures 0.27 of the oracle, the best single input 1.00. Reversal plant, 700 stocks, IC 0.05–0.10: GP 0.87–0.91, best single input and ridge about zero, LightGBM 0.25–0.72. Rare state: P3 found in 91 of 100, P4 in 98 of 100 (chance 6%, 14%) | `reports/e10-s1-control/control_report_score-rank.txt`; `reports/e10-s1-checks/` (three reports, `collection.md`) | Results in hand |
| 7 | From control to real data. E9: 5.4% a year before costs, 2.9% after, because turnover is 0.25 against 0.09–0.17 for the benchmarks. Does scoring with bands repair it? | `DECISIONS.md` 11 November; `E10_S2_PLAN.md` | **Pending: S2 result** (300 runs; marks 0.1700 turnover and −1.00 point against ridge). If the gate fails, S2 is reported here as it fell. If it passes, I propose this section stays short and E10 keeps the real-data story; Michael to decide |
| 8 | The protocol, and what we got wrong | Sections 5–7; the list below | Not written |
| 9 | Related work and limits | Prior art below | Not written; nothing verified |

## Before a first full draft, in order

1. **E5x.** Done 5 Dec 2026 (LP D-111). Fable's condition for a benchmark paper (no learner detects a realistic edge) is not met, so the stand-alone methods paper is not written now; this outline is kept as a record and E5x as validation material for a later positive paper.
2. **S2.** Build, review, run, verdict. It fixes the content of section 7. *Michael: approves the verdict row.*
3. **ActTrade co-author.** Show her `theory.tex`. Her answer decides whether ActTrade is named, whether she is an author, and whether ASOC is open. *Only Michael.* This can start now; sections 2 and 3 depend on it.
4. **A table of sources.** Every figure in `theory.tex` and section 3 traced to a committed report. The frozen campaign's and E9's summaries are not under `reports/` today (E9's sits in `data/logs/`). Sonnet and Opus can do it once Michael says yes.
5. **Literature check** of the list below (Fable, with a search tool, or Michael).
6. **One vocabulary.** "Found" has three definitions (1A: the rule uses the planted input; E5: match of 0.5; E5x: null bar and match). Both repos have experiments called E1–E5; `theory.tex` cites RF's E1, not LP's.
7. **Venue, authors, AI-use statement.** *Only Michael.*
8. Draft, in the order 5, 6, 4, 3, 2, 7, 8, 1.

WRDS's terms do not hold this paper up: it uses no WRDS data. They matter only for E10. The data here (Yahoo, SEC, GDELT, FNSPID) cannot be redistributed, so the package is code and build scripts.

## Weaknesses the paper must report

1. **Condition 1 waived twice after results were seen** (11 November and 4 December), each time for the best-single-input reference (−0.090% against a band of 0.086%).
2. **Check A not met by its letter.** Ridge −0.071% against 0.055% on 300 samples. The gate's first part was then satisfied by an examination added after that result (6,000 samples, all 12 comparisons inside three standard errors, largest 1.51).
3. **The rank fitness replaced the approved fitness** after the first control failed (11 November). The repairs were chosen on the control only, but after its results.
4. **Long samples.** 10 runs a cell, 630 dates not run, no pass mark fixed in advance, and the recorded prediction was wrong.
5. **Check B's limits.** The planted state is seen without error; "found" counts inputs used.
6. **E5's "machinery sound"** is stronger than its figures: detection is certain only at Sharpe 2, the grid had nothing between 0.5 and 1, and the planted rule's fresh Sharpe came from one sample. E5x changes the gate (each learner's own null bar) and amended two null controls before any result (D-107).
7. **The GP loses on a plain linear factor** in every cell. Its case rests on state-dependent effects existing in real returns, which we have not shown.
8. **Synthetic worlds are simple** (one noise model, stationary plants), so detection rates are upper bounds.
9. **Section 3 is not a replication.** ActTrade's data were unavailable (`DECISIONS.md`, 28 October), yet `theory.tex` calls it a replication four times. The 2019–2025 years have been seen, and the pilot's 2018 figures are not out of sample for A0 or the benchmarks.
10. **E9's "skill holds" is not cited** as evidence of skill: 5.4% is about the composite's own result, on survivors only.
11. **LP's pilot "GO" (D-059) carried no information**, and E1–E3 reused the same validation years.

## Prior art to verify (all from memory, unverified)

- Chen and Navet (2006, 2007): pretests for GP trading (random and "lottery" strategies); efficient markets or inefficient algorithms. The closest prior work; it must be read first.
- White (2000), Reality Check; Sullivan, Timmermann and White (1999); Hansen (2005), SPA.
- Bailey, Borwein, López de Prado and Zhu (2014 and 2017): backtest overfitting and its probability.
- Harvey, Liu and Zhu (2016); Harvey and Liu (2015), "Backtesting"; Arnott, Harvey and Markowitz (2019), a backtesting protocol.
- Allen and Karjalainen (1999); Neely, Weller and Dittmar (1997): early GP trading rules out of sample.
- Gu, Kelly and Xiu (2020): machine learning for returns, with a simulation of known signal.
- Novy-Marx and Velikov (2016), costs and banding; Hou, Xue and Zhang (2020), anomalies concentrated in very small stocks.
- La Cava and others (2021), SRBench: ground-truth recovery in symbolic regression.
- ALPHAS2 and EvoQuantLab: named in LP's survey; I cannot confirm either.
- Already cited in `theory.tex`, also to check: Lo (2002), Stambaugh (1999), Grinold (1989), Bailey and López de Prado (2014).
