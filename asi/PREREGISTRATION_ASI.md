# ASI 2027 project: pre-registration

**Title:** Does the bait pay off? Block-shift lag, far-side space and second-ball structure in women's soccer

*Written 2026-12-04, before any outcome was computed. At this point one match had been downloaded, to read the file formats only.*

## Data
SkillCorner broadcast tracking (10 Hz) and dynamic events for two competition editions, 321 matches in total:
- NWSL 2025 — the **discovery** league.
- WSL 2025/26 — the **confirmation** league.

Licensed for this project only. The data is never committed or shared; only code and aggregate results are public.

## Rules for every test
- **Discovery, then confirmation.** A hypothesis is tested in NWSL first. It counts as *confirmed* only if WSL shows the same sign with one-sided p < .05. With several hypotheses in a family, Benjamini–Hochberg 5% applies in discovery and Holm in confirmation.
- **Like for like.** Comparisons are made within matched situations: pitch third, channel, the defending team's phase (high / medium / low block), score state, and pressure on the passer.
- **Stress test.** Any positive result is re-estimated with a cross-fitted doubly robust (AIPW) model, with standard errors clustered by match.
- **Placebo.** The same contrast is run on the 10 s *before* the decision (team xThreat gained and entries into the final third). A difference that already exists before the decision marks the result as selection, not effect.
- **Detection quality.** Broadcast tracking extrapolates players who are off camera. Each primary test is repeated using only frames where the relevant players (receiver, nearest defenders) are detected. If the two versions disagree in sign, the result is reported as unreliable.
- **Thresholds.** Any numeric threshold not fixed below is set from non-outcome distributions in NWSL only (e.g. a median flight time) and is logged in `results/asi_thresholds.json` before outcomes are read.

## Definitions
- **Side spell (bait).** The ball stays on one side of the pitch (|y| ≥ 9 m, same sign) for ≥ 3 s of continuous team possession, in the middle or attacking third.
- **Switch.** A pass that moves the ball ≥ 25 m laterally to the opposite side (the end point's y has the opposite sign and |y| ≥ 9 m).
- **Block shift.** The defending outfield centroid's y, regressed on ball y per team-match. The *lag* is the delay that maximises the cross-correlation of lateral velocities.
- **Far-side space.** The distance from the switch receiver to the nearest defender. It is measured at release and at reception. *Space kept* = space at reception − space at release.
- **Recovery time.** The time from reception until the nearest defender is within 3 m of the receiver.
- **Outcomes** (for the possessing team after the switch is received):
  - (a) a penalty-area entry within 10 s — the **primary** outcome;
  - (b) the possession leads to a shot (`lead_to_shot`);
  - (c) xThreat of the best action within 10 s.
- **Long ball.** An open-play pass ≥ 30 m with `high_pass` true. *Local balance* = attackers minus defenders within 10 m of the first-touch point, measured at arrival. *Retention* = the same team is in possession 5 s later.

## Hypotheses

### A. The bait (replication, then the new question)
- **A1 (replication).** Switches made after a side spell arrive with more far-side space than switches made without one.
- **A2 (lag exists).** The defending block's lateral lag is > 1 s in both leagues (descriptive, with a bootstrap CI by match).
- **A3 (the window; primary).** Among switches after a side spell, those whose *first forward action* comes inside the recovery window (before the nearest defender closes to 3 m) produce more penalty-area entries within 10 s than those where the receiver is closed down first. A forward action is a forward pass or a carry of ≥ 5 m toward goal.
- **A4 (speed of the switch).** For the same lateral distance, faster switches (flight time below the NWSL median for their distance band) keep more space at reception and produce more penalty-area entries.
- **A5 (direct vs relayed).** A switch made in one pass does better than a switch made in two or more passes through the centre, measured in space at reception and penalty-area entries. The lateral displacement and starting zone are held equal.
- **A6 (the missed switch; uses passing options).** During side spells, when a far-side passing option exists (an option on the opposite side with xpass_completion ≥ .6), possessions where it is played produce more penalty-area entries than those where it is not, after AIPW and the placebo. We report how often the option exists and how often it is taken.

### B. Second balls
- **B1 (replication).** Retention rises with local balance at arrival. +1 beats level by ≥ 10 percentage points in both leagues, and +2 adds < 5 points over +1.
- **B2 (how +1 is built).** Decompose the attackers within 10 m at arrival into three groups: *already there at the kick*, *arrived during the flight*, and *the target*. Hypothesis: runners who arrive during the flight contribute more to +1 than players already there. Each extra arriving runner raises retention (AIPW).
- **B3 (flight time).** For the same distance, longer flight times lower the local balance at arrival (defenders close faster) and lower retention.
- **B4 (where).** Long balls aimed at wide channels reach +1 more often than central ones, with the same team shape at the kick (descriptive, then tested on retention).
- **B5 (pay-off).** Retained long balls at +1 lead to more penalty-area entries within 15 s than retained long balls at level balance. Our earlier snapshot work found no chance gain; this re-tests it with movement data.

### C. Game state (report only)
A3, A4, B1 and B2 are reported by score state (leading / level / trailing) and by team-strength tercile (season points per match, leave-one-out).

## What counts as a finding
- A coachable claim goes in the paper only if it is **confirmed in WSL**, survives **AIPW**, passes the **placebo**, and holds on **detected-only** frames.
- Everything else is reported as null or exploratory, with its numbers.

## AI use
AI coding tools (Claude) were used to write the analysis code and to draft text. This will be disclosed in the paper's methods section and in an AI-use statement.
