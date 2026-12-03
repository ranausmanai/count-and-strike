# ASI 2027 project: pre-registration addendum (movement and the nest)

*Written 2026-12-04, after the registered tests of `PREREGISTRATION_ASI.md` were run in both leagues.*

The hypotheses below came from open exploration of **NWSL only**; they had not been looked at in WSL. NWSL results for them are therefore exploratory. **WSL is the single confirmation test.**

## Why an addendum
The registered tests showed three things:
- The defending block lags the ball by about 1.4 s in both leagues.
- Faster and more direct switches keep about 1 m more space.
- Neither space nor the "recovery window" turns into penalty-area entries.

Exploration in NWSL suggested that movement, not space, is what converts a switch. It also suggested that long balls are kept by support that is in place before the kick, not by runners arriving during the flight.

## Confirmation rule (WSL)
A hypothesis is confirmed if all of these hold in WSL:
- the like-for-like estimate has the predicted sign with one-sided p < .05, **Holm-corrected across the seven tests D1, D2, D3, D5, E1, E2 and E3**;
- the cross-fitted AIPW estimate has the same sign with p < .05;
- the 10 s pre-decision placebo is clean;
- the detected-only version has the same sign (D tests).

## D. What converts a switch
**Sample:** received switches, direct or relayed, with the reception in the opponent's half (x_rec > 0).
**Primary outcome:** penalty-area entry within 10 s. **Secondary:** shot within 10 s.
**Cells:** reception zone (3 bands) × defending phase × kind.
**AIPW features:** reception location, space at reception, defenders ahead, lateral distance, flight time, defending phase, game state, kind, side time, teammates ahead on the far side.

- **D1 (runner beyond).** At least one teammate run of type *behind*, *run ahead of the ball* or *cross receiver* is under way on the receiving side when the ball arrives. Prediction: more box entries than with none.
- **D2 (lap).** At least one overlap or underlap is under way on the receiving side at reception. Prediction: more box entries.
- **D3 (moving receiver).** The receiver is moving toward goal at ≥ 2 m/s in the 0.5 s before reception, compared with < 0.5 m/s. Prediction: more box entries.
- **D4 (predicted null; report only).**
  - Space at reception: ≥ 10 m vs < 7 m.
  - Recovery time: ≥ 4 s vs ≤ 2 s.
  - Prediction: neither raises box entries by more than 2 percentage points.
- **D5 (movement switch vs static switch).** *Movement* = (D1 or D2) and receiver speed ≥ 2 m/s. *Static* = no far-side run and receiver speed < 0.5 m/s. Prediction: movement switches produce more box entries **and** more shots.

## E. The nest: support in place before the kick
**Sample:** open-play long balls (≥ 30 m, ball height ≥ 3 m).
**Definitions:**
- **Pre-positioned supporter:** a teammate other than the target who is within 10 m of the first-touch point *at the kick*.
- **Arriving runner:** a teammate who is within 10 m at arrival but was not at the kick.

**Cells:** landing zone × defending phase × distance band × defenders within 10 m at the kick (0 / 1 / 2+).

- **E1.** At least one pre-positioned supporter → higher 5-s retention.
- **E2.** Model: a linear probability model of retention on counts of pre-positioned supporters, arriving runners, pre-positioned and arriving defenders and target presence, with landing-grid fixed effects, flight time, distance and ball height, clustered by match. Prediction: the coefficient on pre-positioned supporters is larger than the coefficient on arriving runners (one-sided test of the difference).
- **E3 (the second ball proper).** Among long balls whose first touch is lost, at least one pre-positioned supporter → higher retention 5 s later.
- **E4 (report only).** How often long balls have a pre-positioned supporter; how defenders and attackers converge during the flight.

## Reporting
Every result is reported, confirmed or not. NWSL estimates for these hypotheses are labelled exploratory in the paper.
