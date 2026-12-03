# ASI Summit 2027 project: does the bait pay off?

Code and pre-registrations for a study of switches of play and long balls in women's soccer (NWSL and WSL), using SkillCorner tracking and dynamic events provided through the American Soccer Insights Summit research programme.

**No data is in this repository.** The tracking and event data are licensed for this project only and are never committed. Credentials are read from a local `.env` file that is git-ignored.

| File | What it does |
|---|---|
| `PREREGISTRATION_ASI.md` | Round-one hypotheses, written before any outcome was computed |
| `PREREGISTRATION_ASI_ADDENDUM.md` | Round-two hypotheses, written after exploring the discovery league only |
| `sc.py`, `fetch.py` | API access and a resumable downloader that stores tracking compactly |
| `build.py` | Builds analysis tables: switches, side spells, long balls, block lag |
| `analyse.py`, `analyse2.py` | The registered tests: like-for-like, doubly robust (AIPW), placebo, detected-only |
| `figs.py` | Figures from aggregate results |

AI coding tools (Anthropic's Claude) were used to write this code under the author's direction.
