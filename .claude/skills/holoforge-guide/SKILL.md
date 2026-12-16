---
name: holoforge-guide
description: Set up, run and test HoloForge (computational holography research, Part 1 preprint and Part 2 paper). Use before changing code, results or the manuscript in this repo.
---

# HoloForge: working guide

## What it is

Computational holography research by one author.

- `part1/`: a phase-only hologram degradation study (Angular-Spectrum propagation, Gerchberg-Saxton, physical and perceptual metrics). Published as an Optica Open preprint.
- `part2/`: media-in-the-loop holography, designing photopolymer exposures through a differentiable recording model. Manuscript in `part2/paper/`, code and results in `part2/code/`.

Holo-Agent (separate repo) wraps the Part 2 code as tools, so changes to Part 2's public functions can break it.

## State

Part 2 was declined by JOSA A (Oct 2026) and Applied Optics (Nov 2026). On 16 Dec 2026, draft PR 18 (branch `optics-continuum-wp6`) prepares a revision for JOSA B, and PR 17 fixes the README's Part 2 status line. Check both before touching `part2/`.

## Setup and tests (Part 2)

All commands from `part2/code/`. On Windows set `PYTHONUTF8=1`.

```bash
pip install -r requirements.txt
python -m pytest -q tests
```

## Reproduce the paper

`part2/code/REPRODUCE.md` is the source of truth. In short: `python analysis/aggregate.py`, then `python scripts/make_numbers_tex.py`, then the analysis and figure scripts it lists.

## Part 1

```bash
cd part1/code
python run_experiments.py
```

## Rules for this repo

- Every number in the manuscript, supplement and cover letter is a LaTeX macro in `part2/paper/numbers.tex`, generated from committed results. Never type a number into the `.tex` by hand; `scripts/check_consistency.py` fails if you do.
- Do not name a journal as the current submission target in the README unless the submission has actually been made.
- Changes go through pull requests (PRs 11 to 18 all did).
- There is no test CI here (only a security audit), so run the tests yourself before opening a PR.

## Related repos

The index of all of Chaitanya's repos, with what each does and how they connect, is at https://github.com/ultramagnus23/ultramagnus23/blob/main/.claude/skills/ultramagnus23-repos/SKILL.md.

Last checked: 16 Dec 2026. If a command here fails, trust the README and CI over this file, then fix this file in the same PR.
