# Revision v3: master prompt

Paste everything below the line into a fresh Claude Code session opened at the
repository root (laptop or makerspace machine). It is written so the session can
work through it without this chat's context.

---

You are working on HoloForge Part 2, "Media-in-the-loop holography: designing
photopolymer exposures through a differentiable recording model", sole author
Chaitanya Tripathi (Ashoka University). Code and results are in `part2/code/`,
the manuscript in `part2/paper/`. Read `part2/code/README.md`,
`part2/code/REPRODUCE.md`, `part2/paper/REVIEW_NOTES.md` and
`part2/code/data/literature/DIGITIZE_TODO.md` before changing anything.

## Where things stand

- JOSA A desk-rejected the paper (Oct 2026) on scope and its simulation-only
  limit.
- Applied Optics rejected it on 26 Nov 2026 (manuscript 622884) after editorial
  review. The editor's reasons, which this revision exists to answer:
  1. The paper must rest on "reliable practical data one can actually trust".
  2. It rests on a single eye-digitized dose-response curve of one medium at one
     spatial frequency.
  3. Half of that data is a model output rather than a measurement
     (`bruder2017_..._sim.csv`, `hsieh2022_...csv`).
  4. No physical recording supports the central claim.
  The editor also said the simulation work itself is careful, and offered a
  transfer to Optics Continuum, which judges technical accuracy and rigor
  without judging impact or significance.
- Target for this revision: **Optics Continuum, via the transfer button in
  Prism** (manuscript 622884), with a redlined manuscript and a response letter
  that answers each of the four points above. A transfer keeps the editorial
  history and is faster than a fresh submission.
- Do not submit anywhere that solicited the paper by email. An "Open Access
  Journal of Mathematical and Computer Science" (oaskpublishers.net) emailed on
  10 Dec 2026 inviting a submission; it carries the signs of a predatory
  publisher and publishing there would block a legitimate journal later.

## What will and will not move the odds

More GPU hours on the existing grid will not. Every committed tier already ran
to completion; rerunning it changes no conclusion the editor objected to.
Folding HoloAgent into this paper will not either: the objection is about the
evidence under the recording model, and an LLM layer on top adds surface area
for the same objection. HoloAgent stays a separate project and paper.

What does move the odds, in order of strength:
1. A physical recording that tests the central prediction (answers point 4).
2. Several measured datasets, properly digitized, across media and spatial
   frequencies, with a held-out prediction across K (answers points 1 to 3).
3. Propagating the calibrated parameter uncertainty into the design gain, so
   the headline result is stated with the uncertainty the data supports. This
   is where the extra GPU compute goes.

## Ground rules (carry over from earlier revisions)

- Literature data enters only as CSVs in `part2/code/data/literature/` with a
  sibling YAML (schema in `DIGITIZE_TODO.md`). Never invent or visually
  estimate data points. If a dataset is missing, stop and say which one.
- Points must come from WebPlotDigitizer or from transcribed tables, never an
  AI reading of a figure. Keep superseded CSVs under `superseded/`.
- Every number in the manuscript is a macro in `numbers.tex` produced by a
  script. `scripts/check_consistency.py` must pass.
- Do not change the recording model's physics unless a work package below
  calls for it, and record any change in `CHANGELOG.md`.
- Model-output curves are never used as measurements. They may appear only as
  a labelled comparison.
- Report results that do not flatter the model with the same prominence as
  those that do.
- Verify every new reference against Crossref (title, first author, year,
  volume, pages) before it reaches `refs.bib`.

## Schedule: two passes

The 20 Dec date in the solicitation email is that journal's deadline, not
ours. The Optics Continuum transfer has no fixed deadline. 20 Dec is kept only
as a self-imposed target for pass 1.

**Pass 1, laptop only, by 20 Dec** (RTX 3050, 4 GB VRAM, plus CPU):
- 10 to 12 Dec: WP0 data (digitizing and transcribing, by hand).
- 12 to 14 Dec: WP1 multi-dataset calibration, WP3 reciprocity test (CPU).
- 14 to 15 Dec: WP2 cross-K held-out prediction (CPU).
- 15 to 18 Dec: WP4-lite on the laptop GPU. Run `probe --manifest P1` first and
  shrink P1 to what fits in about 48 h at 4 workers: the 3 cells that carry
  the headline claim, 20 posterior draws per medium, 1 seed. Disable sleep.
- 18 to 20 Dec: WP6 manuscript and response letter built on the pass 1
  numbers, with every WP4 number marked as a reduced-draw estimate.
- 20 Dec: decide whether to transfer now or after pass 2. Transfer now only if
  WP2's held-out prediction holds up across K; otherwise wait for pass 2.
- In parallel all week: WP5 enquiries (which lab has a laser, optical table and
  photopolymer film, and when it is free in January).

**Pass 2, January, makerspace and lab:**
- WP4 at full scale on the makerspace GPUs (50+ draws, 3 seeds, all headline
  cells) through `runner/holorun.py campaign`; `pack` and merge.
- WP5 physical recording if a lab slot is confirmed.
- Regenerate every number (`rebuild`), update the response letter, transfer
  (or resubmit the revision if already transferred).

## Work packages

Use the portable runner for anything that runs code:
`python runner/holorun.py <setup|doctor|probe|campaign|fits|rebuild|pack>`
(or `HoloForgeRunner.exe` on Windows).

### WP0. Data (Chaitanya, by hand, about 3 hours; blocks WP1 to WP3)

Digitize with WebPlotDigitizer, following `DIGITIZE_TODO.md` exactly:
- Gleeson et al. 2011, Opt. Express 19, 26325: Fig. 3 (AA/PVA, three
  intensities), Fig. 4 (BMS, three intensities), Fig. 5 (saturated n1 against
  spatial frequency, both media; record transmission or reflection geometry per
  series). Transcribe Tables 6 and 8.
- Zanutta et al. 2016, Opt. Mater. Express 6, 252: Fig. 4 (Dn against writing
  intensity at constant dose, 600, 1000 and 1400 lines/mm).
- Re-digitize `bruder2017_growth_dn_K8.98_exp.csv` and the two model-output
  CSVs from `source_figures/`; move the old files to `superseded/`.
Gate: at least 6 measured series over at least 3 spatial frequencies and 2
media, each with a YAML, `pytest tests/test_fit_literature_curves.py` green.

### WP1. Multi-dataset calibration (CPU, a few hours)

Write `experiments/fit_multidataset.py` (the runner's `fits` command already
calls it when it exists). It loads every CSV and YAML pair, fits per medium
with kappa, dn_max, D0, sigma and k_bleach free where the data identifies them,
and writes `results_multidataset_fit.json` with per-series NRMSE, parameter
estimates, a parameter bootstrap (at least 1000 resamples, saved as draws, not
just intervals) and an identifiability report (which parameters the data
constrains and which it does not). Compare fitted D0 and sigma with the values
Gleeson et al. publish in Tables 6 and 8, and with Bruder et al. 2017's sigma^2.
Gate: tests for the loader and the fit on a synthetic dataset with known
parameters; the fit recovers them within the bootstrap interval.

### WP2. Held-out prediction across spatial frequency (CPU)

Calibrate on the K = 8.97 growth curves only, then predict the Gleeson Fig. 5
saturated n1 at every other spatial frequency without refitting. Report
prediction error per K, with the bootstrap band. This is the paper's answer to
"one spatial frequency". If the prediction fails at some K, report where and
why; that is a result, not a reason to drop the section.

### WP3. Reciprocity test (CPU)

The twin uses gamma = 1, which predicts Dn independent of intensity at
constant dose. Zanutta Fig. 4 reports a decreasing trend. Fit gamma on that
data and report both outcomes: the model with gamma fitted, and the error
the gamma = 1 assumption costs. If gamma changes, every downstream number
changes; do that in WP4, not by hand.

### WP4. Design gain under calibrated uncertainty (GPU, makerspace)

1. Write new medium configs from WP1 (`configs/media/*_v3.yaml`); the job
   config hash includes the medium, so new results never collide with old.
2. Add a manifest tier `P1` in `experiments/manifest.py`: the main-grid cells
   that carry the headline claim, with the medium drawn from the WP1 bootstrap
   draws (50 draws per medium is a sensible start), MIL against the
   media-blind baseline, 3 seeds.
3. `python runner/holorun.py probe --manifest P1` on the makerspace GPU, then
   size the run to the hours available and
   `python runner/holorun.py campaign --queue P1,M1A`.
4. `pack`, carry the zip back, unzip over the repo, and extend
   `analysis/aggregate.py` to report the gain as a distribution over the
   calibrated parameter posterior: median, interval, and the fraction of draws
   in which media-in-the-loop design beats media-blind design.
Gate: the headline sentence of the abstract is produced from this
distribution, not from the nominal parameters.

### WP5. Physical recording (strongest single change; do it if at all possible)

Smallest experiment that tests the central claim: record unslanted
transmission gratings at two spatial frequencies in one commercial photopolymer
film, at a few exposures each, once with the media-blind exposure and once
with the media-in-the-loop exposure, and measure first-order diffraction
efficiency with a power meter. Equipment: a single-longitudinal-mode laser at
the film's sensitive wavelength, a beam splitter, two mirrors, a vibration
isolated surface, a film holder, a power meter. Ask the Ashoka physics
department and the makerspace what exists; Prof. Shubhashish Banerjee
(computer vision) may know who on campus has optics equipment. Write `docs/recording_protocol.md`
before any exposure, including what result would count against the model.
Even a small, honest dataset here outweighs everything else in this list.

### WP6. Manuscript and response (after WP1 to WP4, and WP5 if done)

- Reframe the claims to what the new evidence supports. Section 5 (twin
  validation) becomes multi-dataset; add the cross-K held-out result and the
  reciprocity result; the headline gain carries its WP4 interval.
- Remove the AI-visual-read disclosure once no data depends on it; keep the
  AI-use acknowledgment for code and writing assistance.
- Write `part2/paper/response_to_editor.md`: each of the editor's four points,
  quoted, then exactly what changed and where.
- Produce a redlined PDF (latexdiff against the Applied Optics version) for the
  transfer.
- Run `python runner/holorun.py rebuild`, then `pre_submit_check.py`.

## Report back

After each work package: what ran, the numbers it produced, which gate passed
or failed, and anything that weakens the paper. Do not push to `main`. The
runner lives on the `portable-runner` branch, so start from it
(`git checkout portable-runner && git checkout -b revision-v3`), work on
`revision-v3`, and open a pull request at the end.
