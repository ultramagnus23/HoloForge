# Changes since the Applied Optics decision (DRAFT, fill every [[...]] before use)

Manuscript 622884, "Media-in-the-loop holography: designing photopolymer
exposures through a differentiable recording model", declined by Applied
Optics on 25 Nov 2026.

The paper now goes to JOSA B as a new submission, not a transfer, because the
authors pay no publication charges and Optics Continuum charges an APC. JOSA B
does not need this letter; the cover letter (cover_letter.tex) summarizes it.
Keep this file as the point-by-point record of what changed, in case the
JOSA B editor asks how the Applied Optics concerns were addressed.

How to finish this file:

- The editor's words below are copied verbatim from the decision email
  (Topical Editor Nikolay Petrov, sent 25 Nov 2026 21:08 UTC, 26 Nov IST).
  Points 2 to 4 quote one sentence of that email, split at its clauses.
- `[[\Macro]]`: copy the value of that macro from the regenerated
  `numbers.tex`. No number in this letter is typed by hand.
- `[[Section/Fig. ...]]`: fill in once the revised manuscript is laid out.
- `{IF ...}` blocks: keep the branch that matches the result and delete the
  other. Keep the unflattering branch exactly as prominent as the flattering
  one would have been.
- Delete these instructions before sending.

---

Dear Editor,

Thank you for the assessment of manuscript 622884. You judged the simulation work careful but the
evidence under the recording model too thin, and you gave four reasons. The
revision addresses each one, below, with the editor's words quoted and the
change located in the redlined manuscript. Results that do not favour the
model are reported with the same prominence as those that do; they are
collected in the section "What the new evidence does not support" at the end
of this letter.

## Point 1. Reliable practical data

> "A paper is acceptable for publication only if there is convincing evidence
> that, in addition to containing serious modelling, it also adds a new and
> important result to the field and rests on a basis of reliable practical
> data one can actually trust."

**What changed.**

- Every data point the model is checked against is now one of two things:
  - a point read from the published figure with WebPlotDigitizer, on
    calibrated axes;
  - a value transcribed from a published table.
- Each dataset ships with a machine-checked description: source DOI, figure,
  medium, geometry, and the following:
  - whether the stated intensity and dose are per beam or total;
  - whether the index modulation was read during exposure or after the UV
    cure.
  The fitting code refuses a dataset when any of these is missing.
- The earlier curves were read by eye from figure images. They are removed
  from every result and kept only in an archive folder, so the change can be
  audited.
- The digitizing error is measured, not assumed. Gleeson et al. 2011 give the
  same saturated n1 both as a figure and as a table, and the figure read
  agrees with the table to a median [[\DigitizeMedianPct]]% over
  [[\DigitizeNPoints]] points (Section 5.1).
- Every confidence interval now includes whole-series systematic errors:
  - intensity calibration, shared per paper (+/-[[\SysIntensityPct]]%);
  - axis calibration, shared per figure (+/-[[\SysYScalePct]]%).
  Before this, every point was treated as independent.

**Where.** Section 5.1 and its dataset table; Acknowledgment; data and code
archived at [[Zenodo version DOI]].

## Point 2. One curve, one medium, one spatial frequency

> "This manuscript rests on a single eye-digitized dose–response curve of one
> medium at one spatial frequency, "

**What changed.** The model is now calibrated against [[\NMeasuredSeries]]
measured series from [[\NPapers]] independent papers, covering [[\NMedia]]
media and [[\NSpatialFreq]] spatial frequencies (Gleeson et al., Opt. Express
19, 26325 (2011); Zanutta et al., Opt. Mater. Express 6, 252 (2016); Bruder et
al., Polymers 9, 472 (2017), re-digitized). Three tests are new:

1. **Joint calibration per medium** with a 1000-resample bootstrap and an
   identifiability report saying which parameters the data constrains and
   which it does not. Constrained: [[list]]. Not constrained: [[list]]
   (Section 5.2; per-group table in Supplement 1, Section S13).
2. **Held-out prediction across spatial frequency.** The model is calibrated
   at 1428 lines/mm only and then predicts the saturated n1 at every other
   spatial frequency, with no refitting.
   {IF holds: The measurement lies inside the 95% prediction band at
   [[\CrossKFracInside]] of held-out frequencies, median error
   [[\CrossKMedErr]]%.}
   {IF fails: The prediction fails above [[\CrossKFailK]] lines/mm, where it
   [[over/under]]-predicts by [[\CrossKMedErr]]%. We report this as a limit
   of the model, at [[Section 5.2, Fig. ...]], and restrict the design claims
   to the range where it holds.}
   Both holds of D0 and sigma (the model's prior values and the published
   values) are reported side by side (Section 5.3, Fig. 5(d)).
3. **Reciprocity.** Zanutta et al. hold the dose fixed while varying the
   intensity. Fitting the intensity exponent gives
   gamma = [[\GammaFit]] (95% interval [[\GammaCI]]).
   {IF gamma = 1 inside: The manuscript's gamma = 1 is consistent with
   these data.}
   {IF excluded: gamma = 1 is excluded. Every design result has been
   recomputed with the fitted gamma (Section 5.5), and the cost of the
   old assumption is [[\GammaOneNRMSECost]] in NRMSE.}
   (Section 5.4, Fig. 5(e).)

## Point 3. Model output used as data

> "… half of it a model output rather than a measurement, …"

**What changed.**

- No model output is fitted anywhere in the revision.
- The two curves that were model output (Bruder et al. 2017's kinetic
  simulation and Hsieh et al. 2022's model curve) now appear only as labelled
  comparisons, in a separate panel and a separate column of the table, and
  enter no parameter.
- The code enforces this. A dataset marked as model output cannot be fitted,
  and a published table value that is itself a fit output of the authors' own
  model is marked as such and treated the same way.
- [[Say which Gleeson table columns turned out measured and which were fit
  outputs.]]

## Point 4. No physical recording

> "… and no physical recording is presented in support of the central
> claim."

{IF WP5 done:

**What changed.**

- We recorded [[N]] unslanted transmission gratings in [[film]] at
  [[\RecKOne]] and [[\RecKTwo]] rad/um.
- The protocol, predictions and pass/fail rules were fixed and archived
  before the first exposure: commit [[hash]], tag `wp5-preregistered`
  ([[Supplement section]]).
- Designing the dose and visibility through the calibrated model hit the
  target grating strength more closely than a linear design in
  [[\RecMILWins]] of 8 pre-registered pairs; the pre-registered criterion
  was 7 of 8. [[Supported / inconclusive / against]].
- The model calibrated at the first spatial frequency predicted the second
  with [[\RecCrossKFracInside]] of points inside its band.
- The recording tests the mechanism behind the design gain in the design
  space a two-beam interferometer controls. It does not reproduce the
  full benchmark grid, which needs a projected exposure; we say so in
  [[Section ...]].
}

{IF WP5 not done:

**What changed.**

- We could not secure laboratory access for a recording before this revision.
- We do not claim experimental validation of the design method, and the
  abstract and conclusion now say the method is validated against published
  measurements, not against a recording of our own.
- A recording protocol, with predictions and pass/fail rules fixed before
  any exposure, is in Supplement 1, Section S14 (full version
  `docs/recording_protocol.md`, tag `wp5-preregistered`), so the test can be
  run and judged by anyone with the equipment. The Limitations section and
  Section 5.6 state that it has not been run.
- The physical test it describes is planned for [[month]] at [[lab]].
}

## The headline result, restated

- The design gain is now computed over the calibrated parameter posterior
  ([[\NPosteriorDraws]] draws per medium), not at illustrative parameters
  (Section 5.5). [[If WP4 ran at reduced scale: say so, with \PostEstimateKind.]]
- The abstract's headline sentence is generated from that distribution: the
  model-based design beats the media-blind design in [[\PostFracWin]] of
  draws, median gain [[\PostMedianGain]] dB (95% interval
  [[\PostGainCI]]).
- The previous version used a non-local length (0.08 um) and a monomer
  diffusivity outside the literature ranges it cited. The revision uses
  fitted values, and [[the gain survives / shrinks to ... / vanishes for
  ...]].
- Independently of the fit, the three headline cells were re-run with
  published transport parameters (Bayfol HX and AA/PVA): MIL - BSGD is
  [[L1 numbers]] dB against [[nominal]] dB, with the stronger GPC and SAT
  baselines alongside (Section 5.5). The mechanism ablation
  already showed the gain at Bc = 2 survives removing diffusion or
  non-locality entirely (Section 4.5 and its table).

## What the new evidence does not support

[[List every result that goes against the model or narrows a claim, each with
its number and section, e.g. parameters the data cannot constrain (the
non-local length of the Bayfol-type medium is not identifiable from
transmission gratings at these spatial frequencies, because it changes n1 by
at most about 1.5% up to 3000 lines/mm), a failed held-out spatial frequency, gamma != 1, posterior draws
in which the method loses, a negative WP5 outcome. This section is not
optional and is not shorter than any success section above.]]

## Other changes

- The recording model gained one optional element: a readout after the
  post-exposure UV cure (dark diffusion of the remaining monomer, then
  fixing). It is used only for data read after curing; the exposure physics
  is unchanged (CHANGELOG). [[The manuscript does not describe this yet: add
  two sentences to Section 2.2 before sending.]]
- [[Anything else from CHANGELOG.md that a referee would notice.]]
- Table 1 now says plainly that the default D0 and sigma are illustrative
  and not published values, and points to Section 5.5 for the gain at fitted
  and published values.
- The disclosure of AI-assisted figure reading is removed, because no data
  depends on it any more; the Acknowledgment now says the author digitized
  every point with WebPlotDigitizer. The acknowledgment of AI assistance with
  code and writing is kept.

A redlined manuscript against the Applied Optics version is attached. All
code, data and the numbers in this letter are reproducible from
[[repository tag]] and archived at [[Zenodo DOI]].

Sincerely,
Chaitanya Tripathi
Ashoka University
