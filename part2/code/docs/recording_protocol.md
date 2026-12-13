# WP5 recording protocol (DRAFT, not yet pre-registered)

Status: draft written 13 Dec 2026, before any lab slot, film or laser is
confirmed. Everything marked **[FIX BEFORE EXPOSURE]** must be settled, and
this file committed and tagged (`git tag wp5-preregistered`), before the first
exposure. After that tag, the predictions and the pass/fail rules in sections
5 and 6 do not change. Any later change is a dated amendment at the end of
this file, and the paper reports it.

## 1. What this experiment can and cannot test

The paper's design variable is an arbitrary exposure profile E(x) under a mean
dose E0 and a peak-to-mean budget Bc (manuscript Eq. 1). A two-beam
interferometer cannot write an arbitrary E(x). It writes one sinusoid,
E(x) = E0 (1 + V cos Kx), and its only design knobs are the mean dose E0 and
the visibility V (set by the beam ratio). The peak-to-mean ratio is 1 + V <= 2,
so a two-beam setup reaches only the Bc = 2 cells.

The protocol therefore has two tiers:

- **Tier A (two-beam, the minimum kit; this is the plan).** It tests the
  claim in the one design space a two-beam setup controls: designing the
  dose and visibility *through the calibrated recording model* hits a target
  grating strength better than designing them *through a linear dose
  response*. That linear assumption is the media-blind baseline (BSGD) of the
  paper. Tier A also tests the model physically across spatial frequency: it
  calibrates at one K and predicts another, a physical version of WP2.
- **Tier B (only if a DMD or SLM projection setup exists).** This is the
  paper's actual benchmark: a binary bar target at low K and Bc = 2, 4, 8,
  written by projecting the designed E(x) through a reduction objective.

Tier A does **not** test the headline numbers (the 29 of 30 cells, the
2.52 dB). The paper must say so. Tier A tests the mechanism those numbers rest
on.

## 2. Equipment

| Item | Requirement | Why |
|---|---|---|
| Laser | Single longitudinal mode at a wavelength the film is sensitive to (e.g. 532 nm DPSS, or 405 nm for violet-sensitive film); coherence length well above the path difference | Stable fringes |
| Optics | Variable beam splitter (half-wave plate plus polarizing beam splitter), two mirrors, a spatial filter or expander, a shutter | Set V through the beam ratio, uniform beams, timed exposures |
| Table | Vibration-isolated surface; enclosure against air currents | Fringe drift washes out the grating |
| Film | One commercial self-developing photopolymer. Candidates: Bayfol HX (Covestro); others only if their sensitivity matches the laser. **[FIX BEFORE EXPOSURE: product, lot, thickness, sensitive band from the datasheet]** | The model needs one medium, calibrated in this session |
| Cure | The film maker's specified UV or white-light bleach | Fixes the grating; readout is `after_cure` |
| Readout | Probe laser (any wavelength once the film is cured), rotation stage with 0.01 deg or better resolution, power meter (two heads, or one moved) | First-order diffraction efficiency and the Bragg curve |
| Power | Calibrated power meter at the film plane, aperture smaller than the beam | Intensity is the largest systematic error |
| Safety | Laser safety training, eyewear for the wavelength and class, the lab's own rules | Required before anything else |

**[FIX BEFORE EXPOSURE]** Who owns each item, and the lab and date (see the
brief: Ashoka physics department, the makerspace; ask Prof. Shubhashish
Banerjee who on campus has optics equipment).

## 3. Geometry and spatial frequencies

Unslanted symmetric transmission gratings: the two beams meet the film at
plus and minus theta in air, so the period is Lambda = lambda / (2 sin theta)
and K = 2 pi / Lambda. The fringes are then normal to the surface, as the
paper's main grid assumes (its slant results say why this matters).

| Label | K (rad/um) | Period (um) | Lines/mm | Half-angle at 532 nm | Why |
|---|---|---|---|---|---|
| K1 (calibrate) | 1.96 | 3.21 | 312 | 4.76 deg | Lowest K of the main grid, where the simulated gain is largest |
| K2 (predict) | 3.93 | 1.60 | 625 | 9.58 deg | The near-crossover K of the ablation studies |
| K3 (optional) | 8.98 | 0.70 | 1429 | 22.3 deg | Ties to Gleeson 2011 and Bruder 2017 |

At 405 nm the half-angles are 3.6, 7.3 and 16.8 deg. **[FIX BEFORE EXPOSURE:
recompute for the laser actually used, and measure the period afterwards from
the Bragg angle.]**

Thin-grating caveat: at K1 the Klein-Cook parameter Q = 2 pi lambda T /
(n0 Lambda^2) is small for a thin film (about 3.5 for T = 16 um at 532 nm, against about 14 at K2), so
several diffraction orders appear and two-wave Kogelnik theory does not hold.
For K1 the readout records every visible order, and dn1 is extracted with
the paper's own beam-propagation readout, not with Kogelnik. **[FIX BEFORE
EXPOSURE: compute Q for the actual film and K, and choose the extraction
method per K.]**

## 4. Procedure

All exposures in one session, from one film lot, with the room conditions
logged. Each sample gets a random code; the person measuring diffraction
efficiency does not know which design a sample got.

**Step 0: intensity and visibility check.** Measure each beam's power at the
film plane through a fixed aperture. Total mean intensity is I = I1 + I2.
Visibility for equal polarization is V = 2 sqrt(I1 I2) / (I1 + I2). Log both
for every exposure; the YAML fields `intensity_definition: total` and
`dose_definition: total` then hold by construction.

**Step 1: calibration at K1 (V = 1).** A dose series of 6 to 8 doses spanning
the film's whole dose response, from barely visible to saturated, at one
intensity. **[FIX BEFORE EXPOSURE: doses, from a test strip or the
datasheet.]** Repeat 2 doses at a second intensity (a factor of 4 apart) for
the reciprocity check (WP3).

**Step 2: cure and read.** Cure as specified. Scan the Bragg curve of each
grating; record the peak first-order efficiency, the zero-order transmission
and the angular width. Read a blank film area for absorption and Fresnel
loss; efficiency is P1 / (P0 + P1) after that correction. Thickness T comes
from the datasheet and is checked against the width of the Bragg curve.

**Step 3: fit.** Run `experiments/fit_multidataset.py` on the Step 1 data only
(a CSV and YAML pair per series, `data_kind: measurement`, `readout:
after_cure`, `digitized_by: direct measurement`). This gives the posterior for
this film.

**Step 4: predictions, written down before Step 5.** From the Step 3 posterior
the planning script (to be written: `experiments/plan_recording.py`, see
section 8) produces, and commits:

- (a) **Cross-K prediction.** dn1 against dose at K2 for the Step 5a doses,
  with a 95% band.
- (b) **Design pairs.** For each target t in {low, mid, high} at K1 and K2:
  - The **model design (MIL)** is the (E0, V) the calibrated model says gives
    dn1 = t.
  - The **linear design (blind)** is the (E0, V = 1) that a linear dose
    response gives. Its slope is the initial slope of the Step 1 data at
    K1, the calibration a laboratory makes when it treats the film as linear.
  - The **lookup design** is visibility 1 and the dose read straight off the
    measured K1 calibration curve, with no model. At K1 it should tie with
    MIL (it is the data). At K2 only the model knows how the response
    changes with K, so this comparison asks whether the model adds anything
    over the lab's own curve.
  - "Low" sits where the dose response is still linear, so the two designs
    should agree there: that pair is the control. "Mid" and "high" sit where
    the model predicts saturation and diffusion bend the response.
  - All targets stay below the first maximum of the efficiency curve, so dn1
    is single-valued in the measured efficiency.

**Step 5: test exposures.** (a) The K2 dose series of 4(a). (b) Every design
pair of 4(b), each exposure made twice. Run the order in random sequence,
interleaving MIL and linear designs, so drift does not favour one. Cure and
read as in Step 2.

**Exclusions.** A sample is excluded only for a reason logged before its
efficiency is measured: visible damage, delamination, a shutter fault, or
fringe drift seen during exposure. Each exclusion and its reason appears in
the paper.

## 5. Pre-registered analysis

- **dn1 from efficiency.** At K2 and K3 use Kogelnik's lossless unslanted
  transmission result at Bragg, eta = sin^2(pi dn1 T / (lambda cos theta_B)).
  At K1 measure orders -2 to +2 at normal incidence and use the multi-order
  beam-propagation readout (`experiments/thin_grating_readout.py`).
- **Measurement uncertainty.** Repeat every efficiency reading 3 times. The
  between-replicate spread of the twice-made exposures is the measurement
  error used below.
- **Prediction (a).** For each K2 point, is the measurement inside the 95%
  band (band widened by the measurement error)? Also report the median
  relative error.
- **Design pairs (b).** For each pair, compute the miss of each design,
  |dn1_measured - t| / t. MIL "wins" the pair if its miss is smaller.

## 6. Pass and fail, fixed in advance

**Primary endpoint: the design pairs at the mid and high targets.** There are
2 K x 2 targets x 2 replicates = 8 pairs.

- **Supports the model-based design:** MIL wins at least 7 of 8 (one-sided
  sign test p = 0.035).
- **Counts against it:** MIL wins 4 or fewer of 8, *or* MIL's median miss is
  larger than the linear design's.
- **Inconclusive:** anything else (5 or 6 of 8). It is reported as
  inconclusive, not rounded up.

**Control: the low-target pairs (4 pairs).** The two designs should miss by
about the same amount. A large win for either side at the low target means
the comparison is biased, and the primary result is reported with that
caveat.

**Secondary endpoint: cross-K prediction (a).**

- **Supports transfer across K:** at least 75% of K2 points fall inside the
  band, and the median relative error is within plus or minus 20%.
- **Counts against it:** fewer than 50% inside, or a median relative error
  beyond plus or minus 40%.
- **Inconclusive:** anything in between.

**Secondary endpoint: MIL against the lookup design at K2** (3 targets x 2
replicates = 6 pairs). Supports the model adding information if MIL wins all
6 (one-sided sign test p = 0.016). Against if MIL wins 3 or fewer. Otherwise
inconclusive. At K1 the comparison is reported without a verdict (a tie is
expected).

**Power check (before the tag).** `plan_recording.py` flags every non-control
target where the predicted misses of MIL and the linear design differ by less
than twice the expected measurement error. A flagged target is moved before
the tag, not after.

**Reciprocity (Step 1, second intensity).** Report the measured dn1 ratio at
equal dose against the gamma = 1 and fitted-gamma predictions. No pass or fail
threshold applies; it is an input to WP3.

Whatever the outcome, the paper reports it in the abstract or the main text
with the same prominence it would give a success. A result against the model
is still a result.

**[FIX BEFORE EXPOSURE]** Review these thresholds once the WP1 posterior and a
test strip show the real noise level. After the tag they are frozen.

## 7. Data handling

Raw readings (power meter values, angles, timestamps, sample codes, room
temperature) go into `data/recording/raw/` as CSV, unedited. A script, not a
hand edit, turns them into `data/literature/`-style CSV and YAML pairs for
the fitter, under the name prefix `tripathi2027_` (one per series). Photos of
the setup and of each sample go into the supplement. The lab notebook is
scanned.

## 8. Code

Written and tested on a synthetic film (`tests/test_recording.py`, 13 Dec 2026):

- `experiments/plan_recording.py` reads the Step 3 fit and the plan
  (`data/recording/plan_example.yaml` is the template) and writes the Step 4
  predictions to `results_recording_plan.json`: the cross-K band, and for each
  target the MIL and linear designs with their predicted dn1 and misses. It
  refuses a target beyond the first efficiency maximum, flags a control
  target that is not a control, and refuses to overwrite the plan once it is
  committed. MIL is chosen by the posterior-median miss over the plan's
  (dose, visibility) grid, so it is a robust design, not a best-fit one.
- `experiments/analyze_recording.py` applies sections 5 and 6 to
  `data/recording/sample_key.csv` and `readings.csv` and writes
  `results_recording.json`, including a `macros` block for `numbers.tex`
  (wiring into `make_numbers_tex.py` is WP6). Ties count against MIL. An
  exclusion switches the primary rule to a one-sided sign test and is written
  into the result as a deviation.

- `experiments/thin_grating_readout.py` (14 Dec 2026): dn1 from the order
  efficiencies of a thin or intermediate grating via the BPM readout,
  checked against the Raman-Nath Bessel limit. `analyze_recording.py` uses it
  when `readings.csv` has `eta_m2 .. eta_p2` columns, and still refuses a
  Bragg `eta` where Klein-Cook Q < 10.
- The lookup design and the power check (sections 4 and 6).

## 9. Tier B (only with a projection setup)

Write the paper's binary bar target at K = 1.96 rad/um (and 1.31 if the
optics resolve it), at Bc = 2, 4 and 8, by projecting the MIL exposure and
the BSGD exposure from the paper's pipeline (recomputed for this film's
wavelength, thickness and calibration) through a DMD or SLM and a reduction
objective. Read out diffraction efficiency per order and, if a microscope
with phase contrast or a profilometer is available, the index or relief
profile. Pass and fail rules follow section 6 with PSNR_si in place of the
dn1 miss. A full Tier B design gets its own amendment before any exposure.

## Amendments

(none yet)
