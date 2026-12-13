# Revision v3: risk register and completed scenario

Written 14 Dec 2026, before any WP0 data exists. Every risk known at that
date is listed with its counter, what already exists, and what is left. The
second half walks the revision to the end under each outcome, so every
branch already has a planned paper. Revisit this file after each work
package and update the "state" column; do not delete a risk once it is
listed, mark it closed.

Code referred to below is on branch `revision-v3`.

## Part 1. Risks and counters

| # | Risk | Counter | State |
|---|---|---|---|
| R1 | **The headline uses transport parameters outside the paper's own cited ranges** (sigma 0.08 um against a cited 0.01-0.04 um; D0 0.1 um^2/s, 10x the cited AA/PVA value). A referee can call the gain an artefact of unrealistic parameters. | (a) **Evidence already in the paper:** the mechanism ablation (manuscript Table `tab:mechanism`, Bc = 2) removes each transport term entirely. At K = 1.31 the gain is 4.41 dB (full), 4.93 (D0 = 0), 4.47 (sigma = 0); at K = 3.93 it is 0.90, 1.14, 0.82. Published values lie between zero and nominal, so the gain is bracketed at those K. (b) **Direct test:** new tier `L1` re-runs the three headline cells with published transport (Bayfol: D0 0.025, sigma 0.0092; AA/PVA: D0 0.01, sigma 0.062), both arms re-optimized, with GPC and SAT as stronger baselines. Summary: `analysis/literature_transport.py`. (c) **Final:** WP4 runs on the WP1 posterior, and the abstract's headline sentence comes from that distribution. (d) **Manuscript:** Table 1's sigma range is re-checked against the cited source in WP6; Gleeson 2011's 61 nm for AA/PVA already lies outside it. | (a) done; (b) code done, **GPU run not started** (about 3.5 h on the laptop); (c) waits on WP1; (d) WP6 |
| R2 | **A two-beam recording cannot test the headline cells.** It writes only sinusoids, so only Bc = 2, and not the bar target. | Tier A is framed as a test of the mechanism, not of the headline numbers, and the paper says so. Tier A gains a second baseline (below, R12). Tier B (DMD or SLM projection) is specified for the case where such a setup exists. | Done (protocol and scripts); lab not found |
| R3 | **sigma cannot be identified for Bayfol-type film from transmission gratings** (it moves dn1 by at most about 1.5% up to 3000 lines/mm). | (a) Reported as a finding by the identifiability report, not hidden. (b) `fit_multidataset.py --hold-published` holds D0 and sigma at the published values for such a medium, and both fits are reported. (c) It does not threaten the claim: the paper's sensitivity analysis gives sigma the smallest effect (0.06 dB span over +-50%, the only coefficient whose interval includes zero), and sigma = 0 keeps the gain (R1a). | Done |
| R4 | **The held-out prediction across spatial frequency (WP2) may fail.** | (a) The rule is fixed before data: tag `wp2-preregistered` freezes the WP1-WP3 code. (b) The response letter already has both branches. If the prediction fails, the design claims are restricted to the K range where it holds, and the failure is reported as a limit of the model. (c) A failure at high K matters least: the design gain is concentrated at K <= 2.6 rad/um, and the model's high-K behaviour is what the gain already discounts. | Done; tag at this commit |
| R5 | **The Gleeson Table 6/8 n1 column may itself be a fit output.** If so, WP2 has no measured test data and the editor's point 3 returns. | (a) `n1_provenance` blocks the table until checked. (b) **Fallback fixed before data:** WP2 then runs across Zanutta's three frequencies (calibrate at 1400 lines/mm, predict 600 and 1000) in `predict_cross_k.py`'s `across_series_fallback` mode. | Done |
| R6 | **Two formulations fitted as one medium.** Gleeson 2011's BMS material, Zanutta 2016's Bayfol HX and Bruder 2017 all map to `bayfol_hx_405nm.yaml`; a joint fit would force one parameter set on different materials. | Every template now carries a `fit_group` per paper and material (`gleeson2011_bms`, `zanutta2016_bayfol_hx`, ...). The fitter fits each group separately and refuses a group that mixes configs. Cross-group agreement becomes a result, not an assumption. | Done |
| R7 | **WP1's parameters are in physical units, the design twin's are not.** Copying a fitted kappa into a twin config would be a silent units error in WP4. | `experiments/posterior_to_twin.py` converts at a stated operating dose (kappa x I0^gamma, k_bleach x I0, I0 = E0 / 10 s), tested to round-off against the integrator. WP4 must use it and state the operating dose. | Done |
| R8 | **gamma = 1 may be rejected by Zanutta (WP3).** Every downstream number then changes. | WP4 takes gamma from the posterior like every other parameter, so the headline is recomputed, not patched. The response letter has both branches. | Planned (WP4) |
| R9 | **The 312 lines/mm calibration grating is thin** (Klein-Cook Q about 3.5 to 4), so Kogelnik's formula gives a wrong dn1. | `experiments/thin_grating_readout.py` extracts dn1 from the measured orders with the paper's own BPM readout (checked against the Raman-Nath Bessel limit to 5e-5). `analyze_recording.py` uses it when order columns are given and refuses Kogelnik below Q = 10. | Done |
| R10 | **The lab experiment may be underpowered.** If the two designs' predicted misses differ by less than the measurement error, a null result means nothing. | `plan_recording.py` flags, before the tag, every non-control target where the predicted difference is under twice the expected measurement error (plan field `expected_measurement_error_rel`). | Done |
| R11 | **The error bars are too narrow** (points treated as independent). | Whole-series systematics in the bootstrap (intensity per paper, axis scale per figure); `--sys-intensity 0 --sys-yscale 0` reproduces the narrow version for comparison. The y-scale term is set from the measured Fig. 5 against Table agreement. | Done |
| R12 | **The baselines may be called straw men.** No lab designs a linear exposure. | Simulation: the paper already compares GPC (fitted saturating map) and SAT (calibrated pointwise model); L1 includes both. Lab: Tier A adds an **empirical lookup** design (dose read straight off the measured calibration curve, no model), a secondary pre-registered comparison at K2, where only the model knows how the response changes with K. | Done |
| R13 | **Literature data mis-read**: per-beam vs total intensity or dose, cured vs real-time readout, axis multipliers. | Required YAML fields (`intensity_definition`, `dose_definition`, `readout`, `y_multiplier`) block a file until set. The after-cure readout is modelled where it applies. | Done |
| R14 | **Schedule: WP0 is about two days late.** | Fast path in `WP0_CHECKLIST.md`: 9 exports (Gleeson Figs. 3 and 4, Zanutta Fig. 4) clear the gate and allow WP1, WP3 and WP2 (fallback mode). The tables follow. | Waiting on the author |
| R15 | **The response letter quotes the editor.** Only a paraphrase is on file. | `[[QUOTE n]]` markers; paste from the decision email. | Waiting on the author |
| R16 | **No lab, no WP5.** | The "WP5 not done" branch of the response letter states plainly that there is no own recording, and ships the pre-registered protocol so anyone can run it. Optics Continuum judges rigour, not impact, so this branch is still submittable. | Branch written; lab enquiries ongoing |
| R17 | **The physics additions look like tuning** (after-cure readout). | No free parameter added (dark time defaults to "until uniform"), used only where the source says the sample was cured, checked against the recorder to 1e-10, logged in the CHANGELOG, and disclosed in the response letter. | Done |

### Risks accepted, not countered

- **One physical medium in WP5.** A second film would double the lab time. The
  paper states it.
- **Literature data are other people's measurements.** Only WP5 removes this.
  The editor's point 1 is answered by provenance and checks, not by owning the
  data.
- **The twin is 1D, scalar and normal-incidence.** Unchanged from the Applied
  Optics version, where the RCWA check (median error 0.001) bounds it.

## Part 2. The completed scenario

### Order of work, with the decision at each step

1. **Now (no data needed):** run L1 on the laptop GPU (about 3.5 h); run
   `python analysis/literature_transport.py`.
   - If the gain is positive at all six cells: R1 is answered before WP4. The
     abstract keeps its form and WP4 supplies the interval.
   - If it shrinks: the abstract reports the published-transport number next
     to the nominal one, and the gain is attributed to saturation (already
     the mechanism section's conclusion).
   - If it vanishes at some cell: that cell is dropped from the headline and
     listed in "What the new evidence does not support".
2. **WP0 fast path** (author, roughly 1 to 2 h): 9 exports. Gate passes.
3. **WP1 and WP3** (CPU, same day): per-group fits with systematics, the
   identifiability report, and the gamma test.
4. **WP2** (CPU): Gleeson mode if the tables are measured, else fallback mode.
   Its outcome sets the K range of the design claims.
5. **WP4-lite** (laptop GPU, about 48 h): the headline cells over about 20
   posterior draws per fit group, converted with `posterior_to_twin.py`.
   Output: median gain, interval, and the fraction of draws where MIL beats
   BSGD. Full scale in January on the makerspace GPUs.
6. **WP6 pass 1** (by 20 Dec): manuscript and response letter on the pass-1
   numbers, every WP4 number marked as a reduced-draw estimate.
7. **20 Dec decision:** transfer now if WP2 holds; otherwise wait for pass 2.
8. **January:** full WP4, WP5 if a lab slot exists, rebuild, transfer.

### What the paper says in each outcome

| Outcome | Abstract | Section 5 (validation) | Response letter |
|---|---|---|---|
| **Best:** L1 keeps the gain, WP2 holds, gamma = 1 holds, WP5 supports | "A model calibrated on N measured series from two papers and tested at spatial frequencies it never saw predicts a gain of X dB (95% interval) ... a pre-registered recording agrees." | Multi-dataset fit, held-out prediction, reciprocity, recording | All four points answered with new evidence |
| **Expected:** L1 keeps most of the gain, WP2 holds over part of the K range, sigma not identifiable for Bayfol, no lab yet | Gain stated over the posterior, restricted to the validated K range; "validated against published measurements". | Same, with the failed K range and the unidentifiable sigma reported as results | Points 1 to 3 answered; point 4 honestly open, with the pre-registered protocol |
| **Adverse:** L1 or WP4 shrinks the gain to near zero, or WP2 fails broadly | The paper becomes a calibrated negative result: when material-aware design pays (strong saturation, low K, accurate dn_max) and when it does not. That remains a technically rigorous contribution, which is what Optics Continuum judges. | Validation with its failures in front | Every point answered; the claim narrowed to what survives |
| **WP5 against** | The recording result goes in the abstract with the same weight a success would have had. | Recording section reports the pre-registered verdict | Point 4: "we tested it; it did not hold in the two-beam regime, here is why" |

No branch leaves the paper without a submittable form. The best branch needs
a lab; the others do not.

## Part 3. What only the author can do

1. WP0 fast path (9 exports), then the tables and the YAML text lookups.
2. Paste the editor's sentences into `paper/response_to_editor.md`.
3. Find a lab slot for WP5 (Ashoka physics, the makerspace, Prof. Banerjee).
4. Approve the L1 GPU run (about 3.5 h on the laptop, sleep disabled).
5. Approve the 20 Dec transfer decision.
