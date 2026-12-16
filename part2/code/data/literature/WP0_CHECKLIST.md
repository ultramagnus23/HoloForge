# WP0 checklist: one pass, figure by figure

**Short version: `ONE_SITTING.md`** (16 Dec 2026: Tables 6 and 8 are typed in,
most YAML fields are filled; what is left is listed there).

Start the helper once and leave it running:

```powershell
cd part2/code; python scripts/wp0.py
```

Then for each row below: digitize in WebPlotDigitizer (<https://apps.automeris.io/wpd/>),
export **one dataset** as CSV, and save it as `data/literature/inbox/<file>.csv`
using the exact name in the table. Within about 2 s the helper writes the
repository CSV, copies the prefilled YAML next to it, validates both and
prints anything left to do. Edit `data/literature/<file>.yaml` to clear any
`TODO` (saving re-validates). Every time the set of valid series changes it
runs a quick WP1 to WP3 preview into `results/wp0_preview/`.

`python scripts/wp0.py check` prints the same status once; when the gate
passes, `python scripts/wp0.py run --final` (or `python runner/holorun.py
fits`) writes the canonical results.

Ground rule: only WPD exports and numbers typed from a published table go in
the inbox. Never estimate a point by eye.

## Fast path: the 9 exports that clear the gate

The gate (6 measured series, 3 spatial frequencies, 2 media) does not need
the Gleeson tables, Fig. 5 or the Bruder/Hsieh redos. Do these first:

1. Gleeson Fig. 3, AA/PVA, three intensities (3 exports)
2. Gleeson Fig. 4, BMS, three intensities (3 exports)
3. Zanutta Fig. 4, 600, 1000 and 1400 lines/mm (3 exports)

That is 9 measured series at K = 3.77, 6.28, 8.80 and 8.97, in three fit
groups. WP1 and WP3 can run on it at once, and WP2 runs in its fallback mode
(calibrate Zanutta at 1400 lines/mm, predict 600 and 1000) even if the Gleeson
table column turns out to be a fit output. Then Tables 6 and 8 (which switch
WP2 to the Gleeson test), then Fig. 5, then the Bruder/Hsieh redos.

## What is and is not verified below

Optica's site served a bot check to automated fetches on 12 Dec 2026, so the
Gleeson and Zanutta details below are the ones already verified from the full
text for `DIGITIZE_TODO.md` (figure numbers, conditions, symbols, series). **Axis
ranges, axis scale factors and the Fig. 5 / Zanutta geometry were not
re-checked**, so those are left as `TODO` in the YAMLs, and the helper will not
accept a file until you fill them from the PDF. The Bruder and Hsieh axis ranges
are read from the figure images in `source_figures/` (tick labels only).

Four fields are `TODO` in almost every YAML and are quick to settle from
the text, once per paper:

- `intensity_definition` (`total` or `per_arm`): is the quoted intensity the
  two beams together or one beam? It changes the fitted kappa by 2x.
- `dose_definition` (Bruder, Zanutta): the same question for the dose.
- `readout` (Bruder, Zanutta, Gleeson tables and Fig. 5): `real_time` if dn
  was monitored during exposure, `after_cure` if it was read off a sample
  after the UV fixing step. If the text gives the delay before the cure, add
  `dark_time_s`. The Gleeson growth curves and Hsieh are already `real_time`.
- `n1_provenance` (Gleeson Tables 6, 8 and Fig. 5): is the saturated n1
  measured, or a parameter of the authors' own NPDD fit? If it is a fit
  output, set `data_kind: model_output` and it becomes a comparison only.

Per-figure WPD settings: 2D (X-Y) plot; calibrate X on the two outermost
labelled ticks and Y likewise; tick "Log Scale" where noted.

## Gleeson et al. 2011, Opt. Express 19, 26325 (open access)

Gleeson, Sheridan, Bruder, Roelle, Berneth, Weiser, Faecke, DOI
`10.1364/OE.19.026325`. SF 1428 lines/mm is K = 8.97 rad/um.

| Do | Source | Series (symbol) | Save as `inbox/...csv` | x (units) | y | YAML TODOs |
| --- | --- | --- | --- | --- | --- | --- |
| [ ] | Fig. 3, AA/PVA | I0 = 1 mW/cm2 (red triangles) | `gleeson2011_growth_dn_K8.97_aapva_I1` | exposure time (s) | n1 | `y_multiplier` |
| [ ] | Fig. 3 | I0 = 4 mW/cm2 (green squares) | `gleeson2011_growth_dn_K8.97_aapva_I4` | exposure time (s) | n1 | `y_multiplier` |
| [ ] | Fig. 3 | I0 = 8 mW/cm2 (blue circles) | `gleeson2011_growth_dn_K8.97_aapva_I8` | exposure time (s) | n1 | `y_multiplier` |
| [ ] | Fig. 4, BMS | I0 = 1 mW/cm2 (red triangles) | `gleeson2011_growth_dn_K8.97_bms_I1` | exposure time (s) | n1 | `y_multiplier` |
| [ ] | Fig. 4 | I0 = 4 mW/cm2 (green squares) | `gleeson2011_growth_dn_K8.97_bms_I4` | exposure time (s) | n1 | `y_multiplier` |
| [ ] | Fig. 4 | I0 = 8 mW/cm2 (blue circles) | `gleeson2011_growth_dn_K8.97_bms_I8` | exposure time (s) | n1 | `y_multiplier` |
| [x] | Table 6, col. 1 [bracketed] | AA/PVA saturated n1 per SF | `gleeson2011_satn1_sf_aapva_table6` | SF (lines/mm) | n1 | `geometry` |
| [x] | Table 8, col. 1 [bracketed] | BMS saturated n1 per SF | `gleeson2011_satn1_sf_bms_table8` | SF (lines/mm) | n1 | `geometry` |
| [ ] | Fig. 5 | AA/PVA (red squares) | `gleeson2011_satn1_sf_aapva_fig5` | SF (lines/mm), 500 to 3000 | saturated n1 | `geometry`, `y_multiplier` |
| [ ] | Fig. 5 | BMS (blue dots) | `gleeson2011_satn1_sf_bms_fig5` | SF (lines/mm), 500 to 3000 | saturated n1 | `geometry`, `y_multiplier` |

Notes:
- Digitize only the **measured symbols** in Figs. 3 and 4, not the NPDD fit
  lines drawn through them.
- Tables 6 and 8: type one `SF,n1` line per row into the inbox file (n1 as
  printed; if the column header carries a scale factor, put it in
  `y_multiplier`). The tables are what gets fitted; Fig. 5 is checked against
  them, and the helper prints the median difference, which is a measured
  digitizing error you can quote.
- Section 4.2.2 cites "Table 6" for a BMS value that sits in Table 8; go by
  the table captions.
- **Geometry** (settled 16 Dec 2026): the paper states "All the results
  reported in this paper are for unslanted volume transmission type
  gratings", so every Gleeson YAML is `transmission_unslanted`.
- While you have the paper open: transcribe the `Dm0` per SF and the non-local
  response (length or variance, check which) from Tables 6 and 8 into
  `published_parameters.yaml` (the TODO comments there say where). Note whether
  1, 4, 8 mW/cm2 is total or per beam in the growth-curve YAML `notes`.

## Zanutta et al. 2016, Opt. Mater. Express 6, 252 (open access)

Zanutta, Orselli, Faecke, Bianco, DOI `10.1364/OME.6.000252`. Bayfol HX (RGB),
16 um, total dose held at 42 mJ/cm2. x is the mean intensity of **one writing
arm**, 0.143 to 21.5 mW/cm2 (the YAML has `intensity_definition: per_arm`).

| Do | Source | Series | Save as `inbox/...csv` | x (units) | y | YAML TODOs |
| --- | --- | --- | --- | --- | --- | --- |
| [ ] | Fig. 4 | 600 lines/mm | `zanutta2016_dn_intensity_K3.77_600lpmm` | intensity per arm (mW/cm2) | Dn | `geometry`, `y_multiplier` |
| [ ] | Fig. 4 | 1000 lines/mm | `zanutta2016_dn_intensity_K6.28_1000lpmm` | intensity per arm (mW/cm2) | Dn | `geometry`, `y_multiplier` |
| [ ] | Fig. 4 | 1400 lines/mm | `zanutta2016_dn_intensity_K8.80_1400lpmm` | intensity per arm (mW/cm2) | Dn | `geometry`, `y_multiplier` |

If the x axis spans 0.143 to 21.5 on a log scale, tick "Log Scale" for X in
WPD. Set `dose_definition` to `total` or `per_arm` from the text; the code
converts, so leave `dose_mJ_per_cm2` at the stated 42.

## Redo the three AI-read files (source images in `source_figures/`)

Saving these into the inbox moves the old AI-read CSV to `superseded/`
automatically, so the change in every downstream number can be shown.

| Do | Image | Series (symbol) | Save as `inbox/...csv` | X calibration | Y calibration | YAML TODOs |
| --- | --- | --- | --- | --- | --- | --- |
| [ ] | `bruder2017_fig3.png` | Exp., red open squares, 19.2 mW/cm2 | `bruder2017_growth_dn_K8.98_exp` | **log**, ticks 0.1 and 100 (E_ave, mJ/cm2) | linear, 0.000 and 0.030 | none |
| [ ] | `bruder2017_fig3.png` | Simul., grey filled circles, 16.7 mW/cm2 | `bruder2017_growth_dn_K8.98_sim` | same | same | none (model output: comparison only) |
| [ ] | `hsieh2022_fig2.jpg`, **panel (b) only** | the red curve | `hsieh2022_growth_dn_K24.94` | linear, 0 and 2000 (s) | linear, 0.0 and 6.0x10^-4 | `geometry`, `exposure_intensity_mW_per_cm2` (from the paper) |

Hsieh (b) is a continuous model curve: use WPD's "X Step w/ Interpolation"
(for example every 100 s) rather than clicking. Ignore panel (a) and the
dotted vertical line in Bruder Fig. 3.

## Gate (from the revision brief)

At least 6 measured series over at least 3 spatial frequencies and 2 media,
each with a valid YAML, and `pytest tests/test_fit_literature_curves.py`
green. The helper prints the first three counts on every change. Figs. 3 and
4 plus Tables 6 and 8 alone meet it.
