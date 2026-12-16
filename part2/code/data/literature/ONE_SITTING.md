# Digitizing in one sitting (JOSA B revision)

This is the short version of `WP0_CHECKLIST.md`: what is left, in order, with
the exact file names. Everything not listed here is already done.

**Already done for you (16 Dec 2026):** Gleeson et al. 2011 Tables 6 and 8
are typed in from the paper's own text (`gleeson2011_satn1_sf_aapva_table6`,
`gleeson2011_satn1_sf_bms_table8`), the transport values from the same tables
are in `published_parameters.yaml`, and the geometry, thickness and readout of
every Gleeson file and the geometry, dose and thickness of the Zanutta files
are filled from the papers (quotes in each YAML's `notes`).

Ground rule, unchanged: only WebPlotDigitizer exports and numbers typed from a
published table go in. Never a point estimated by eye.

## Before you start

1. Open the two PDFs:
   - Gleeson et al., Opt. Express 19, 26325 (2011), DOI 10.1364/OE.19.026325
     (open access; the author copy is MURAL eprint 3598 at Maynooth).
   - Zanutta et al., Opt. Mater. Express 6, 252 (2016), DOI
     10.1364/OME.6.000252 (open access; author copy at INAF Open Access,
     handle 20.500.12386/25213).
2. In `part2/code`, start the helper and leave it running:
   `python scripts/wp0.py`
3. Open WebPlotDigitizer: <https://apps.automeris.io/wpd/>. For every figure:
   2D (X-Y) plot, calibrate X on the two outermost labelled ticks and Y the
   same way, tick "Log Scale" if the axis is logarithmic, then export **one
   dataset per file** as CSV into `data/literature/inbox/` with the name below.

## Step 1. Three checks that need your eyes (before any export)

| What | Where | Then run (from `part2/code`) |
| --- | --- | --- |
| Do the six rows of `gleeson2011_satn1_sf_aapva_table6.csv` match Table 6, and the six of `..._bms_table8.csv` match Table 8? (SF and the bracketed n1 column, n1 as printed x10^-3) | Gleeson Tables 6 and 8 | `python scripts/set_field.py "gleeson2011_satn1_sf_*_table*" verified_by "<your initials>"` |
| Is Gleeson's exposure intensity I0 (1, 4, 8 mW/cm2) both beams together or one beam? We read the full text twice: it is not stated. It does say the fringe visibility was V = 1, so the two beams were equal and one beam is half the total. Check the figures and any setup sketch. | Gleeson Section 4.2, Fig. 2 | `python scripts/set_field.py "gleeson2011_*" intensity_definition total` (or `per_arm`) |
| Does Zanutta Fig. 4 show dn during writing or after the 30 min halogen post-exposure? | Zanutta Section 3 and the Fig. 4 text | `python scripts/set_field.py "zanutta2016_*" readout real_time` (or `after_cure`) |

The intensity question changes the fitted kappa by a factor of 2, so it is
the one to get right. If you also find nothing, the choice is yours: write
"not stated in the paper; <your choice> assumed" in the YAML `notes`, and the
paper's systematic intensity term (10%) does not cover it, so say so in the
data section.

## Step 2. The exports

Digitize the **measured symbols only**, never the fit lines drawn through them.

| # | Figure | Series | Save as `inbox/<name>.csv` | x | y |
| --- | --- | --- | --- | --- | --- |
| 1 | Gleeson Fig. 3 (AA/PVA) | I0 = 1 mW/cm2, red triangles | `gleeson2011_growth_dn_K8.97_aapva_I1` | exposure time (s) | n1 |
| 2 | Gleeson Fig. 3 | I0 = 4 mW/cm2, green squares | `gleeson2011_growth_dn_K8.97_aapva_I4` | exposure time (s) | n1 |
| 3 | Gleeson Fig. 3 | I0 = 8 mW/cm2, blue circles | `gleeson2011_growth_dn_K8.97_aapva_I8` | exposure time (s) | n1 |
| 4 | Gleeson Fig. 4 (BMS) | I0 = 1 mW/cm2, red triangles | `gleeson2011_growth_dn_K8.97_bms_I1` | exposure time (s) | n1 |
| 5 | Gleeson Fig. 4 | I0 = 4 mW/cm2, green squares | `gleeson2011_growth_dn_K8.97_bms_I4` | exposure time (s) | n1 |
| 6 | Gleeson Fig. 4 | I0 = 8 mW/cm2, blue circles | `gleeson2011_growth_dn_K8.97_bms_I8` | exposure time (s) | n1 |
| 7 | Zanutta Fig. 4 | 600 lines/mm | `zanutta2016_dn_intensity_K3.77_600lpmm` | intensity of one arm (mW/cm2) | dn |
| 8 | Zanutta Fig. 4 | 1000 lines/mm | `zanutta2016_dn_intensity_K6.28_1000lpmm` | intensity of one arm (mW/cm2) | dn |
| 9 | Zanutta Fig. 4 | 1400 lines/mm | `zanutta2016_dn_intensity_K8.80_1400lpmm` | intensity of one arm (mW/cm2) | dn |
| 10 | Gleeson Fig. 5 | AA/PVA, red squares | `gleeson2011_satn1_sf_aapva_fig5` | SF (lines/mm) | saturated n1 |
| 11 | Gleeson Fig. 5 | BMS, blue dots | `gleeson2011_satn1_sf_bms_fig5` | SF (lines/mm) | saturated n1 |
| 12 | `source_figures/bruder2017_fig3.png` | Exp., red open squares | `bruder2017_growth_dn_K8.98_exp` | **log** E_ave (mJ/cm2), ticks 0.1 and 100 | dn1, ticks 0.000 and 0.030 |
| 13 | same image | Simul., grey filled circles | `bruder2017_growth_dn_K8.98_sim` | same | same |
| 14 | `source_figures/hsieh2022_fig2.jpg`, panel (b) only | red curve | `hsieh2022_growth_dn_K24.94` | time (s), ticks 0 and 2000 | dn, ticks 0.0 and 6.0x10^-4 |

Rows 1 to 9 are the ones that matter most: with the two tables they clear the
gate (6 measured series, 3 spatial frequencies, 2 media), run the spatial
frequency test in its intended mode, and run the reciprocity test. Rows 10 and
11 give the paper its measured digitizing error (Fig. 5 is compared with the
tables). Rows 12 to 14 replace the three old files read by an AI, which the
fit already refuses to use. For row 14 use WPD's "X Step w/ Interpolation"
(for example every 100 s), since panel (b) is a continuous curve.

## Step 3. The y scale of each figure

Look at each y axis label once. If it reads "n1 (x10^-3)" or similar, the
numbers you exported are 1000 times too large, so:

    python scripts/set_field.py "gleeson2011_growth_*" y_multiplier 1.0e-3
    python scripts/set_field.py "gleeson2011_satn1_sf_*_fig5" y_multiplier 1.0e-3
    python scripts/set_field.py "zanutta2016_*" y_multiplier 1.0e-3

and `1.0` instead where the axis shows plain values. The helper flags a y
range that looks off by 1000.

## Step 4. What the helper still asks for

Bruder 2017 (rows 12-13): `intensity_definition`, `dose_definition` and
`readout`. We could not find them in the open text (PMC6418958); if the paper
does not say, write that in `notes` and pick the most literal reading.
Hsieh 2022 (row 14): `geometry` and `exposure_intensity_mW_per_cm2` from the
paper.

## Step 5. Done

`python scripts/wp0.py check` should end with `gate: ... -> PASSED` and every
row `[ok]`. Then, on the laptop with the GPU, from the repository folder:

    python runner/holorun.py paper

It checks the data again, runs the fits, the two design-run tiers (L1 and
P1), the summaries, fills every number of the paper, checks each claim
against its number (`part2/code/results/summary/claims_check.md`), draws
Fig. 5 and rebuilds the PDFs. It is safe to stop with Ctrl+C and rerun; work
already done is kept. Read the claims check before anything else: a FAIL line
names the sentence that the results no longer support.
