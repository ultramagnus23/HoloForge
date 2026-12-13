# data/recording: WP5 physical recording

Protocol: `docs/recording_protocol.md`. Nothing in this folder exists until a
lab session happens; only the templates below are committed now.

| Path | Written when | By |
|---|---|---|
| `plan.yaml` (from `plan_example.yaml`) | after the Step 1 test strip, before the tag | hand |
| `series/<name>.csv` + `.yaml` | after Step 2 (calibration readout) | script from `raw/` |
| `raw/` | during the session, unedited | power-meter logs, angles, timestamps |
| `sample_key.csv` | when samples are coded, before any readout | hand |
| `readings.csv` | Step 5 readout, by someone blind to the key | hand or logger |

Calibration series use the `data/literature/` YAML schema with
`data_kind: measurement`, `readout: after_cure`,
`digitized_by: direct measurement`, `intensity_definition: total`,
`dose_definition: total`.

Order of commands:

1. `python experiments/fit_multidataset.py --data-dir data/recording/series --medium <config> --out results_recording_calibration.json`
2. `python experiments/plan_recording.py --fit results_recording_calibration.json --plan data/recording/plan.yaml`
3. Commit `results_recording_plan.json`, `plan.yaml` and the protocol; `git tag wp5-preregistered`.
4. Test exposures, cure, blind readout.
5. `python experiments/analyze_recording.py`

`sample_key.csv` columns: `sample_code, kind (design|crossk|reciprocity),
K_rad_per_um, target_label, design (mil|linear|lookup), replicate, dose_mJ_cm2,
intensity_total_mW_cm2, excluded (0|1), exclusion_reason`.
`readings.csv` columns: `sample_code, reading` plus one of `dn1`; the order
efficiencies `eta_m2, eta_m1, eta_0, eta_p1, eta_p2` at normal incidence (thin
gratings, any Q); or a Bragg-matched `eta` (only where Klein-Cook Q >= 10).
`design` in `sample_key.csv` is `mil`, `linear` or `lookup`.
