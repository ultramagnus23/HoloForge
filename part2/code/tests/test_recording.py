"""WP5 planning and analysis scripts, end to end on a synthetic film.

The synthetic film obeys the recording model with known parameters. The
calibration "measurements" are that model's dn1, the fit result is a small
posterior around the truth, and the test exposures are read off the same
model with 1% noise. Saturation bends the dose response, so a design through
the model should beat a linear design at the mid and high targets, and the
pre-registered rule must say so. The verdict logic is also checked directly
on constructed pairs, including the against and exclusion branches.
"""
import json
import math
import os
import sys

import numpy as np
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))

import analyze_recording as ar  # noqa: E402
import grating_kinetics as gk  # noqa: E402
import manifest as mf  # noqa: E402
import plan_recording as pr  # noqa: E402
import posterior_to_twin as ptt  # noqa: E402
import predict_cross_k as pck  # noqa: E402
import thin_grating_readout as tgr  # noqa: E402
import fit_multidataset as fm  # noqa: E402

TRUE = dict(kappa=0.05, dn_max=0.02, D0=0.01, sigma=0.04, k_bleach=0.01, gamma=1.0, alpha_D=1.0)
I = 4.0


def _plan_cfg(cal_dir):
    return dict(medium_config="bayfol_hx_405nm.yaml", calibration_dir=str(cal_dir),
                calibration_series="syn_cal_dn_K1.96", intensity_total_mW_cm2=I,
                readout="after_cure", dark_time_s=None, K1_rad_per_um=1.96, K2_rad_per_um=3.93,
                readout_wavelength_um=0.633, n0=1.5, thickness_um=10.0,
                K2_doses_mJ_cm2=[5, 20, 80], linear_fit_points=3, replicates=2,
                control_label="low", control_tolerance_rel=0.10,
                targets=dict(low=dict(fraction_of_max=0.1), mid=dict(fraction_of_max=0.5),
                             high=dict(fraction_of_max=0.8)),
                design_grid=dict(dose_min_mJ_cm2=1.0, dose_max_mJ_cm2=200.0, n_dose=12,
                                 visibilities=[0.6, 1.0]),
                reciprocity=dict(dose_mJ_cm2=40.0, intensities_total_mW_cm2=[1.0, 4.0]))


def _fit_json():
    rng = np.random.default_rng(0)
    free = ["kappa", "dn_max"]
    theta = np.log([TRUE[n] for n in free])
    draws = theta + rng.normal(0.0, 0.03, (10, 2))
    fixed = {k: v for k, v in TRUE.items() if k not in free}
    return {"media": {"bayfol_hx_405nm.yaml": dict(params=dict(TRUE), fixed=fixed, free=free,
                                                   bootstrap=dict(log_draws=draws.tolist()))}}


def _write_calibration(d):
    doses = [1, 2, 4, 10, 25, 60, 150]
    y = pr.dn1_at([TRUE], [(1.96, float(x), 1.0) for x in doses], I, True, math.inf)[0]
    with open(os.path.join(d, "syn_cal_dn_K1.96.csv"), "w") as f:
        f.write("x,y,source_doi,figure_id,digitized_by,date\n")
        for x, v in zip(doses, y):
            f.write(f"{x},{v},none,cal,direct measurement,2027-01-10\n")
    meta = dict(source_doi="none (this work)", source_citation="synthetic", figure="Step 1",
                medium="synthetic", medium_config="bayfol_hx_405nm.yaml", observable="dn1",
                geometry="transmission_unslanted", x_quantity="dose", x_units="mJ/cm^2",
                y_quantity="index_modulation", y_units="dimensionless",
                digitized_by="direct measurement", digitized_date="2027-01-10",
                data_kind="measurement", K_rad_per_um=1.96, exposure_intensity_mW_per_cm2=I,
                intensity_definition="total", dose_definition="total", readout="after_cure")
    with open(os.path.join(d, "syn_cal_dn_K1.96.yaml"), "w") as f:
        yaml.safe_dump(meta, f)


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    d = tmp_path_factory.mktemp("cal")
    _write_calibration(str(d))
    return pr.make_plan(_fit_json(), _plan_cfg(d))


def test_plan_records_designs_predictions_and_checks(plan):
    assert len(plan["designs"]) == 6 and len(plan["cross_k"]) == 3
    for d in plan["designs"]:
        assert d["target_dn1"] < d["first_max_dn1"]
        assert d["linear"]["visibility"] == 1.0
        lo, hi = d["mil"]["predicted_band95"]
        assert lo <= hi
    high = [d for d in plan["designs"] if d["target_label"] == "high"]
    assert all(d["mil"]["predicted_rel_miss"] < d["linear"]["predicted_rel_miss"] for d in high)
    assert plan["reciprocity"]["gamma"] == 1.0
    assert 0 < plan["linear_calibration"]["slope_dn1_per_mJ_cm2"]
    for d in plan["designs"]:
        assert d["lookup"]["visibility"] == 1.0 and "discriminable_vs_linear" in d
    # at K1 the lookup reads the calibration data the model was built from
    k1_mid = next(d for d in plan["designs"] if d["K_rad_per_um"] == 1.96 and d["target_label"] == "mid")
    assert k1_mid["lookup"]["predicted_rel_miss"] < 0.05


def _write_measurements(d, plan, truth, noise=0.01, exclude=None):
    rng = np.random.default_rng(1)
    key, reads = [], []
    code = 0
    for dz in plan["designs"]:
        for design in ("mil", "linear", "lookup"):
            spec = dz[design]
            v = pr.dn1_at([truth], [(dz["K_rad_per_um"], spec["dose_mJ_cm2"], spec["visibility"])],
                          I, True, math.inf)[0, 0]
            for rep in (1, 2):
                code += 1
                c = f"S{code:03d}"
                ex = "1" if exclude and (dz["K_rad_per_um"], dz["target_label"], design, rep) == exclude else "0"
                key.append([c, "design", dz["K_rad_per_um"], dz["target_label"], design, rep,
                            spec["dose_mJ_cm2"], I, ex, "scratched before readout" if ex == "1" else ""])
                for r in (1, 2, 3):
                    reads.append([c, r, v * (1 + noise * rng.standard_normal())])
    for p in plan["cross_k"]:
        v = pr.dn1_at([truth], [(3.93, p["dose_mJ_cm2"], 1.0)], I, True, math.inf)[0, 0]
        code += 1
        c = f"S{code:03d}"
        key.append([c, "crossk", 3.93, "", "", 1, p["dose_mJ_cm2"], I, "0", ""])
        reads.append([c, 1, v * (1 + noise * rng.standard_normal())])
    hdr = "sample_code,kind,K_rad_per_um,target_label,design,replicate,dose_mJ_cm2,intensity_total_mW_cm2,excluded,exclusion_reason\n"
    with open(os.path.join(d, "sample_key.csv"), "w") as f:
        f.write(hdr + "".join(",".join(str(x) for x in r) + "\n" for r in key))
    with open(os.path.join(d, "readings.csv"), "w") as f:
        f.write("sample_code,reading,dn1\n" + "".join(",".join(str(x) for x in r) + "\n" for r in reads))


def test_analysis_supports_model_design_on_a_model_film(plan, tmp_path):
    _write_measurements(str(tmp_path), plan, TRUE)
    out = ar.analyze(plan, str(tmp_path))
    assert out["primary"]["n_pairs"] == 8 and out["primary"]["deviation"] is None
    assert out["primary"]["verdict"] == "supports"
    assert out["cross_k"]["verdict"] == "supports" and out["cross_k"]["frac_inside"] == 1.0
    assert out["relative_measurement_error"] < 0.05
    assert out["macros"]["RecMILWins"] == out["primary"]["mil_wins"]
    assert out["secondary_lookup"]["K2"]["n_pairs"] == 6
    assert out["secondary_lookup"]["K2"]["verdict"] in ("supports", "inconclusive", "against")


def test_exclusion_is_reported_and_switches_to_sign_test(plan, tmp_path):
    _write_measurements(str(tmp_path), plan, TRUE, exclude=(1.96, "mid", "mil", 2))
    out = ar.analyze(plan, str(tmp_path))
    assert out["primary"]["n_pairs"] == 7 and "sign test" in out["primary"]["deviation"]
    assert out["excluded"] == [dict(sample_code=out["excluded"][0]["sample_code"],
                                    reason="scratched before readout")]


def test_verdict_rules_on_constructed_pairs():
    def pairs(wins, n, mil=0.05, lin=0.10):
        return [dict(mil_wins=i < wins, miss_mil=mil if i < wins else lin * 1.1,
                     miss_linear=lin) for i in range(n)]
    assert ar.primary_verdict(pairs(8, 8))["verdict"] == "supports"
    assert ar.primary_verdict(pairs(7, 8))["verdict"] == "supports"
    assert ar.primary_verdict(pairs(6, 8))["verdict"] == "inconclusive"
    assert ar.primary_verdict(pairs(4, 8))["verdict"] == "against"
    # MIL wins 7 of 8, but its median miss is the larger (small wins, one large
    # loss on a different scale): the pre-registered rule says against
    bad = [dict(mil_wins=True, miss_mil=0.50, miss_linear=0.51)] * 4 + \
          [dict(mil_wins=True, miss_mil=0.01, miss_linear=0.02)] * 3 + \
          [dict(mil_wins=False, miss_mil=0.60, miss_linear=0.001)]
    v = ar.primary_verdict(bad)
    assert v["mil_wins"] == 7 and v["median_miss_mil"] > v["median_miss_linear"]
    assert v["verdict"] == "against"
    assert abs(ar.sign_test_p(7, 8) - 9 / 256) < 1e-12
    assert ar.control_check([dict(mil_wins=True, miss_mil=0.1, miss_linear=0.2)] * 4)["biased"]


def test_kogelnik_round_trip_and_thin_grating_refused():
    plan = dict(readout_wavelength_um=0.633, n0=1.5, thickness_um=16.0)
    K = 8.98
    s = 0.633 * K / (4 * math.pi * 1.5)
    dn1 = 0.008
    eta = math.sin(math.pi * dn1 * 16.0 / (0.633 * math.sqrt(1 - s * s))) ** 2
    assert abs(ar.kogelnik_dn1(eta, K, plan) - dn1) < 1e-12
    with pytest.raises(ValueError, match="Klein-Cook"):
        ar.kogelnik_dn1(0.3, 1.96, plan)


# ---------------------------------------------------------------- risk counters

def test_posterior_to_twin_is_exact_rescaling():
    """Physical parameters at intensity I0 for the twin's t_total give the same
    dn1 as the converted twin parameters at mean exposure 1."""
    dose = 40.0
    tw = ptt.twin_medium(TRUE, dose)
    I0 = dose / ptt.TWIN_T_TOTAL_S
    def row(p, a):
        return gk.Rows(*[np.array([v], float) for v in
                         (3.93, a, ptt.TWIN_T_TOTAL_S, 1.0, p["kappa"], p["gamma"], p["dn_max"],
                          p["D0"], p["sigma"], p["k_bleach"], p["alpha_D"])])
    _, a = gk.integrate(row(TRUE, I0), 2000)
    _, b = gk.integrate(row(tw, 1.0), 2000)
    assert abs(a[0, -1] - b[0, -1]) <= 1e-12 * abs(a[0, -1])
    assert tw["thickness"] == mf.DEFAULT_MEDIUM["thickness"]
    media = ptt.twin_media_from_fit(_fit_json()["media"]["bayfol_hx_405nm.yaml"], dose, n_draws=5)
    assert len(media["draws"]) == 5 and media["operating_intensity_mW_cm2"] == I0


def test_thin_grating_readout_bessel_limit_and_recovery():
    from scipy.special import jv
    K, lam, n0 = 1.96, 0.633, 1.5
    e = tgr.order_efficiencies([0.05], K, 0.5, lam, n0)[0]
    j = np.array([jv(m, 2 * np.pi / lam * 0.05 * 0.5) ** 2 for m in (-2, -1, 0, 1, 2)])
    assert np.allclose(e, j / j.sum(), atol=5e-5)
    meas = dict(zip((-2, -1, 0, 1, 2), tgr.order_efficiencies([0.004], K, 16.0, lam, n0)[0]))
    r = tgr.dn1_from_orders(meas, K, 16.0, lam, n0, dn1_max=0.01)
    assert abs(r["dn1"] - 0.004) < 1e-5 and r["q"] < 10 and not r["at_search_edge"]


def test_l1_tier_runs_the_headline_cells_with_published_transport():
    jobs = mf.build_L1_jobs()
    cells = {(round(j["config"]["K_nominal"], 2), j["config"]["contrast_cap"]) for j in jobs}
    assert cells == {(2.62, 2.0), (1.96, 4.0), (2.62, 8.0)}      # MaxGainK{Two,Four,Eight}X
    for j in jobs:
        m = j["config"]["medium"]
        assert m["D0"] <= 0.025 and m["sigma"] <= 0.062            # inside published values
        assert m["kappa"] == mf.DEFAULT_MEDIUM["kappa"]
    assert len({j["config_hash"] for j in jobs}) == 6


def _ser(name, K, xq="intensity", group="zanutta2016_bayfol_hx"):
    m = dict(x_quantity=xq, fit_group=group, medium_config="bayfol_hx_405nm.yaml")
    return fm.Series(name, m, np.array([1.0, 2.0]), np.array([1.0, 2.0]), K,
                     "bayfol_hx_405nm.yaml", "measurement")


def test_cross_k_fallback_and_fit_groups():
    z = [_ser("z600", 3.77), _ser("z1000", 6.28), _ser("z1400", 8.80)]
    mode, k, train, test, free = pck.choose_train_test(z)
    assert mode == "across_series_fallback" and k == 8.8
    assert [s.name for s in train] == ["z1400"] and {s.name for s in test} == {"z600", "z1000"}
    assert free == ["kappa", "dn_max"]
    g = [_ser("g1", 8.97, "exposure_time", "gleeson2011_bms")]
    assert pck.choose_train_test(g)[0] == "none"
    assert z[0].group == "zanutta2016_bayfol_hx" and g[0].group == "gleeson2011_bms"
    plain = fm.Series("p", dict(medium_config="pva_aa_405nm.yaml"), np.zeros(1), np.zeros(1),
                      1.0, "pva_aa_405nm.yaml", "measurement")
    assert plain.group == "pva_aa_405nm.yaml"
