"""WP1 harness tests: integrator equivalence, loader rules, synthetic recovery.

The recovery test is a self-consistency check of the fitting code on data the
model itself generated at known parameters. It says nothing about agreement
with the literature.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch
import yaml

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
sys.path.insert(0, os.path.join(HERE, ".."))

import fit_multidataset as fm  # noqa: E402
import grating_kinetics as gk  # noqa: E402
from holomedia import MediumParams, NPDDRecorder  # noqa: E402

TRUE = dict(kappa=0.05, dn_max=0.02, D0=0.01, sigma=0.04, k_bleach=0.01,
            gamma=1.0, alpha_D=1.0)


def _meta(**kw):
    m = dict(source_doi="10.0/synthetic", source_citation="synthetic", figure="Fig. 0",
             medium="Bayfol HX", medium_config="bayfol_hx_405nm.yaml", observable="dn1",
             geometry="transmission_unslanted", x_quantity="exposure_time", x_units="s",
             y_quantity="index_modulation", y_units="dimensionless",
             digitized_by="wpd-4.2", digitized_date="2026-12-11", data_kind="measurement",
             spatial_frequency_lines_per_mm=1428, exposure_intensity_mW_per_cm2=4.0,
             intensity_definition="total", dose_definition="total")
    m.update(kw)
    return m


def _series(name, x, **kw):
    m = _meta(**kw)
    K = fm._K_from_meta(m) if m["x_quantity"] != "spatial_frequency" else None
    return fm.Series(name, m, np.asarray(x, float), np.zeros(len(x)), K,
                     m["medium_config"], m["data_kind"])


# ---------------------------------------------------------------- integrator

@pytest.mark.parametrize("gamma,k_bleach,V", [(1.0, 0.2, 1.0), (0.7, 0.05, 0.8)])
def test_integrator_matches_npdd_recorder(gamma, k_bleach, V):
    torch.set_default_dtype(torch.float64)
    K, a, T = 8.97, 3.0, 20.0
    p = MediumParams(D0=0.02, sigma=0.03, kappa=0.4, gamma=gamma, dn_max=5e-3,
                     k_bleach=k_bleach, alpha_D=1.0)
    rows = gk.Rows(*[np.array([v], float) for v in
                     (K, a, T, V, p.kappa, p.gamma, p.dn_max, p.D0, p.sigma, p.k_bleach, p.alpha_D)])
    n = gk.n_steps_for(rows)
    _, dn1 = gk.integrate(rows, n)
    lam, nx = 2 * math.pi / K, gk.N_X_PERIOD
    rec = NPDDRecorder(nx, lam / nx, t_total=T, n_steps=n, params=p)
    x = torch.arange(nx) * lam / nx
    dn = rec(a * (1 + V * torch.cos(K * x)))
    ref = float((2 * torch.mean(dn * torch.cos(K * x))).abs())
    assert abs(dn1[0, -1] - ref) <= 1e-10 * ref


# ---------------------------------------------------------------- loader

def _write_pair(d, name, meta, xs=(1, 2, 3), ys=(1e-3, 2e-3, 3e-3)):
    with open(os.path.join(d, name + ".csv"), "w") as f:
        f.write("x,y,source_doi,figure_id,digitized_by,date\n")
        for x, y in zip(xs, ys):
            f.write(f"{x},{y},{meta.get('source_doi')},f,{meta.get('digitized_by')},d\n")
    if meta is not None:
        with open(os.path.join(d, name + ".yaml"), "w") as f:
            yaml.safe_dump(meta, f)


def test_loader_rules(tmp_path):
    d = str(tmp_path)
    _write_pair(d, "ok_growth_dn_K8.97", _meta())
    _write_pair(d, "model_growth_dn_K8.97", _meta(data_kind="model_output"))
    _write_pair(d, "ai_growth_dn_K8.97", _meta(digitized_by="claude-visual-read"))
    _write_pair(d, "geom_growth_dn_K8.97", _meta(geometry="unknown"))
    _write_pair(d, "missing_growth_dn_K8.97", {k: v for k, v in _meta().items() if k != "data_kind"})
    _write_pair(d, "zan_K6.28", _meta(x_quantity="intensity", x_units="mW/cm^2"))
    with open(os.path.join(d, "noyaml.csv"), "w") as f:
        f.write("x,y\n1,1\n")
    _write_pair(d, "scaled_K8.97", _meta(y_multiplier=1e-3), ys=(1, 2, 3))
    series, excluded = fm.load_series(d)
    names = {s.name for s in series}
    reasons = {e.name: e.reason for e in excluded}
    assert names == {"ok_growth_dn_K8.97", "model_growth_dn_K8.97", "scaled_K8.97"}
    assert "AI visual read" in reasons["ai_growth_dn_K8.97"]
    assert "geometry unknown" in reasons["geom_growth_dn_K8.97"]
    assert "data_kind" in reasons["missing_growth_dn_K8.97"]
    assert "dose_mJ_per_cm2" in reasons["zan_K6.28"]
    assert "no sibling YAML" in reasons["noyaml"]
    model = next(s for s in series if s.name == "model_growth_dn_K8.97")
    assert not model.is_measurement
    scaled = next(s for s in series if s.name == "scaled_K8.97")
    assert np.allclose(scaled.y, [1e-3, 2e-3, 3e-3])
    assert abs(scaled.K - 2 * math.pi * 1.428) < 1e-12


def test_point_specs_units():
    s = _series("z", [1.0, 10.0], x_quantity="intensity", dose_mJ_per_cm2=42.0,
                intensity_definition="per_arm", spatial_frequency_lines_per_mm=1000)
    specs = fm.point_specs(s)
    assert [sp["a"] for sp in specs] == [2.0, 20.0]          # per-arm -> total
    assert np.allclose([sp["times"][0] for sp in specs], [21.0, 2.1])  # t = dose / I_total
    s = _series("d", [8.0, 16.0], x_quantity="dose", exposure_intensity_mW_per_cm2=8.0)
    assert np.allclose(fm.point_specs(s)[0]["times"], [1.0, 2.0])
    # per-beam intensity and per-beam dose: total intensity doubles, time does not change
    s = _series("d2", [8.0, 16.0], x_quantity="dose", exposure_intensity_mW_per_cm2=8.0,
                intensity_definition="per_arm", dose_definition="per_arm")
    sp = fm.point_specs(s)[0]
    assert sp["a"] == 16.0 and np.allclose(sp["times"], [1.0, 2.0])
    # per-beam intensity, total dose: time halves
    s = _series("d3", [8.0, 16.0], x_quantity="dose", exposure_intensity_mW_per_cm2=8.0,
                intensity_definition="per_arm", dose_definition="total")
    assert np.allclose(fm.point_specs(s)[0]["times"], [0.5, 1.0])
    s = _series("g", [1.0, 5.0], intensity_definition="per_arm")
    assert fm.point_specs(s)[0]["a"] == 8.0
    s = _series("k", [500, 3000], x_quantity="spatial_frequency")
    specs = fm.point_specs(s)
    assert np.allclose([sp["K"] for sp in specs], [math.pi, 6 * math.pi])
    assert all(sp["saturate"] for sp in specs)


def test_default_free_follows_identifiability():
    one_k = [_series("a", [1, 2, 3])]
    assert set(fm.default_free(one_k)) == {"kappa", "dn_max", "k_bleach"}
    multi_k = one_k + [_series("b", [500, 1000], x_quantity="spatial_frequency")]
    assert {"D0", "sigma"} <= set(fm.default_free(multi_k))
    model_only_k = one_k + [_series("c", [500, 1000], x_quantity="spatial_frequency",
                                    data_kind="model_output")]
    model_only_k[-1].kind = "model_output"
    assert "D0" not in fm.default_free(model_only_k)


# ---------------------------------------------------------------- recovery

def test_fit_recovers_known_parameters_within_bootstrap_interval(monkeypatch):
    """WP1 gate: synthetic multi-K, multi-intensity data at known parameters;
    the fit must place every identified parameter's true value inside its
    bootstrap 95% interval."""
    monkeypatch.setattr(gk, "MAX_RATE_DT", 0.05)   # speed; data and fit share it
    series = [_series(f"g{I}", np.geomspace(2, 150, 8), exposure_intensity_mW_per_cm2=I)
              for I in (1.0, 8.0)]
    series.append(_series("sf", [500, 1000, 1500, 2200, 3000],
                          x_quantity="spatial_frequency", exposure_intensity_mW_per_cm2=8.0))
    clean = fm.simulate(series, [TRUE])[0]
    rng = np.random.default_rng(0)
    for s, c in zip(series, clean):
        s.y = c + rng.normal(0, 0.02 * np.ptp(c), len(c))
    free = fm.default_free(series)
    assert set(free) == {"kappa", "dn_max", "k_bleach", "D0", "sigma"}
    base = {**{k: 1.0 for k in fm.PARAMS}, **fm.load_medium_defaults("bayfol_hx_405nm.yaml")}
    fit = fm.multistart_fit(series, base, free, n_starts=2, max_nfev=40)
    boot = fm.bootstrap(series, base, free, fit["theta"], n_boot=80)
    assert boot["n_hit_nfev_cap"] <= 0.05 * boot["n_boot"]
    summ = fm.summarize_draws(boot)
    ident = fm.identifiability(fit["problem"], fit["theta"], summ, boot)
    for n in free:
        lo, hi = summ[n]["ci95"]
        if ident["classification"][n] != "not constrained":
            assert lo <= TRUE[n] <= hi, (n, TRUE[n], summ[n], fit["params"][n])
    assert ident["classification"]["kappa"] != "not constrained"
    assert ident["classification"]["dn_max"] != "not constrained"
