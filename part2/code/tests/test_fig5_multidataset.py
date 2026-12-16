"""Fig. 5 (WP1-WP3) renders from synthetic result files and stays absent,
so the manuscript shows [PENDING], while the WP1 result file is missing."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("matplotlib")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "figures"))
import make_all  # noqa: E402


def _series(name, xq, n=6):
    x = np.geomspace(5, 500, n) if xq == "dose" else np.linspace(500, 3000, n)
    y = 4e-3 * (1 - np.exp(-x / x[2]))
    return dict(name=name, series=name[-2:], x_quantity=xq, x=x.tolist(), y=y.tolist(),
                y_model=(0.97 * y).tolist(), y_model_band95=[(0.9 * y).tolist(),
                                                             (1.05 * y).tolist()],
                nrmse=0.05)


def _fake(name):
    if name == "results_multidataset_fit.json":
        return {"media": {"gleeson_aapva": {"series": [_series("g_I1", "dose"),
                                                       _series("g_I8", "dose")]},
                          "bruder": {"series": [_series("b_ex", "dose")]}}}
    if name == "results_cross_k_prediction.json":
        pts = [dict(x=x, x_quantity="spatial_frequency", y=2e-3, pred=2.1e-3,
                    band95=[1.8e-3, 2.4e-3], in_training_K=(x == 1428))
               for x in (500, 1000, 1428, 2000, 3000)]
        return {"media": {"gleeson_aapva": {"prior": {"prediction": {
            "series": [dict(name="t6", points=pts)]}}}}}
    if name == "results_reciprocity.json":
        s = dict(name="z", series="z", x=[1, 2, 4, 8], y=[5e-3, 4.6e-3, 4.2e-3, 3.9e-3],
                 y_model=[4.8e-3, 4.7e-3, 4.6e-3, 4.5e-3])
        return {"media": {"zanutta": {"variants": {
            "gamma_1": {"params": {}, "series": [s]},
            "gamma_free": {"params": {"gamma": 0.8}, "series": [dict(s, y_model=s["y"])]}}}}}
    return None


def test_renders_from_results(tmp_path, monkeypatch):
    monkeypatch.setattr(make_all, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(make_all, "_load_json", _fake)
    assert make_all.make_fig5_multidataset_validation() is True
    assert (tmp_path / "Fig5_multidataset_validation.pdf").exists()


def test_pending_without_wp1(tmp_path, monkeypatch):
    stale = tmp_path / "Fig5_multidataset_validation.pdf"
    stale.write_text("old")
    monkeypatch.setattr(make_all, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(make_all, "_load_json", lambda n: None)
    assert make_all.make_fig5_multidataset_validation() is None
    assert not stale.exists()
