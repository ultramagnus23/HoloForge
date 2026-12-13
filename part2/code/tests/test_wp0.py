"""scripts/wp0.py: inbox ingest, template copy, validation, legacy move, duplicates."""
import os
import shutil
import sys

import pytest
import yaml

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))

import fit_multidataset as fm  # noqa: E402
import wp0  # noqa: E402


@pytest.fixture
def lit(tmp_path, monkeypatch):
    d = tmp_path / "literature"
    shutil.copytree(wp0.TEMPLATES, d / "templates")
    (d / "inbox").mkdir()
    monkeypatch.setattr(fm, "LITERATURE_DIR", str(d))
    for k, v in dict(LIT=str(d), INBOX=str(d / "inbox"), TEMPLATES=str(d / "templates"),
                     SUPERSEDED=str(d / "superseded")).items():
        monkeypatch.setattr(wp0, k, v)
    return d


def _drop(lit, name, text):
    p = lit / "inbox" / f"{name}.csv"
    p.write_text(text)
    os.utime(p, (p.stat().st_atime - 5, p.stat().st_mtime - 5))


def _edit(lit, name, **kw):
    p = lit / f"{name}.yaml"
    meta = yaml.safe_load(p.read_text())
    meta.update(kw)
    p.write_text(yaml.safe_dump(meta))


def _state(st, name):
    return next((s, n) for nm, s, n in st["rows"] if nm == name)


def test_every_template_names_a_real_medium_config():
    for name, t in wp0.templates().items():
        assert os.path.exists(os.path.join(fm.CONFIGS_DIR, t["medium_config"])), name
        assert t["data_kind"] in fm.DATA_KINDS, name


def test_wpd_export_ingested_and_todos_block_until_resolved(lit):
    name = "gleeson2011_growth_dn_K8.97_aapva_I1"
    _drop(lit, name, "X,Y\n10;0.5\n40;1.6\n5;0.2\n100;2.4\n")      # header, semicolons, unsorted
    tm = wp0.templates()
    assert wp0.scan_inbox(tm, {}, None)
    assert (lit / f"{name}.csv").read_text().splitlines()[0] == "x,y,source_doi,figure_id,digitized_by,date"
    meta = yaml.safe_load((lit / f"{name}.yaml").read_text())
    assert meta["digitized_by"] == "WebPlotDigitizer" and meta["digitized_date"] != "AUTO"
    state, notes = _state(wp0.status(verbose=False), name)
    assert state == "INVALID" and any("TODO" in n for n in notes)
    _edit(lit, name, y_multiplier=1.0, intensity_definition="total")   # 0.2..2.4 -> too large
    state, notes = _state(wp0.status(verbose=False), name)
    assert state == "INVALID" and any("y_multiplier" in n for n in notes)
    _edit(lit, name, y_multiplier=1.0e-3)
    st = wp0.status(verbose=False)
    assert _state(st, name)[0] == "ok"
    assert st["ready"] == [name] and st["gate"]["series"] == 1 and not st["passed"]


def test_unknown_name_is_rejected(lit, capsys):
    _drop(lit, "gleeson2011_fig3_red", "1,2\n3,4\n5,6\n")
    assert not wp0.scan_inbox(wp0.templates(), {}, None)
    assert "not a known dataset name" in capsys.readouterr().out


def test_legacy_ai_read_moved_to_superseded(lit):
    name = "bruder2017_growth_dn_K8.98_exp"
    (lit / f"{name}.csv").write_text("x,y,source_doi,figure_id,digitized_by,date\n1,1,a,b,claude-visual-read,d\n")
    _drop(lit, name, "2,0.004\n4,0.014\n10,0.012\n80,0.010\n")
    wp0.scan_inbox(wp0.templates(), {}, None)
    assert "claude" in (lit / "superseded" / f"{name}.csv").read_text()
    assert "claude" not in (lit / f"{name}.csv").read_text()
    assert _state(wp0.status(verbose=False), name)[0] == "INVALID"   # definitions still TODO
    _edit(lit, name, intensity_definition="total", dose_definition="total", readout="after_cure")
    assert _state(wp0.status(verbose=False), name)[0] == "ok"


def test_fig5_is_cross_check_against_table(lit):
    tab, fig = "gleeson2011_satn1_sf_bms_table8", "gleeson2011_satn1_sf_bms_fig5"
    _drop(lit, tab, "500,0.010\n1000,0.012\n1500,0.011\n3000,0.008\n")
    _drop(lit, fig, "505,0.0102\n1000,0.0119\n1490,0.0112\n2990,0.0081\n")
    wp0.scan_inbox(wp0.templates(), {}, None)
    for n in (tab, fig):
        _edit(lit, n, geometry="transmission_unslanted", y_multiplier=1.0,
              intensity_definition="total", n1_provenance="measured",
              readout="real_time")
    st = wp0.status(verbose=False)
    assert _state(st, tab)[0] == "ok"
    s, notes = _state(st, fig)
    assert s == "ok (cross-check only)" and any("digitizing check" in n for n in notes)
    assert st["ready"] == [tab]
