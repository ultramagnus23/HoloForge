"""check_claims.py: each claim moves to PASS, WARN or FAIL on synthetic numbers."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

import check_claims as cc  # noqa: E402

GOOD = dict(NMeasuredSeries="12", NSpatialFreq="6", NMedia="2", NPapers="3",
            CrossKMode="growth curves to saturated $n_1$", CrossKMedErr="9",
            CrossKFracInside="83", PostFracWin="91", PostMedianGain="1.40",
            PostGainCILo="0.20", PostGainCIHi="2.90", PostEstimateKind="the full posterior",
            LOneNPositive="6", LOneNCells="6", MultiNRMSEMedian="0.06",
            MultiNRMSEMax="0.18", NConstrainedParams="9", NUnconstrainedParams="0",
            BayfolGroupDnMaxRatio="1.8", GammaOneVerdict="inside", GammaFit="0.93",
            RecVerdict=None)


def status(rows, cid):
    return next(r["status"] for r in rows if r["id"] == cid)


def test_all_pass_on_supportive_numbers():
    rows = cc.run_checks(dict(GOOD), fig5_exists=True)
    assert {r["status"] for r in rows} == {"PASS"}


def test_headline_reversal_fails():
    rows = cc.run_checks(dict(GOOD, PostMedianGain="-0.30", PostFracWin="38"), True)
    assert status(rows, "C4") == "FAIL"


def test_interval_including_zero_warns():
    rows = cc.run_checks(dict(GOOD, PostGainCILo="-0.10"), True)
    assert status(rows, "C4") == "WARN"


def test_cross_k_thresholds_and_fallback_mode():
    assert status(cc.run_checks(dict(GOOD, CrossKMedErr="22"), True), "C3") == "WARN"
    assert status(cc.run_checks(dict(GOOD, CrossKMedErr="45"), True), "C3") == "FAIL"
    rows = cc.run_checks(dict(GOOD, CrossKMode="across measured series"), True)
    assert status(rows, "C2") == "FAIL"


def test_gate_and_papers():
    assert status(cc.run_checks(dict(GOOD, NMeasuredSeries="4"), True), "C1") == "FAIL"
    assert status(cc.run_checks(dict(GOOD, NPapers="2"), True), "C1") == "WARN"


def test_pending_never_fails_and_lists_missing():
    rows = cc.run_checks(dict(GOOD, PostFracWin=None, GammaFit=None), True)
    assert status(rows, "C4") == "PENDING"
    assert status(rows, "C10") == "PENDING"
    assert "PostFracWin" in next(r["note"] for r in rows if r["id"] == "C10")
    assert all(r["status"] != "FAIL" for r in rows)


def test_reads_generated_numbers_tex(tmp_path):
    p = tmp_path / "numbers.tex"
    p.write_text("\\newcommand{\\PostFracWin}{91}\n"
                 "\\newcommand{\\CrossKMode}{\\textcolor{red}{[PENDING WP2]}}\n")
    m = cc.read_macros(str(p))
    assert m["PostFracWin"] == "91" and m["CrossKMode"] is None
