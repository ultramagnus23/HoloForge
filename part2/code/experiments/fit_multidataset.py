"""
WP1: multi-dataset calibration of the recording model, per medium.

Loads every `<name>.csv` in data/literature/ that has a sibling `<name>.yaml`
(schema in data/literature/DIGITIZE_TODO.md), fits the NPDD recording model per
medium with kappa, dn_max, D0, sigma and k_bleach free where the data
identifies them, and writes `results_multidataset_fit.json` with

  * per-series NRMSE (RMSE / range of that series' own data),
  * parameter estimates,
  * a parameter bootstrap (case resampling within each series, default 1000
    resamples), saved as draws, not only as intervals, so WP4 can sample them,
  * an identifiability report: which parameters the data constrains and which
    it does not, from the bootstrap spread and the Jacobian at the optimum,
  * a comparison of the fitted D0 and sigma with independently published
    values (data/literature/published_parameters.yaml), if that file exists.

Ground rules enforced here rather than trusted:
  * a CSV without a YAML is not loaded (the three pre-v3 CSVs have none),
  * a series whose YAML says `data_kind: model_output` is never fitted; it is
    scored against the fitted model as a labelled comparison only,
  * a series digitized by an AI visual read is refused,
  * `geometry: unknown` is excluded until the geometry is checked in the PDF,
  * every YAML states whether its intensity and dose are per beam or total,
    and whether dn was read in real time or after the UV cure (`readout`).

The bootstrap also draws whole-series systematic errors (intensity
calibration per paper, y-axis calibration per figure; SYS_INTENSITY and
SYS_YSCALE below), so its intervals are not those of independent points.

The forward model is the recorder's own time stepper on a one-period grid
(experiments/grating_kinetics.py, checked against NPDDRecorder to round-off).
Exposure is a two-beam grating I(x) = a (1 + V cos Kx) with a the total mean
intensity in mW/cm^2 (I_ref = 1 mW/cm^2) and t the physical exposure time, so
kappa and k_bleach are per second at 1 mW/cm^2. Unlike the pre-v3 fitters,
which mapped dose onto the model's time axis, time and intensity enter
separately; with gamma = 1 the reaction is then dose-reciprocal but diffusion
is not, because it runs on wall-clock time.

Usage:
  python experiments/fit_multidataset.py                 # full run, 1000 resamples
  python experiments/fit_multidataset.py --n-boot 50     # quick look
  python experiments/fit_multidataset.py --free kappa,dn_max,gamma
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np
import yaml
from scipy.optimize import least_squares

import grating_kinetics as gk
import paths

CODE = os.path.normpath(os.path.join(HERE, ".."))
LITERATURE_DIR = os.path.join(paths.data_root(), "literature")
CONFIGS_DIR = os.path.join(CODE, "configs", "media")
OUT_PATH = paths.result_json("results_multidataset_fit.json")
PUBLISHED_PATH = os.path.join(LITERATURE_DIR, "published_parameters.yaml")

REQUIRED_KEYS = [
    "source_doi", "source_citation", "figure", "medium", "medium_config",
    "observable", "geometry", "x_quantity", "x_units", "y_quantity", "y_units",
    "digitized_by", "digitized_date", "data_kind",
]
X_QUANTITIES = {"exposure_time", "dose", "intensity", "spatial_frequency"}
GEOMETRIES = {"transmission_unslanted", "reflection", "unknown"}
DATA_KINDS = {"measurement", "model_output", "table_transcription"}
READOUTS = {"real_time", "after_cure"}
AI_READ_MARKERS = ("claude", "visual-read", "visual_read", "gpt", "ai-read")

PARAMS = ["kappa", "dn_max", "D0", "sigma", "k_bleach", "gamma"]
BOUNDS = {
    "kappa": (1e-5, 1e3),      # 1/s at 1 mW/cm^2
    "dn_max": (1e-5, 0.1),
    "D0": (1e-6, 10.0),        # um^2/s
    "sigma": (1e-3, 0.3),      # um
    "k_bleach": (1e-6, 10.0),  # 1/s at 1 mW/cm^2
    "gamma": (0.2, 1.5),
}
FIXED_FROM_CONFIG = ["alpha_D"]
SAT_TIME_MULT, SAT_TIME_CAP = 50.0, 500.0
START_SPREAD_DECADES = 1.0   # random multistart points: within this of the config value
# Whole-series systematic errors drawn in each bootstrap resample (1-sigma,
# relative, log-normal). Case resampling alone treats every digitized point
# as independent, but the errors that dominate literature data move a whole
# series at once:
#   intensity  the source's intensity calibration, shared by every series of
#              one paper (same setup); scales the model intensity, not the
#              stated exposure times or doses.
#   y scale    the digitizer's axis calibration, shared by every series read
#              off one figure; zero for transcribed tables. Set it from the
#              Fig. 5 against Tables 6/8 agreement that scripts/wp0.py reports.
# 0 switches a term off. The values used are written to the results JSON.
SYS_INTENSITY = 0.10
SYS_YSCALE = 0.05


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

@dataclass
class Series:
    name: str
    meta: dict
    x: np.ndarray
    y: np.ndarray
    K: float | None                 # None for spatial_frequency series (per point)
    medium_config: str
    kind: str                       # measurement | model_output | table_transcription

    @property
    def is_measurement(self) -> bool:
        return self.kind in ("measurement", "table_transcription")

    @property
    def group(self) -> str:
        """What is fitted jointly. Defaults to the medium config, but series
        from different formulations that share a config (Gleeson 2011's BMS
        material and Zanutta 2016's Bayfol HX both map to bayfol_hx_405nm)
        carry their own `fit_group`, so one parameter set is never forced on
        two materials."""
        return str(self.meta.get("fit_group") or self.medium_config)


@dataclass
class Excluded:
    name: str
    reason: str


def _K_from_meta(meta: dict) -> float | None:
    if meta.get("K_rad_per_um") is not None:
        return float(meta["K_rad_per_um"])
    sf = meta.get("spatial_frequency_lines_per_mm")
    if sf is not None:
        return 2.0 * math.pi * float(sf) / 1000.0
    return None


def validate_meta(name: str, meta: dict) -> str | None:
    """Return a reason string if the YAML cannot be used, else None."""
    missing = [k for k in REQUIRED_KEYS if meta.get(k) in (None, "")]
    if missing:
        return f"YAML missing required keys {missing}"
    todo = sorted(k for k, v in meta.items() if isinstance(v, str) and v.strip().upper().startswith("TODO"))
    if todo:
        return f"unresolved TODO values in {todo}"
    if any(mk in str(meta["digitized_by"]).lower() for mk in AI_READ_MARKERS):
        return ("digitized by an AI visual read; ground rules require "
                "WebPlotDigitizer or a transcribed table")
    if meta["x_quantity"] not in X_QUANTITIES:
        return f"x_quantity {meta['x_quantity']!r} not supported ({sorted(X_QUANTITIES)})"
    if meta["geometry"] not in GEOMETRIES:
        return f"geometry {meta['geometry']!r} not one of {sorted(GEOMETRIES)}"
    if meta["geometry"] == "unknown":
        return "geometry unknown: check the PDF and record it before fitting"
    if meta["data_kind"] not in DATA_KINDS:
        return f"data_kind {meta['data_kind']!r} not one of {sorted(DATA_KINDS)}"
    if meta["observable"] != "dn1":
        return f"observable {meta['observable']!r}: only dn1 is fitted (de needs thickness/Bragg readout)"
    if not os.path.exists(os.path.join(CONFIGS_DIR, meta["medium_config"])):
        return f"medium_config {meta['medium_config']} not in configs/media/"
    xq = meta["x_quantity"]
    if xq != "spatial_frequency" and _K_from_meta(meta) is None:
        return "needs spatial_frequency_lines_per_mm or K_rad_per_um"
    if xq in ("exposure_time", "dose", "spatial_frequency") and \
            meta.get("exposure_intensity_mW_per_cm2") is None:
        return "needs exposure_intensity_mW_per_cm2"
    if xq == "intensity" and meta.get("dose_mJ_per_cm2") is None:
        return "constant-dose intensity series needs dose_mJ_per_cm2"
    # A per-beam figure read as the total halves `a` (and doubles kappa), so
    # every series states which one its intensity is, and every dose series
    # which one its dose is. Nothing defaults.
    if meta.get("intensity_definition") not in ("total", "per_arm"):
        return "needs intensity_definition: total | per_arm (is the stated intensity both beams or one?)"
    if xq in ("dose", "intensity") and meta.get("dose_definition") not in ("total", "per_arm"):
        return "needs dose_definition: total | per_arm (is the stated dose both beams or one?)"
    # Real-time growth monitoring and a post-exposure UV-cured readout are
    # different quantities (the cure adds uniform polymer under the tanh).
    if meta.get("readout") not in READOUTS:
        return f"needs readout: {' | '.join(sorted(READOUTS))} (measured during exposure, or after the UV cure?)"
    if meta.get("dark_time_s") is not None and float(meta["dark_time_s"]) < 0:
        return "dark_time_s must be >= 0"
    return None


def _arm_factor(meta: dict, key: str) -> float:
    """2 for a per-beam figure (two equal beams make the total), else 1."""
    return 2.0 if meta.get(key) == "per_arm" else 1.0


def load_series(directory: str | None = None) -> tuple[list[Series], list[Excluded]]:
    """Every CSV+YAML pair in `directory` (not in subdirectories such as superseded/)."""
    directory = directory or LITERATURE_DIR
    series, excluded = [], []
    for csv_path in sorted(glob.glob(os.path.join(directory, "*.csv"))):
        name = os.path.splitext(os.path.basename(csv_path))[0]
        yaml_path = os.path.join(directory, name + ".yaml")
        if not os.path.exists(yaml_path):
            excluded.append(Excluded(name, "no sibling YAML (pre-v3 file or not yet described)"))
            continue
        with open(yaml_path) as f:
            meta = yaml.safe_load(f) or {}
        reason = validate_meta(name, meta)
        if reason:
            excluded.append(Excluded(name, reason))
            continue
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or "x" not in rows[0] or "y" not in rows[0]:
            excluded.append(Excluded(name, "CSV has no x,y rows"))
            continue
        x = np.array([float(r["x"]) for r in rows])
        y = np.array([float(r["y"]) for r in rows]) * float(meta.get("y_multiplier", 1.0))
        order = np.argsort(x)
        series.append(Series(name=name, meta=meta, x=x[order], y=y[order],
                             K=_K_from_meta(meta) if meta["x_quantity"] != "spatial_frequency" else None,
                             medium_config=meta["medium_config"], kind=meta["data_kind"]))
    # A series marked `duplicate_of: <other>` (Gleeson Fig. 5 against Tables 6
    # and 8) is the same quantity read a second way. It is never fitted while
    # the other is present; scripts/wp0.py reports how well the two agree.
    loaded = {s.name for s in series}
    keep = []
    for s in series:
        dup = s.meta.get("duplicate_of")
        if dup and dup in loaded:
            excluded.append(Excluded(s.name, f"duplicate of {dup}; cross-check only"))
        else:
            keep.append(s)
    return keep, excluded


def load_medium_defaults(config_name: str) -> dict:
    with open(os.path.join(CONFIGS_DIR, config_name)) as f:
        raw = yaml.safe_load(f)
    return {k: float(raw[k]) for k in ("kappa", "gamma", "dn_max", "D0", "sigma",
                                       "k_bleach", "alpha_D") if k in raw}


# --------------------------------------------------------------------------
# Forward model over a set of series
# --------------------------------------------------------------------------

def _seconds_from_dose(dose_mJ, intensity_mW):
    return np.asarray(dose_mJ, dtype=float) / float(intensity_mW)


def point_specs(s: Series) -> list[dict]:
    """How each series maps onto integrator rows.

    Returns a list of row specs; each has K, a, V and either `times` (dn1
    sampled along one trajectory) or `saturate: True` (one point, run to a
    parameter-dependent plateau time), plus the indices of the points it
    produces.
    """
    specs = _point_specs(s)
    cure = s.meta.get("readout") == "after_cure"
    dark = s.meta.get("dark_time_s")
    dark = math.inf if dark is None else float(dark)
    fsys = float(s.meta.get("_sys_intensity_factor", 1.0))   # bootstrap systematics only
    if cure:
        # A cured readout ends the exposure, so each point of a cured dose or
        # time series is its own sample: one row per point, read at its t_end.
        specs = [x for sp in specs for x in
                 ([sp] if sp.get("times") is None or len(sp["times"]) == 1 else
                  [dict(sp, times=np.array([t]), idx=[i]) for t, i in zip(sp["times"], sp["idx"])])]
    for sp in specs:
        sp["cure"], sp["dark_time"] = cure, dark
        sp["a"] = sp["a"] * fsys
    return specs


def _point_specs(s: Series) -> list[dict]:
    m = s.meta
    V = float(m.get("fringe_visibility", 1.0))
    xq = m["x_quantity"]
    fI = _arm_factor(m, "intensity_definition")      # stated intensity -> total mean intensity
    fD = _arm_factor(m, "dose_definition")           # stated dose -> total dose
    if xq == "exposure_time":
        return [dict(K=s.K, a=fI * float(m["exposure_intensity_mW_per_cm2"]), V=V,
                     times=s.x.copy(), idx=list(range(len(s.x))))]
    if xq == "dose":
        a = fI * float(m["exposure_intensity_mW_per_cm2"])
        return [dict(K=s.K, a=a, V=V, times=_seconds_from_dose(fD * s.x, a),
                     idx=list(range(len(s.x))))]
    if xq == "intensity":
        dose = fD * float(m["dose_mJ_per_cm2"])
        return [dict(K=s.K, a=fI * xi, V=V, times=np.array([dose / (fI * xi)]), idx=[i])
                for i, xi in enumerate(s.x)]
    if xq == "spatial_frequency":
        I = fI * float(m["exposure_intensity_mW_per_cm2"])
        t_fixed = m.get("exposure_time_s")
        return [dict(K=2.0 * math.pi * xi / 1000.0, a=I, V=V,
                     times=None if t_fixed is None else np.array([float(t_fixed)]),
                     saturate=t_fixed is None, idx=[i])
                for i, xi in enumerate(s.x)]
    raise ValueError(xq)


def saturation_time(p: dict, a: float) -> float:
    """Exposure after which the model's dn1 has stopped growing.

    Polymerization runs on 1/(kappa a^gamma); dye bleaching ends it on
    1/(k_bleach a). The plateau check in `simulate` reports how far dn1 still
    moves over the last 20% of this window, so a too-short choice is visible.
    """
    t_poly = 1.0 / (p["kappa"] * a ** p["gamma"])
    t_bleach = 1.0 / max(p["k_bleach"] * a, 1e-300)
    return float(min(max(SAT_TIME_MULT * t_poly, 5.0 * t_bleach), SAT_TIME_CAP * t_poly))


def simulate(series: list[Series], param_sets: list[dict],
             return_plateau: bool = False):
    """Model dn1 for every point of every series, for each parameter set.

    All (parameter set x row) combinations run as one batch. Returns a list
    (one per parameter set) of lists (one per series) of arrays.
    """
    specs = [point_specs(s) for s in series]
    cols = {k: [] for k in ("K", "a", "t_end", "V", *PARAMS, "alpha_D", "cure", "dark_time")}
    layout = []                                   # (pset, series, spec, row, sample times)
    for ip, p in enumerate(param_sets):
        for js, spec_list in enumerate(specs):
            for spec in spec_list:
                if spec.get("saturate"):
                    times = np.array([saturation_time(p, spec["a"])])
                else:
                    times = spec["times"]
                layout.append((ip, js, spec, len(cols["K"]), times))
                cols["K"].append(spec["K"]); cols["a"].append(spec["a"])
                cols["V"].append(spec["V"]); cols["t_end"].append(float(np.max(times)))
                for k in PARAMS:
                    cols[k].append(p[k])
                cols["alpha_D"].append(p["alpha_D"])
                cols["cure"].append(bool(spec.get("cure"))); cols["dark_time"].append(spec.get("dark_time", math.inf))
    # Saturating rows need many more steps than growth rows; integrate the two
    # groups separately so growth rows do not pay for them. Every parameter
    # set of a group shares one call, so a Jacobian column never differs from
    # the base point in discretization.
    allc = {k: np.asarray(v, dtype=bool if k == "cure" else float) for k, v in cols.items()}
    sat = np.array([bool(spec.get("saturate")) for _, _, spec, _, _ in layout])
    where = {}
    for group in (np.flatnonzero(~sat), np.flatnonzero(sat)):
        if len(group) == 0:
            continue
        t_g, dn1_g = gk.integrate(gk.Rows(**{k: v[group] for k, v in allc.items()}))
        for local, r in enumerate(group):
            where[r] = (t_g[local], dn1_g[local])
    out = [[np.zeros(len(s.x)) for s in series] for _ in param_sets]
    plateau = []
    for ip, js, spec, r, times in layout:
        t_r, dn1_r = where[r]
        vals = np.interp(times, t_r, dn1_r)
        out[ip][js][spec["idx"]] = vals
        if spec.get("saturate") and not spec.get("cure"):    # cured value is not on the trajectory
            earlier = np.interp(0.8 * times, t_r, dn1_r)
            plateau.append(float(abs(vals[0] - earlier[0]) / max(abs(vals[0]), 1e-30)))
    if return_plateau:
        return out, (max(plateau) if plateau else 0.0)
    return out


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------

def nrmse(pred, y) -> float:
    y = np.asarray(y)
    rng = float(y.max() - y.min()) if len(y) > 1 else float(abs(y[0]))
    return float(np.sqrt(np.mean((np.asarray(pred) - y) ** 2)) / rng) if rng > 0 else float("nan")


def series_scale(s: Series) -> float:
    rng = float(s.y.max() - s.y.min()) if len(s.y) > 1 else float(abs(s.y[0]))
    return rng if rng > 0 else 1.0


def default_free(series: list[Series]) -> list[str]:
    """Free only what the measured data can identify.

    kappa and dn_max always; k_bleach when there is a growth curve (it shapes
    the approach to saturation); D0 and sigma only with at least two distinct
    spatial frequencies, since at one K they trade off against kappa through
    the single transfer-function value H(K). gamma stays at its config value
    unless asked for (WP3 frees it explicitly).
    """
    meas = [s for s in series if s.is_measurement]
    free = ["kappa", "dn_max"]
    if any(s.meta["x_quantity"] in ("exposure_time", "dose") for s in meas):
        free.append("k_bleach")
    Ks = set()
    for s in meas:
        if s.K is not None:
            Ks.add(round(s.K, 2))
        else:
            Ks.update(round(2 * math.pi * xi / 1000.0, 2) for xi in s.x)
    if len(Ks) >= 2:
        free += ["D0", "sigma"]
    return free


class Problem:
    """Weighted residuals of one medium's measured series, in log-parameter space.

    Each series is normalized by its own range and by sqrt(n_points), so every
    series carries equal weight regardless of how many points were digitized.
    `fun` and `jac` share one batched integration per parameter vector.
    """

    def __init__(self, series: list[Series], base: dict, free: list[str],
                 weights: list[np.ndarray] | None = None):
        self.series, self.base, self.free = series, dict(base), list(free)
        self.lo = np.log([BOUNDS[n][0] for n in free])
        self.hi = np.log([BOUNDS[n][1] for n in free])
        self.scales = [series_scale(s) * math.sqrt(len(s.y)) for s in series]
        self.weights = weights or [np.ones(len(s.y)) for s in series]
        self._cache_key, self._cache = None, None
        self.n_evals = 0

    def params(self, theta) -> dict:
        p = dict(self.base)
        p.update(zip(self.free, np.exp(theta)))
        return p

    def _resid(self, preds) -> np.ndarray:
        return np.concatenate([w * (pr - s.y) / sc for pr, s, sc, w in
                               zip(preds, self.series, self.scales, self.weights)])

    def _evaluate(self, theta):
        key = np.asarray(theta).tobytes()
        if key == self._cache_key:
            return self._cache
        h = 1e-3
        thetas = [np.asarray(theta, float)]
        for i in range(len(theta)):
            th = np.array(theta, float)
            th[i] = th[i] + h if th[i] + h <= self.hi[i] else th[i] - h
            thetas.append(th)
        preds = simulate(self.series, [self.params(th) for th in thetas])
        self.n_evals += 1
        r0 = self._resid(preds[0])
        J = np.stack([(self._resid(preds[i + 1]) - r0) / (thetas[i + 1][i] - thetas[0][i])
                      for i in range(len(theta))], axis=1)
        self._cache_key, self._cache = key, (r0, J, preds[0])
        return self._cache

    def fun(self, theta):
        return self._evaluate(theta)[0]

    def jac(self, theta):
        return self._evaluate(theta)[1]

    def solve(self, x0, max_nfev=60):
        x0 = np.clip(np.asarray(x0, float), self.lo + 1e-9, self.hi - 1e-9)
        return least_squares(self.fun, x0, jac=self.jac, bounds=(self.lo, self.hi),
                             method="trf", x_scale="jac", max_nfev=max_nfev)


def multistart_fit(series, base, free, n_starts=8, seed=0, max_nfev=60) -> dict:
    prob = Problem(series, base, free)
    rng = np.random.default_rng(seed)
    # Random starts are drawn within START_SPREAD_DECADES of the medium config
    # value, not across the whole bound box: far corners of the box (kappa near
    # 1e3, say) need tens of thousands of steps per evaluation and are never
    # where a published photopolymer sits.
    c = np.log([min(max(base[n], BOUNDS[n][0]), BOUNDS[n][1]) for n in free])
    w = START_SPREAD_DECADES * math.log(10.0)
    lo, hi = np.maximum(c - w, prob.lo), np.minimum(c + w, prob.hi)
    starts = [c] + [rng.uniform(lo, hi) for _ in range(n_starts - 1)]
    attempts = []
    for x0 in starts:
        r = prob.solve(x0, max_nfev=max_nfev)
        attempts.append(dict(theta=r.x, cost=float(r.cost), success=bool(r.success)))
    best = min(attempts, key=lambda a: a["cost"])
    return dict(theta=best["theta"], params=prob.params(best["theta"]), cost=best["cost"],
                success=best["success"], all_costs=sorted(a["cost"] for a in attempts),
                n_starts=n_starts, problem=prob)


# --------------------------------------------------------------------------
# Bootstrap (case resampling within each series)
# --------------------------------------------------------------------------

def perturb_series(series: list[Series], rng, sys_intensity: float, sys_yscale: float
                   ) -> tuple[list[Series], dict]:
    """One draw of the whole-series systematics (see SYS_INTENSITY above).

    Intensity factors are shared per source paper, y-scale factors per source
    figure; transcribed tables get no y-scale factor. Returns the perturbed
    copies and the factors drawn.
    """
    fI, fY = {}, {}
    out = []
    for s in series:
        paper = s.meta["source_doi"]
        fig = (paper, s.meta["figure"])
        if paper not in fI:
            fI[paper] = float(np.exp(rng.normal(0.0, math.log1p(sys_intensity)))) if sys_intensity > 0 else 1.0
        if fig not in fY:
            fY[fig] = (float(np.exp(rng.normal(0.0, math.log1p(sys_yscale))))
                       if sys_yscale > 0 and s.kind != "table_transcription" else 1.0)
        out.append(replace(s, y=s.y * fY[fig],
                           meta={**s.meta, "_sys_intensity_factor": fI[paper]}))
    return out, dict(intensity=fI, y_scale={f"{a} {b}": v for (a, b), v in fY.items()})


def _boot_worker(job):
    series0, base, free, theta0, seeds, max_nfev, sys_I, sys_y = job
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        series, _ = perturb_series(series0, rng, sys_I, sys_y)
        weights = []
        for s in series:
            counts = np.bincount(rng.integers(0, len(s.y), len(s.y)), minlength=len(s.y))
            weights.append(np.sqrt(counts.astype(float)))
        prob = Problem(series, base, free, weights=weights)
        r = prob.solve(theta0, max_nfev=max_nfev)
        out.append(dict(seed=int(seed), theta=r.x.tolist(), cost=float(r.cost),
                        success=bool(r.success), nfev=int(r.nfev)))
    return out


def bootstrap(series, base, free, theta0, n_boot=1000, seed=12345, workers=None,
              max_nfev=40, sys_intensity=None, sys_yscale=None) -> dict:
    """Case-resampling bootstrap, warm-started at the best fit.

    Each resample is refitted to convergence (max_nfev is a safety cap, and the
    number that hit it is reported): a refit truncated near the start would
    leave every draw near the point estimate and make the interval too narrow.

    Resampling is done by integer weights (a point drawn k times enters with
    weight sqrt(k) in the residual vector, i.e. k in the squared cost), which
    is the same estimator as duplicating rows and keeps the batch shape fixed.
    """
    sys_I = SYS_INTENSITY if sys_intensity is None else float(sys_intensity)
    sys_y = SYS_YSCALE if sys_yscale is None else float(sys_yscale)
    seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, n_boot)
    workers = workers or max(1, min(os.cpu_count() or 1, 14))
    chunks = [seeds[i::workers] for i in range(workers)]
    jobs = [(series, base, free, np.asarray(theta0), c, max_nfev, sys_I, sys_y)
            for c in chunks if len(c)]
    results = []
    if workers == 1 or n_boot < 8:
        for j in jobs:
            results += _boot_worker(j)
    else:
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[v] = "1"          # inherited by the spawned workers
        with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
            for res in ex.map(_boot_worker, jobs):
                results += res
    draws = np.array([r["theta"] for r in results])
    return dict(n_boot=len(results), free=free, log_draws=draws.tolist(),
                systematics=dict(intensity_rel_sigma=sys_I, y_scale_rel_sigma=sys_y,
                                 intensity_group="source_doi", y_scale_group="source_doi + figure"),
                draws={n: np.exp(draws[:, i]).tolist() for i, n in enumerate(free)},
                n_unconverged=int(sum(not r["success"] for r in results)),
                n_hit_nfev_cap=int(sum(r["nfev"] >= max_nfev for r in results)))


def summarize_draws(boot: dict) -> dict:
    out = {}
    for i, n in enumerate(boot["free"]):
        v = np.asarray(boot["draws"][n])
        lo, hi = BOUNDS[n]
        at_bound = np.mean(np.isclose(v, lo, rtol=1e-2) | np.isclose(v, hi, rtol=1e-2))
        q = np.quantile(v, [0.025, 0.5, 0.975])
        out[n] = dict(median=float(q[1]), ci95=[float(q[0]), float(q[2])],
                      ci95_decades=float(np.log10(q[2] / q[0])),
                      frac_at_bound=float(at_bound))
    return out


def identifiability(prob: Problem, theta, boot_summary: dict, boot: dict) -> dict:
    """Which parameters the data constrains.

    Classification uses the bootstrap 95% interval: constrained if it spans
    less than a factor of 3 (0.48 decades) with under 5% of draws at a bound,
    weakly constrained if under one decade, otherwise not constrained. The
    Jacobian's singular values and the bootstrap correlation matrix (in log
    parameters) are reported so the trade-offs behind a weak parameter show.
    """
    _, J, _ = prob._evaluate(theta)
    sv = np.linalg.svd(J, compute_uv=False)
    _, _, Vt = np.linalg.svd(J, full_matrices=False)
    weakest = dict(zip(prob.free, np.round(Vt[-1], 3).tolist())) if len(sv) else {}
    logd = np.asarray(boot["log_draws"])
    corr = np.corrcoef(logd.T).tolist() if logd.shape[0] > 2 and logd.shape[1] > 1 else None
    cls = {}
    for n, s in boot_summary.items():
        if s["frac_at_bound"] < 0.05 and s["ci95_decades"] < math.log10(3):
            cls[n] = "constrained"
        elif s["frac_at_bound"] < 0.25 and s["ci95_decades"] < 1.0:
            cls[n] = "weakly constrained"
        else:
            cls[n] = "not constrained"
    return dict(classification=cls, jacobian_singular_values=sv.tolist(),
                condition_number=float(sv[0] / sv[-1]) if len(sv) and sv[-1] > 0 else float("inf"),
                weakest_direction=weakest, bootstrap_log_corr=corr, param_order=prob.free)


# --------------------------------------------------------------------------
# Published-value comparison
# --------------------------------------------------------------------------

def compare_published(medium_config: str, boot_summary: dict, params: dict) -> list[dict]:
    """Compare fitted D0/sigma with values transcribed into published_parameters.yaml.

    Expected layout (values in the units given; converted here to um^2/s, um):
      <medium_config>:
        - {parameter: D0, value: 1.6e-10, units: cm^2/s, source: "...", note: "..."}
        - {parameter: sigma, value: 85, units: nm^2, kind: variance, source: "..."}
    """
    if not os.path.exists(PUBLISHED_PATH):
        return []
    with open(PUBLISHED_PATH) as f:
        pub = (yaml.safe_load(f) or {}).get(medium_config, []) or []
    out = []
    for e in pub:
        n, v, u = e["parameter"], float(e["value"]), e["units"]
        if n == "D0":
            v_um = {"cm^2/s": v * 1e8, "um^2/s": v, "m^2/s": v * 1e12}[u]
        elif n == "sigma":
            if e.get("kind") == "variance":
                v_um = math.sqrt(v * {"nm^2": 1e-6, "um^2": 1.0}[u])
            else:
                v_um = v * {"nm": 1e-3, "um": 1.0}[u]
        else:
            continue
        s = boot_summary.get(n)
        row = dict(parameter=n, published=v_um, units="um^2/s" if n == "D0" else "um",
                   source=e.get("source"), note=e.get("note"), fitted=params.get(n),
                   fitted_free=s is not None)
        if s:
            row.update(ci95=s["ci95"], inside_ci95=bool(s["ci95"][0] <= v_um <= s["ci95"][1]),
                       ratio_fitted_over_published=float(s["median"] / v_um))
        out.append(row)
    return out


def published_hold(medium_config: str) -> dict | None:
    """Geometric mean of the transcribed D0 and sigma values, in model units,
    or None if either is missing."""
    vals = {}
    for r in compare_published(medium_config, {}, {}):
        vals.setdefault(r["parameter"], []).append(r["published"])
    if "D0" not in vals or "sigma" not in vals:
        return None
    return {k: float(np.exp(np.mean(np.log(v)))) for k, v in vals.items()}


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


BAND_MAX_DRAWS = 200   # draws used for the per-series 95% band drawn in Fig. 5


def _attach_bands(meas, per_series, base, params, free, boot, log=print, chunk=100):
    """Per-series 95% band of the model over the bootstrap draws (key
    y_model_band95 = [lo, hi]), for Fig. 5. A failure here costs only the band:
    it is logged and the fit result is kept."""
    try:
        logd = np.asarray(boot["log_draws"])[:BAND_MAX_DRAWS]
        if len(logd) < 20:
            return
        point = {**base, **params}
        sets = [{**point, **dict(zip(free, np.exp(row)))} for row in logd]
        draws = []
        for i in range(0, len(sets), chunk):
            draws += simulate(meas, sets[i:i + chunk])
        for js, s_out in enumerate(per_series):
            D = np.array([d[js] for d in draws])
            lo, hi = np.quantile(D, [0.025, 0.975], axis=0)
            s_out["y_model_band95"] = [lo.tolist(), hi.tolist()]
    except Exception as e:     # noqa: BLE001
        log(f"  [band] skipped ({type(e).__name__}: {e})")


def fit_medium(series: list[Series], medium_config: str, free: list[str] | None,
               n_boot: int, n_starts: int, workers: int | None, fixed: dict | None = None,
               log=print, sys_intensity=None, sys_yscale=None) -> dict:
    meas = [s for s in series if s.is_measurement]
    comparisons = [s for s in series if not s.is_measurement]
    base = {**{k: 1.0 for k in PARAMS}, **load_medium_defaults(medium_config), **(fixed or {})}
    free = free or default_free(series)
    log(f"[{medium_config}] {len(meas)} measured series, free = {free}")
    t0 = time.time()
    fit = multistart_fit(meas, base, free, n_starts=n_starts)
    prob = fit["problem"]
    preds, plateau = simulate(meas, [fit["params"]], return_plateau=True)
    per_series = []
    for s, pr in zip(meas, preds[0]):
        per_series.append(dict(name=s.name, figure=s.meta["figure"], series=s.meta.get("series"),
                               K=s.K, x_quantity=s.meta["x_quantity"], n_points=len(s.y),
                               nrmse=nrmse(pr, s.y), x=s.x.tolist(), y=s.y.tolist(),
                               y_model=pr.tolist()))
        log(f"  {s.name}: NRMSE {per_series[-1]['nrmse']:.3f}")
    comp_out = []
    if comparisons:
        cp = simulate(comparisons, [fit["params"]])[0]
        for s, pr in zip(comparisons, cp):
            comp_out.append(dict(name=s.name, data_kind=s.kind, nrmse=nrmse(pr, s.y),
                                 note="model output; labelled comparison, not fitted"))
    shown = ", ".join(f"{k}={fit['params'][k]:.4g}" for k in free)
    log(f"  best fit {shown} ({time.time() - t0:.0f} s, {prob.n_evals} batched evaluations)")
    t0 = time.time()
    boot = bootstrap(meas, base, free, fit["theta"], n_boot=n_boot, workers=workers,
                     sys_intensity=sys_intensity, sys_yscale=sys_yscale)
    bsum = summarize_draws(boot)
    ident = identifiability(prob, fit["theta"], bsum, boot)
    log(f"  bootstrap {boot['n_boot']} resamples in {time.time() - t0:.0f} s; "
        f"{ident['classification']}")
    _attach_bands(meas, per_series, base, fit["params"], free, boot, log)
    return dict(medium_config=medium_config, free=free,
                fixed={k: v for k, v in base.items() if k not in free},
                params=fit["params"], cost=fit["cost"], multistart_costs=fit["all_costs"],
                success=fit["success"], saturation_plateau_drift=plateau,
                series=per_series, comparisons=comp_out, bootstrap=boot,
                bootstrap_summary=bsum, identifiability=ident,
                published_comparison=compare_published(medium_config, bsum, fit["params"]))


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CODE,
                                       text=True).strip()
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-starts", type=int, default=8)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--free", default=None, help="comma list; default: what the data identifies")
    ap.add_argument("--medium", default=None, help="only this fit group (default: the medium config)")
    ap.add_argument("--hold-published", action="store_true",
                    help="hold D0 and sigma at published_parameters.yaml values where both exist "
                         "(for a medium whose transport the data cannot identify); report both runs")
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--data-dir", default=None,
                    help="folder of CSV+YAML pairs (default data/literature/; WP5 uses data/recording/series)")
    ap.add_argument("--sys-intensity", type=float, default=SYS_INTENSITY,
                    help="1-sigma relative intensity-calibration error per paper (0: off)")
    ap.add_argument("--sys-yscale", type=float, default=SYS_YSCALE,
                    help="1-sigma relative y-axis calibration error per figure (0: off)")
    args = ap.parse_args(argv)

    series, excluded = load_series(args.data_dir)
    for e in excluded:
        print(f"[fit_multidataset] excluded {e.name}: {e.reason}")
    if not any(s.is_measurement for s in series):
        where = paths.display(args.data_dir or LITERATURE_DIR)
        print(f"[fit_multidataset] no measured series with a valid YAML in {where}/. "
              "The data (WP0 digitizing, or WP5 calibration exposures) has to land first; "
              "nothing written.")
        return None
    by_medium: dict[str, list[Series]] = {}
    for s in series:
        by_medium.setdefault(s.group, []).append(s)
    for g, ss in by_medium.items():
        configs = {s.medium_config for s in ss}
        if len(configs) > 1:
            raise SystemExit(f"fit group {g!r} mixes medium configs {sorted(configs)}; "
                             "give the series distinct fit_group values")
    free = args.free.split(",") if args.free else None
    out = dict(script="experiments/fit_multidataset.py", git_commit=_git_commit(),
               n_boot=args.n_boot, bounds=BOUNDS, kinetics=dict(n_x_period=gk.N_X_PERIOD,
               max_rate_dt=gk.MAX_RATE_DT), intensity_reference_mW_per_cm2=1.0,
               excluded=[e.__dict__ for e in excluded],
               datasets=[dict(name=s.name, medium_config=s.medium_config, fit_group=s.group,
                              data_kind=s.kind,
                              source_doi=s.meta["source_doi"], figure=s.meta["figure"],
                              geometry=s.meta["geometry"], digitized_by=s.meta["digitized_by"])
                         for s in series],
               media={})
    for mc, ss in sorted(by_medium.items()):
        if args.medium and mc != args.medium:
            continue
        if not any(s.is_measurement for s in ss):
            print(f"[{mc}] only model-output series; skipped")
            continue
        cfg = ss[0].medium_config
        fixed, f = None, free
        if args.hold_published:
            fixed = published_hold(cfg)
            if fixed:
                f = [p for p in (free or default_free(ss)) if p not in fixed]
        out["media"][mc] = fit_medium(ss, cfg, f, args.n_boot, args.n_starts, args.workers,
                                      fixed=fixed, sys_intensity=args.sys_intensity,
                                      sys_yscale=args.sys_yscale)
        out["media"][mc].update(fit_group=mc, held_at_published=fixed)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {paths.display(args.out)}")
    return out


if __name__ == "__main__":
    main()
