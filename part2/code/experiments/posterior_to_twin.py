"""
WP4 bridge: physical WP1 parameters -> the design twin's units.

WP1 fits in physical units: kappa and k_bleach per second at I_ref =
1 mW/cm^2, time in s, intensity in mW/cm^2. The design twin
(experiments/run_manifest.py) runs NPDDRecorder with t_total = 10 s and an
exposure normalized to mean 1, so its kappa and k_bleach already contain an
intensity. Copying WP1's kappa into a twin config would therefore be a units
error, silent and large. This module does the conversion explicitly for a
chosen operating point (the physical mean dose E0 the design assumes):

  I0         = E0 / t_total                          (mW/cm^2)
  kappa_twin = kappa_phys * I0 ** gamma              (1/s at mean exposure 1)
  k_bl_twin  = k_bleach_phys * I0
  D0, sigma, gamma, dn_max, alpha_D unchanged (um^2/s, um, dimensionless)

The conversion is exact: a two-beam grating integrated with the physical
parameters at intensity I0 for t_total gives the same dn1 as the twin
parameters at intensity 1 (tests/test_recording.py checks this to round-off).

Usage (WP4):
  from posterior_to_twin import twin_media_from_fit
  media = twin_media_from_fit(fit_json["media"]["gleeson2011_aapva"], dose_mJ_cm2=40.0,
                              n_draws=50)
"""
from __future__ import annotations

import numpy as np

TWIN_T_TOTAL_S = 10.0          # NPDDRecorder t_total used by run_manifest.py
PHYSICAL_KEYS = ("kappa", "gamma", "dn_max", "D0", "sigma", "k_bleach", "alpha_D")


def twin_medium(params: dict, dose_mJ_cm2: float, t_total_s: float = TWIN_T_TOTAL_S,
                base: dict | None = None) -> dict:
    """One physical parameter set -> a twin `medium` dict at mean dose E0.

    `base` supplies the twin-only fields WP1 does not fit (shrinkage,
    thickness, n0); defaults to manifest.DEFAULT_MEDIUM."""
    if base is None:
        import manifest
        base = manifest.DEFAULT_MEDIUM
    I0 = float(dose_mJ_cm2) / float(t_total_s)
    g = float(params["gamma"])
    out = dict(base)
    out.update(kappa=float(params["kappa"]) * I0 ** g,
               k_bleach=float(params["k_bleach"]) * I0,
               gamma=g, dn_max=float(params["dn_max"]), D0=float(params["D0"]),
               sigma=float(params["sigma"]), alpha_D=float(params["alpha_D"]))
    return out


def twin_media_from_fit(medium_result: dict, dose_mJ_cm2: float, n_draws: int = 50,
                        seed: int = 0, t_total_s: float = TWIN_T_TOTAL_S) -> dict:
    """Best-fit twin medium plus `n_draws` posterior draws (random subset of the
    bootstrap, fixed seed), all at the same operating dose."""
    best = {**medium_result["fixed"], **medium_result["params"]}
    free = medium_result["free"]
    logd = np.asarray(medium_result["bootstrap"]["log_draws"], float)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(logd), size=min(n_draws, len(logd)), replace=False)
    draws = [twin_medium({**best, **dict(zip(free, np.exp(logd[i])))}, dose_mJ_cm2, t_total_s)
             for i in sorted(idx)]
    return dict(operating_dose_mJ_cm2=float(dose_mJ_cm2), t_total_s=float(t_total_s),
                operating_intensity_mW_cm2=float(dose_mJ_cm2) / float(t_total_s),
                best=twin_medium(best, dose_mJ_cm2, t_total_s), draws=draws,
                draw_indices=[int(i) for i in sorted(idx)])
