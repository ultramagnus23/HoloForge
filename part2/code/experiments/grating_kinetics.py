"""
Batched single-period integrator for the NPDD recording model, for fitting.

This is the same time stepper as `holomedia.npdd.NPDDRecorder.forward`
(explicit non-local reaction, exact dye bleaching, exact spectral diffusion
with the spatially averaged D), written in NumPy over a batch of rows so that
a whole multi-dataset fit, including the finite-difference Jacobian, is one
call. It is NOT a different model: `tests/test_fit_multidataset.py` checks it
against `NPDDRecorder` to round-off on the same grid. If the recorder's
physics ever changes, that test fails and this file must follow.

Why a second implementation exists at all: a literature fit only ever records
a pure two-beam grating, I(x) = a * (1 + V cos Kx). Its solution is periodic in
one fringe period, so the grid can be exactly one period with n_x points
(the recorder's FFT boundary is periodic too). Each row of the batch then
carries its own K, intensity, exposure time and medium parameters, and every
series of every spatial frequency is integrated together. That makes a
1000-resample parameter bootstrap a matter of minutes per medium on a laptop
CPU, which the torch recorder at production n_x cannot do.

Units: x in um, t in s, K in rad/um. `a` is the mean intensity in units of
I_ref (the fitting harness uses I_ref = 1 mW/cm^2), so kappa is in 1/s at
I_ref and k_bleach in 1/s at I_ref.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_X_PERIOD = 64            # grid points per fringe period
MAX_RATE_DT = 0.02         # explicit reaction step: max kappa*a^gamma*dt, and k_bleach*a*dt
MIN_STEPS, MAX_STEPS = 200, 40000


@dataclass
class Rows:
    """One row per simulated exposure. Every field is a 1D array of length B."""
    K: np.ndarray          # rad/um
    a: np.ndarray          # mean intensity / I_ref
    t_end: np.ndarray      # s, last time at which dn1 is needed
    V: np.ndarray          # fringe visibility
    kappa: np.ndarray
    gamma: np.ndarray
    dn_max: np.ndarray
    D0: np.ndarray
    sigma: np.ndarray
    k_bleach: np.ndarray
    alpha_D: np.ndarray
    cure: np.ndarray | None = None       # bool: read out after a UV flood cure
    dark_time: np.ndarray | None = None  # s of dark diffusion before the cure; inf = until uniform

    @property
    def B(self) -> int:
        return len(self.K)


def n_steps_for(rows: Rows) -> int:
    """Common step count, set so the fastest row still has rate*dt <= MAX_RATE_DT.

    Rounded up to a multiple of 100 so that small parameter perturbations
    (finite-difference Jacobian columns) rarely change the discretization.
    """
    rate = np.maximum(rows.kappa * np.power(np.maximum(rows.a, 0.0), rows.gamma),
                      rows.k_bleach * rows.a)
    need = float(np.max(rate * rows.t_end)) / MAX_RATE_DT
    n = int(np.ceil(max(need, MIN_STEPS) / 100.0) * 100)
    return min(n, MAX_STEPS)


def integrate(rows: Rows, n_steps: int | None = None,
              n_x: int = N_X_PERIOD) -> tuple[np.ndarray, np.ndarray]:
    """Integrate every row from t = 0 to its own t_end.

    Returns (t, dn1) with shapes (B, n_steps + 1): the time grid of each row and
    the first-harmonic index modulation amplitude 2 * <dn cos Kx> on it, with
    dn = dn_max * tanh(1.5 N) as in NPDDRecorder._index_map.

    For rows with `cure` set, the LAST sample is replaced by the after-cure
    value (`after_cure_dn1`); such rows must only be sampled at t_end.
    """
    B = rows.B
    n_steps = n_steps or n_steps_for(rows)
    dt = (rows.t_end / n_steps)[:, None]                    # (B, 1)
    m = np.fft.rfftfreq(n_x, d=1.0 / n_x)                    # harmonic numbers 0..n_x/2
    k2 = (rows.K[:, None] * m[None, :]) ** 2                 # (B, n_x/2 + 1)
    G_hat = np.exp(-0.5 * k2 * rows.sigma[:, None] ** 2)
    phase = 2.0 * np.pi * np.arange(n_x) / n_x
    cosK = np.cos(phase)
    I = rows.a[:, None] * (1.0 + rows.V[:, None] * cosK[None, :])

    kappa = rows.kappa[:, None]
    gamma = rows.gamma[:, None]
    D0 = rows.D0[:, None]
    alpha_D = rows.alpha_D[:, None]
    bleach = np.exp(-rows.k_bleach[:, None] * I * dt)        # constant per step
    u = np.ones((B, n_x))
    N = np.zeros((B, n_x))
    d = np.ones((B, n_x))
    dn1 = np.zeros((B, n_steps + 1))
    dn_max = rows.dn_max[:, None]
    for s in range(n_steps):
        F_loc = kappa * np.power(np.clip(I * d, 0.0, None), gamma)
        poly = np.fft.irfft(np.fft.rfft(F_loc * np.clip(u, 0.0, None), axis=-1) * G_hat,
                            n=n_x, axis=-1)
        consumed = np.minimum(dt * poly, u)
        u = u - consumed
        N = N + consumed
        d = d * bleach
        u = np.clip(u, 0.0, None)
        D_bar = (D0 * np.exp(-alpha_D * N)).mean(axis=-1, keepdims=True)
        u = np.fft.irfft(np.fft.rfft(u, axis=-1) * np.exp(-D_bar * k2 * dt), n=n_x, axis=-1)
        dn = dn_max * np.tanh(1.5 * N)
        dn1[:, s + 1] = np.abs(2.0 * np.mean(dn * cosK[None, :], axis=-1))
    if rows.cure is not None and np.any(rows.cure):
        c = np.asarray(rows.cure, bool)
        dark = np.full(B, np.inf) if rows.dark_time is None else np.asarray(rows.dark_time, float)
        dn1[c, -1] = after_cure_dn1(u[c], N[c], k2[c], D0[c], alpha_D[c], dn_max[c],
                                    dark[c], cosK)
    t = dt * np.arange(n_steps + 1)[None, :]
    return t, dn1


def after_cure_dn1(u, N, k2, D0, alpha_D, dn_max, dark_time, cosK) -> np.ndarray:
    """dn1 after the exposure ends, the film sits in the dark, and a UV flood
    fixes it.

    Physics (v3 addition, see CHANGELOG): with the writing light off the
    reaction stops in this model (F is proportional to I), but the remaining
    monomer u keeps diffusing at the network's mean D for `dark_time`
    seconds (inf: until uniform). The UV flood then polymerizes every
    remaining monomer where it stands, N += u, and dn = dn_max tanh(1.5 N)
    as during exposure. A uniform N added under the tanh lowers dn1, so
    reading a cured sample with the real-time model overstates its dn1.
    """
    D_bar = (D0 * np.exp(-alpha_D * N)).mean(axis=-1, keepdims=True)
    dark = np.asarray(dark_time, float)[:, None]
    fin = np.isfinite(dark)
    decay = np.where(fin, np.exp(-D_bar * k2 * np.where(fin, dark, 0.0)),
                     (k2 == 0).astype(float))
    u_dark = np.fft.irfft(np.fft.rfft(u, axis=-1) * decay, n=u.shape[-1], axis=-1)
    N_fixed = N + np.clip(u_dark, 0.0, None)
    dn = dn_max * np.tanh(1.5 * N_fixed)
    return np.abs(2.0 * np.mean(dn * cosK[None, :], axis=-1))


def sample(t: np.ndarray, dn1: np.ndarray, row: int, times) -> np.ndarray:
    """Linear interpolation of row `row`'s dn1(t) at the requested times."""
    return np.interp(np.asarray(times, dtype=float), t[row], dn1[row])
