"""
dn1 of a thin or intermediate grating from its measured diffraction orders.

Two-wave (Kogelnik) theory needs a thick grating, Klein-Cook Q >= 10. At the
WP5 calibration frequency K1 = 1.96 rad/um a 16 um film has Q of about 3.5,
so several orders carry power and Kogelnik's formula would return a wrong
dn1. This module uses the paper's own readout instead: the split-step beam
propagation (holomedia.diffraction.SlabBPM) of a normally incident plane wave
through a sinusoidal grating dn(x) = dn1 cos(Kx) of thickness T, on a grid of
exactly one period, so each FFT bin of the exit field is one diffraction
order. dn1 is the value whose predicted order efficiencies best match the
measured ones (least squares over every order given).

Measurement convention (protocol section 3): normal incidence, efficiency of
each order m = P_m / (sum of all measured orders), after the blank-film
correction. Give at least orders -1, 0, +1. Orders +-2 sharpen the fit.

In the Raman-Nath limit (very thin) this reduces to eta_m = J_m(k0 dn1 T)^2,
which the test checks.
"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np
import torch

from holomedia.diffraction import SlabBPM

N_X = 64


def klein_cook_q(K: float, thickness_um: float, wavelength_um: float, n0: float) -> float:
    Lam = 2.0 * math.pi / K
    return 2.0 * math.pi * wavelength_um * thickness_um / (n0 * Lam * Lam)


def order_efficiencies(dn1: np.ndarray, K: float, thickness_um: float, wavelength_um: float,
                       n0: float, orders=(-2, -1, 0, 1, 2), n_z: int = 256) -> np.ndarray:
    """Predicted efficiency of each order for each dn1 (batched), normal incidence.
    Returns shape (len(dn1), len(orders)), each row normalized over `orders`."""
    dn1 = np.atleast_1d(np.asarray(dn1, float))
    Lam = 2.0 * math.pi / K
    dx = Lam / N_X
    bpm = SlabBPM(N_X, dx, wavelength_um, thickness_um, n_z=n_z, n0=n0)
    x = torch.arange(N_X, dtype=torch.float64) * dx
    prof = torch.as_tensor(dn1)[:, None] * torch.cos(K * x)[None, :]
    E = torch.ones(prof.shape, dtype=torch.complex128)
    dz = bpm.dz
    for _ in range(bpm.n_z):
        E = E * torch.exp(1j * bpm.k0 * prof * dz)
        E = torch.fft.ifft(torch.fft.fft(E) * bpm.H_slab)
    P = (torch.fft.fft(E).abs() ** 2).numpy()
    P = P[:, [m % N_X for m in orders]]
    return P / P.sum(axis=1, keepdims=True)


def dn1_from_orders(measured: dict, K: float, thickness_um: float, wavelength_um: float,
                    n0: float, dn1_max: float, n_grid: int = 400) -> dict:
    """measured: {order m: efficiency}. Grid scan over (0, dn1_max], then a
    parabolic refinement around the best grid point. Returns dn1 and the fit's
    RMS residual (compare it with the measurement error)."""
    orders = tuple(sorted(int(m) for m in measured))
    y = np.array([float(measured[m]) for m in orders])
    y = y / y.sum()
    grid = np.linspace(dn1_max / n_grid, dn1_max, n_grid)
    pred = order_efficiencies(grid, K, thickness_um, wavelength_um, n0, orders)
    cost = np.sum((pred - y) ** 2, axis=1)
    j = int(np.argmin(cost))
    dn1 = grid[j]
    if 0 < j < n_grid - 1:
        c0, c1, c2 = cost[j - 1], cost[j], cost[j + 1]
        den = c0 - 2 * c1 + c2
        if den > 0:
            dn1 = grid[j] + 0.5 * (c0 - c2) / den * (grid[1] - grid[0])
    best = order_efficiencies([dn1], K, thickness_um, wavelength_um, n0, orders)[0]
    at_edge = j == n_grid - 1
    return dict(dn1=float(dn1), rms_residual=float(np.sqrt(np.mean((best - y) ** 2))),
                orders=list(orders), at_search_edge=bool(at_edge),
                q=klein_cook_q(K, thickness_um, wavelength_um, n0))
